//! Many games at once. Each seat is played by a network (named by a number) or by the built-in AI. Rust plays every
//! built-in-AI move itself, keeps every slot busy by starting the next game from the list as soon as one ends, and
//! measures each game as it goes; Python only runs the networks: `observe(net)` hands over every position waiting on
//! that network, `act` plays the chosen rows.

use crate::effects::{self, EFFECTS};
use crate::search;
use crate::extras::{self, History, EXTRA_GLOBALS, EXTRA_PLANES};
use crate::stats::GameStats;
use crate::view::{self, Row, MAX_SEATS, MOVE_FIELDS, PLAYER_FIELDS, SCALAR_FIELDS, TILE_PLANES};
use numpy::{PyArray1, PyArrayMethods};
use polytopia_sim as engine;
use engine::{BotDifficulty, Command, Engine};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::prelude::*;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Mutex;

const EMPTY: u8 = 0;
const PLAYING: u8 = 1;
const ENDED: u8 = 2;
const ACTION_LIMIT: u8 = 3;
const TURN_LIMIT: u8 = 4;
const FAILED: u8 = 5;
const HOW: [&str; 6] = ["empty", "playing", "ended", "action limit", "turn limit", "failed"];

#[derive(Clone, Copy, PartialEq, Debug)]
enum Ctrl {
    Net(u16),
    /// The built-in AI with this handicap.
    Ai(i32),
}

fn parse_ctrl(s: &str) -> PyResult<Ctrl> {
    if let Some(k) = s.strip_prefix("net:") {
        return k.parse::<u16>().map(Ctrl::Net).map_err(|_| PyValueError::new_err(format!("bad network number in {s:?}")));
    }
    if let Some(d) = s.strip_prefix("ai:") {
        let d = d.parse::<BotDifficulty>().map_err(|e| PyValueError::new_err(format!("{s:?}: {e}")))?;
        return Ok(Ctrl::Ai(engine::ai::decide::handicap_from_difficulty(d)));
    }
    Err(PyValueError::new_err(format!("a seat is \"net:K\" or \"ai:<difficulty>\", not {s:?}")))
}

struct Spec {
    seed: i32,
    tribes: Vec<i32>,
    map: i32,
    ctrl: Vec<Ctrl>,
    names: Vec<String>,
}

struct Cfg {
    side: u16,
    mode: i32,
    max_turns: u32,
    action_limit: u32,
    record: bool,
    /// Steps of extra inputs (0 for none; see `extras::steps_of`).
    extras: u8,
}

/// One decision a network made, kept when the pool records.
#[derive(Clone, Copy)]
struct Decision {
    seat: u8,
    net: u16,
    turn: u16,
    pick: u16,
    moves: u16,
    logp: f32,
    value: f32,
}

struct Record {
    spec: usize,
    status: u8,
    winner: u8,
    turns: u32,
    decisions: u32,
    reason: String,
    stats: GameStats,
    trace: Vec<Decision>,
}

#[derive(Default)]
struct Slot {
    game: Option<Engine>,
    status: u8,
    spec: usize,
    ctrl: Vec<Ctrl>,
    rows: Vec<Row>,
    commands: Vec<Option<Command>>,
    decisions: u32,
    ai_turn: u32,
    seen: (u32, u8),
    winner: u8,
    reason: String,
    stats: GameStats,
    trace: Vec<Decision>,
    hist: History,
}

impl Slot {
    fn start(&mut self, spec_index: usize, spec: &Spec, cfg: &Cfg) {
        *self = Slot { spec: spec_index, ctrl: spec.ctrl.clone(), ..Slot::default() };
        match catch_unwind(|| view::new_game(spec.seed, cfg.side, &spec.tribes, spec.map, cfg.mode)) {
            Ok(Ok(mut e)) => {
                for (k, c) in spec.ctrl.iter().enumerate() {
                    if let Ctrl::Ai(h) = *c {
                        if let Some(p) = e.s.players.iter_mut().find(|p| usize::from(p.id) == k + 1) {
                            p.handicap = h;
                            p.auto_play = true;
                        }
                    }
                }
                self.stats = GameStats::new(&e, spec.ctrl.len());
                self.game = Some(e);
                self.status = PLAYING;
                self.settle(cfg);
            }
            Ok(Err(reason)) => self.end(FAILED, 0, &reason),
            Err(_) => self.end(FAILED, 0, "the engine panicked setting up the game"),
        }
    }

    fn end(&mut self, status: u8, winner: u8, reason: &str) {
        self.status = status;
        self.winner = winner;
        self.reason = reason.to_string();
        self.rows.clear();
        self.commands.clear();
        if let Some(e) = self.game.as_ref() {
            self.stats.finish(e);
        }
    }

    /// Apply `cmd` for the player to move; false when the engine panicked (the game is then over).
    fn apply(&mut self, cmd: Command) -> bool {
        let Some(e) = self.game.as_mut() else { return false };
        if let Command::CityReward { reward, .. } = cmd {
            self.stats.reward(e.current_player(), reward as i32);
        }
        self.decisions += 1;
        if catch_unwind(AssertUnwindSafe(|| e.apply_unchecked(cmd))).is_err() {
            self.end(FAILED, 0, "the engine panicked applying a move");
            return false;
        }
        true
    }

    /// One built-in-AI command for the player to move, as `engine_fast.Batch.step_ai` plays it.
    fn ai_move(&mut self) {
        let Some(e) = self.game.as_mut() else { return };
        let me = e.current_player();
        let mut cmd = e.ai_get_move();
        self.ai_turn += 1;
        if self.ai_turn > 400 {
            cmd = Command::EndTurn;
        }
        if !matches!(cmd, Command::EndTurn | Command::Stay { .. }) && !e.is_legal(&cmd) {
            cmd = Command::EndTurn;
        }
        let before = e.s.current_turn;
        if self.apply(cmd) {
            let e = self.game.as_ref().expect("a playing slot has a game");
            if matches!(cmd, Command::EndTurn) || e.s.current_turn != before || e.current_player() != me {
                self.ai_turn = 0;
            }
        }
    }

    /// Play built-in-AI moves until a network is to move or the game is over; then list the network's rows.
    fn settle(&mut self, cfg: &Cfg) {
        self.rows.clear();
        self.commands.clear();
        while self.status == PLAYING {
            let e = self.game.as_ref().expect("a playing slot has a game");
            if e.is_over() {
                let w = e.game_winners().first().copied().unwrap_or(0);
                self.end(ENDED, w, "the game ended");
                return;
            }
            let (turn, mover) = (e.s.current_turn, e.current_player());
            if (turn, mover) != self.seen {
                self.seen = (turn, mover);
                self.stats.turn_start(e, mover, turn);
                if cfg.extras > 0 {
                    self.hist.update(e);
                }
            }
            if turn >= cfg.max_turns {
                self.end(TURN_LIMIT, 0, "the turn limit was reached");
                return;
            }
            if self.decisions >= cfg.action_limit {
                self.end(ACTION_LIMIT, 0, "the action limit was reached");
                return;
            }
            match self.ctrl.get(usize::from(mover).wrapping_sub(1)).copied() {
                Some(Ctrl::Ai(_)) => self.ai_move(),
                Some(Ctrl::Net(_)) => {
                    let offer = view::offered(e);
                    if offer.is_empty() {
                        self.end(FAILED, 0, "no legal move");
                    } else {
                        (self.rows, self.commands) = offer.into_iter().unzip();
                    }
                    return;
                }
                None => {
                    self.end(FAILED, 0, "a seat without a controller");
                    return;
                }
            }
        }
    }

    /// The network waiting on this slot, if any.
    fn waiting_on(&self) -> Option<u16> {
        if self.status != PLAYING || self.rows.is_empty() {
            return None;
        }
        let mover = self.game.as_ref()?.current_player();
        match self.ctrl.get(usize::from(mover).wrapping_sub(1))? {
            Ctrl::Net(k) => Some(*k),
            Ctrl::Ai(_) => None,
        }
    }

    /// Play row `pick` for the network to move; false if the pick was not valid.
    fn play(&mut self, pick: i64, logp: f32, value: f32, cfg: &Cfg) -> bool {
        let Some(net) = self.waiting_on() else { return false };
        if pick < 0 || pick as usize >= self.rows.len() {
            return false;
        }
        let e = self.game.as_ref().expect("a playing slot has a game");
        let seat = e.current_player();
        if cfg.record {
            self.trace.push(Decision {
                seat,
                net,
                turn: e.s.current_turn as u16,
                pick: pick as u16,
                moves: self.rows.len() as u16,
                logp,
                value,
            });
        }
        match self.commands[pick as usize] {
            Some(c) => {
                if self.apply(c) {
                    self.settle(cfg);
                }
            }
            None => {
                let w = view::other_seat(e, seat);
                self.end(ENDED, w, "the player to move resigned");
            }
        }
        true
    }

    fn take_record(&mut self) -> Record {
        let turns = self.game.as_ref().map_or(0, |e| e.s.current_turn);
        let r = Record {
            spec: self.spec,
            status: self.status,
            winner: self.winner,
            turns,
            decisions: self.decisions,
            reason: std::mem::take(&mut self.reason),
            stats: std::mem::take(&mut self.stats),
            trace: std::mem::take(&mut self.trace),
        };
        self.game = None;
        self.status = EMPTY;
        r
    }
}


/// The pool's state. The simulator's games can move between threads but not be shared, so every parallel loop
/// hands each worker its own slots (`&mut`), and the Python object guards the whole state with a lock.
struct Inner {
    slots: Vec<Slot>,
    specs: Vec<Spec>,
    next: usize,
    collected: usize,
    done: Vec<Record>,
    cfg: Cfg,
    threads: std::sync::Arc<rayon::ThreadPool>,
    tech_width: usize,
}

/// One network's waiting positions, as flat arrays.
struct Waiting {
    ids: Vec<i64>,
    tiles: Vec<i16>,
    scalars: Vec<i32>,
    players: Vec<i64>,
    tech: Vec<i16>,
    offsets: Vec<i64>,
    rows: Vec<i32>,
}

impl Inner {
    /// Collect finished games and start the next ones, until every slot is playing or the list is used up.
    fn refill(&mut self) {
        loop {
            let mut work: Vec<(&mut Slot, usize)> = Vec::new();
            for s in self.slots.iter_mut() {
                if s.status != PLAYING && s.status != EMPTY {
                    self.done.push(s.take_record());
                    self.collected += 1;
                }
                if s.status == EMPTY && self.next < self.specs.len() {
                    work.push((s, self.next));
                    self.next += 1;
                }
            }
            if work.is_empty() {
                return;
            }
            let (specs, cfg) = (&self.specs, &self.cfg);
            self.threads.install(|| work.par_iter_mut().for_each(|(s, k)| s.start(*k, &specs[*k], cfg)));
        }
    }

    fn waiting(&mut self, net: u16) -> Waiting {
        let side = usize::from(self.cfg.side);
        let cells = side * side;
        let width = self.tech_width.max(1);
        let tw = self.tech_width;
        let (tp, sp, pp) = (TILE_PLANES * cells, SCALAR_FIELDS, MAX_SEATS * PLAYER_FIELDS);
        // `Engine` is not `Sync`, so each worker gets its own slots through `&mut` rather than a shared `&Vec<Slot>`.
        let (ids, mut targets): (Vec<i64>, Vec<&mut Slot>) = self
            .slots
            .iter_mut()
            .enumerate()
            .filter(|(_, s)| s.waiting_on() == Some(net))
            .map(|(i, s)| (i as i64, s))
            .unzip();
        let k = ids.len();
        let mut w = Waiting {
            ids,
            tiles: vec![-1; k * tp],
            scalars: vec![-1; k * sp],
            players: vec![-1; k * pp],
            tech: vec![-1; k * width],
            offsets: Vec::with_capacity(k + 1),
            rows: Vec::new(),
        };
        self.threads.install(|| {
            w.tiles
                .par_chunks_mut(tp.max(1))
                .zip(w.scalars.par_chunks_mut(sp))
                .zip(w.players.par_chunks_mut(pp))
                .zip(w.tech.par_chunks_mut(width))
                .zip(targets.par_iter_mut())
                .for_each(|((((t, s), p), q), slot)| {
                    let e = slot.game.as_ref().expect("a waiting slot has a game");
                    view::write_view(e, t, s, p, &mut q[..tw]);
                })
        });
        w.offsets.push(0);
        for slot in &targets {
            for r in &slot.rows {
                w.rows.extend_from_slice(r);
            }
            w.offsets.push((w.rows.len() / MOVE_FIELDS) as i64);
        }
        w
    }

    /// The step-1 inputs of the positions `waiting(net)` returns, in the same order.
    fn extras(&mut self, net: u16) -> (Vec<i32>, Vec<i16>) {
        let cells = usize::from(self.cfg.side) * usize::from(self.cfg.side);
        let steps = self.cfg.extras;
        let mut targets: Vec<&mut Slot> = self.slots.iter_mut().filter(|s| s.waiting_on() == Some(net)).collect();
        let k = targets.len();
        let (mut g, mut p) = (vec![-1i32; k * EXTRA_GLOBALS], vec![0i16; k * EXTRA_PLANES * cells]);
        self.threads.install(|| {
            g.par_chunks_mut(EXTRA_GLOBALS)
                .zip(p.par_chunks_mut((EXTRA_PLANES * cells).max(1)))
                .zip(targets.par_iter_mut())
                .for_each(|((g, p), slot)| {
                    let e = slot.game.as_ref().expect("a waiting slot has a game");
                    slot.hist.globals(e, steps, g);
                    extras::planes(e, &slot.hist, steps, p);
                })
        });
        (g, p)
    }

    /// Step 3: the effects of every row `waiting(net)` returns, in the same order (`EFFECTS` each).
    fn effects(&mut self, net: u16) -> Vec<i16> {
        let mut targets: Vec<&mut Slot> = self.slots.iter_mut().filter(|s| s.waiting_on() == Some(net)).collect();
        let per: Vec<Vec<[i16; EFFECTS]>> = self.threads.install(|| {
            targets
                .par_iter_mut()
                .map(|slot| {
                    let e = slot.game.as_ref().expect("a waiting slot has a game");
                    let cells = e.s.map.tiles.len();
                    let mut threat = vec![0i16; effects::THREAT_PLANES * cells];
                    effects::threat(e, &mut threat);
                    let offer: Vec<(view::Row, Option<Command>)> =
                        slot.rows.iter().copied().zip(slot.commands.iter().copied()).collect();
                    let mut out = Vec::with_capacity(offer.len());
                    effects::effects(e, &offer, &threat, &mut out);
                    out
                })
                .collect()
        });
        per.into_iter().flatten().flatten().collect()
    }

    fn act(&mut self, work: &[Option<(i64, f32, f32)>]) -> usize {
        let cfg = &self.cfg;
        let slots = &mut self.slots;
        let played = self.threads.install(|| {
            slots
                .par_iter_mut()
                .zip(work.par_iter())
                .map(|(s, w)| w.map_or(0usize, |(p, lp, v)| usize::from(s.play(p, lp, v, cfg))))
                .sum::<usize>()
        });
        self.refill();
        played
    }
}

/// Many games at once; see the module documentation.
#[pyclass(module = "polybot_core")]
pub struct Pool {
    inner: Mutex<Inner>,
}

fn locked(p: &Pool) -> PyResult<std::sync::MutexGuard<'_, Inner>> {
    p.inner.try_lock().map_err(|_| PyValueError::new_err("the pool is in use by another thread"))
}

type Observation<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, numpy::PyArray3<i16>>,
    Bound<'py, numpy::PyArray2<i32>>,
    Bound<'py, numpy::PyArray3<i64>>,
    Bound<'py, numpy::PyArray2<i16>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, numpy::PyArray2<i32>>,
);

fn parse_specs(games: Vec<(i64, Vec<i32>, i32, Vec<String>)>) -> PyResult<Vec<Spec>> {
    let mut specs = Vec::with_capacity(games.len());
    for (seed, tribes, map, seats) in games {
        if seats.len() != tribes.len() {
            return Err(PyValueError::new_err("one seat controller per tribe"));
        }
        let ctrl = seats.iter().map(|s| parse_ctrl(s)).collect::<PyResult<Vec<_>>>()?;
        let seed = i32::try_from(seed).map_err(|_| PyValueError::new_err("seed out of range"))?;
        specs.push(Spec { seed, tribes, map, ctrl, names: seats });
    }
    Ok(specs)
}

#[pymethods]
impl Pool {
    /// `games`: one `(seed, tribes, map, seats)` per game, `seats` naming each seat's player ("net:0", "ai:crazy").
    /// `slots` games run at once. A game still going at the start of turn `max_turns`, or after `action_limit`
    /// commands, is stopped without a winner. With `record`, the networks' decisions (pick, log-prob, value) are kept.
    #[new]
    #[pyo3(signature = (games, slots=256, side=14, mode=4, max_turns=60, action_limit=3000, workers=0, record=false, extras=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        games: Vec<(i64, Vec<i32>, i32, Vec<String>)>,
        slots: usize,
        side: u16,
        mode: i32,
        max_turns: u32,
        action_limit: u32,
        workers: usize,
        record: bool,
        extras: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let extras = extras::steps_of(extras)?;
        let specs = parse_specs(games)?;
        let threads = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mut inner = Inner {
            slots: (0..slots.max(1)).map(|_| Slot::default()).collect(),
            specs,
            next: 0,
            collected: 0,
            done: Vec::new(),
            cfg: Cfg { side, mode, max_turns, action_limit, record, extras },
            threads: std::sync::Arc::new(threads),
            tech_width: view::tech_width(),
        };
        py.allow_threads(|| inner.refill());
        Ok(Pool { inner: Mutex::new(inner) })
    }

    /// Queue more games, `(seed, tribes, map, seats)` as for `Pool(...)`, after those already given: their indices
    /// continue from there, and free slots start them at once. A pool kept topped up never runs down to its last few
    /// long games.
    fn add(&self, py: Python<'_>, games: Vec<(i64, Vec<i32>, i32, Vec<String>)>) -> PyResult<()> {
        let specs = parse_specs(games)?;
        let mut g = locked(self)?;
        let inner = &mut *g;
        inner.specs.extend(specs);
        py.allow_threads(|| inner.refill());
        Ok(())
    }

    /// Games given but not started yet.
    fn queued(&self) -> PyResult<usize> {
        let g = locked(self)?;
        Ok(g.specs.len() - g.next)
    }

    /// The game (index into `games`) each of `slots` is playing.
    fn games_of(&self, slots: Vec<i64>) -> PyResult<Vec<i64>> {
        let g = locked(self)?;
        slots
            .iter()
            .map(|&s| {
                usize::try_from(s)
                    .ok()
                    .and_then(|s| g.slots.get(s))
                    .map(|slot| slot.spec as i64)
                    .ok_or_else(|| PyValueError::new_err("slot out of range"))
            })
            .collect()
    }

    /// Games not yet finished (playing or not started).
    fn pending(&self) -> PyResult<usize> {
        let g = locked(self)?;
        Ok(g.specs.len() - g.collected)
    }

    /// The networks that have positions waiting, in order.
    fn waiting(&self) -> PyResult<Vec<u16>> {
        let g = locked(self)?;
        let mut nets: Vec<u16> = g.slots.iter().filter_map(Slot::waiting_on).collect();
        nets.sort_unstable();
        nets.dedup();
        Ok(nets)
    }

    /// Every position waiting on network `net`: `(slots, tiles, scalars, players, tech, offsets, rows)`, the view
    /// arrays in `engine_fast.Batch.views` layout for just these positions; position `i`'s legal rows are
    /// `rows[offsets[i]:offsets[i + 1]]`.
    fn observe<'py>(&self, py: Python<'py>, net: u16) -> PyResult<Observation<'py>> {
        let mut g = locked(self)?;
        let inner = &mut *g;
        let side = usize::from(inner.cfg.side);
        let cells = side * side;
        let width = inner.tech_width.max(1);
        let w = py.allow_threads(|| inner.waiting(net));
        let k = w.ids.len();
        let m = w.rows.len() / MOVE_FIELDS;
        Ok((
            PyArray1::from_vec(py, w.ids),
            PyArray1::from_vec(py, w.tiles).reshape([k, TILE_PLANES, cells])?,
            PyArray1::from_vec(py, w.scalars).reshape([k, SCALAR_FIELDS])?,
            PyArray1::from_vec(py, w.players).reshape([k, MAX_SEATS, PLAYER_FIELDS])?,
            PyArray1::from_vec(py, w.tech).reshape([k, width])?,
            PyArray1::from_vec(py, w.offsets),
            PyArray1::from_vec(py, w.rows).reshape([m, MOVE_FIELDS])?,
        ))
    }

    /// The step-1 inputs (see `extras.rs`) of the positions `observe(net)` returns, in the same order:
    /// `(globals [k, EXTRA_GLOBALS], planes [k, EXTRA_PLANES, cells])`. Needs a pool made with `extras=True`; call it
    /// before `act`.
    fn extras<'py>(
        &self,
        py: Python<'py>,
        net: u16,
    ) -> PyResult<(Bound<'py, numpy::PyArray2<i32>>, Bound<'py, numpy::PyArray3<i16>>)> {
        let mut g = locked(self)?;
        if g.cfg.extras == 0 {
            return Err(PyValueError::new_err("the pool was made without extras=True"));
        }
        let inner = &mut *g;
        let cells = usize::from(inner.cfg.side) * usize::from(inner.cfg.side);
        let (gl, pl) = py.allow_threads(|| inner.extras(net));
        let k = gl.len() / EXTRA_GLOBALS;
        Ok((
            PyArray1::from_vec(py, gl).reshape([k, EXTRA_GLOBALS])?,
            PyArray1::from_vec(py, pl).reshape([k, EXTRA_PLANES, cells])?,
        ))
    }

    /// Search inside the turn (see `search.rs`): copy each position `observe(net)` returns into one line per row in
    /// `firsts[i]` (rows of position `i`), play that first move on each copy, and return the lines. The pool itself
    /// does not change.
    #[pyo3(signature = (net, firsts, max_steps=8))]
    fn fork(&self, py: Python<'_>, net: u16, firsts: Vec<Vec<i64>>, max_steps: u32) -> PyResult<search::Lines> {
        let mut g = locked(self)?;
        let inner = &mut *g;
        let targets: Vec<&Slot> = inner.slots.iter().filter(|s| s.waiting_on() == Some(net)).collect();
        if targets.len() != firsts.len() {
            return Err(PyValueError::new_err(format!(
                "{} positions wait on net {net}, not {}",
                targets.len(),
                firsts.len()
            )));
        }
        let mut work: Vec<(search::Line, Row, Option<Command>)> = Vec::new();
        for (i, (slot, picks)) in targets.iter().zip(&firsts).enumerate() {
            let e = slot.game.as_ref().expect("a waiting slot has a game");
            for &p in picks {
                if p < 0 || p as usize >= slot.rows.len() {
                    return Err(PyValueError::new_err(format!("first move {p} out of range for position {i}")));
                }
                let line = search::Line::new(i as u32, e.clone(), slot.hist.clone());
                work.push((line, slot.rows[p as usize], slot.commands[p as usize]));
            }
        }
        let max_steps = max_steps.max(1);
        let threads = inner.threads.clone();
        py.allow_threads(|| {
            threads.install(|| work.par_iter_mut().for_each(|(l, r, c)| l.step(r, *c, max_steps)));
        });
        Ok(search::Lines {
            inner: Mutex::new(search::LinesInner {
                lines: work.into_iter().map(|(l, _, _)| l).collect(),
                max_steps,
                threads,
                side: usize::from(inner.cfg.side),
                tech_width: inner.tech_width,
                extras: inner.cfg.extras,
            }),
        })
    }

    /// Step 3: the effects (see `effects.rs`) of the rows `observe(net)` returns, in the same order, as
    /// `[rows, EFFECTS]`. Call it before `act`.
    fn effects<'py>(&self, py: Python<'py>, net: u16) -> PyResult<Bound<'py, numpy::PyArray2<i16>>> {
        let mut g = locked(self)?;
        let inner = &mut *g;
        let fx = py.allow_threads(|| inner.effects(net));
        let m = fx.len() / EFFECTS;
        PyArray1::from_vec(py, fx).reshape([m, EFFECTS])
    }

    /// Play row `picks[i]` (an index into that position's own rows) in slot `slots[i]`; `logp` and `value` are kept
    /// with the decision when the pool records. Returns how many picks were played.
    #[pyo3(signature = (slots, picks, logp=None, value=None))]
    fn act(
        &self,
        py: Python<'_>,
        slots: Vec<i64>,
        picks: Vec<i64>,
        logp: Option<Vec<f32>>,
        value: Option<Vec<f32>>,
    ) -> PyResult<usize> {
        if slots.len() != picks.len() {
            return Err(PyValueError::new_err("one pick per slot"));
        }
        let mut g = locked(self)?;
        let inner = &mut *g;
        let n = inner.slots.len();
        let mut work: Vec<Option<(i64, f32, f32)>> = vec![None; n];
        for (k, (&s, &p)) in slots.iter().zip(&picks).enumerate() {
            let s = usize::try_from(s).ok().filter(|&s| s < n).ok_or_else(|| PyValueError::new_err("slot out of range"))?;
            if work[s].is_some() {
                return Err(PyValueError::new_err(format!("slot {s} named twice")));
            }
            let lp = logp.as_ref().and_then(|v| v.get(k).copied()).unwrap_or(f32::NAN);
            let v = value.as_ref().and_then(|v| v.get(k).copied()).unwrap_or(f32::NAN);
            work[s] = Some((p, lp, v));
        }
        Ok(py.allow_threads(|| inner.act(&work)))
    }

    /// The games finished since the last call, as dicts; with `record`, also each game's network decisions as
    /// arrays (seat, net, turn, pick, moves, logp, value).
    fn finished<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let mut g = locked(self)?;
        let out = PyList::empty(py);
        let record = g.cfg.record;
        for r in std::mem::take(&mut g.done) {
            let spec = &g.specs[r.spec];
            let d = PyDict::new(py);
            d.set_item("game", r.spec)?;
            d.set_item("seed", spec.seed)?;
            d.set_item("tribes", spec.tribes.clone())?;
            d.set_item("map", spec.map)?;
            d.set_item("seats", spec.names.clone())?;
            d.set_item("winner", r.winner)?;
            d.set_item("how", HOW[usize::from(r.status)])?;
            d.set_item("reason", r.reason)?;
            d.set_item("turns", r.turns)?;
            d.set_item("decisions", r.decisions)?;
            d.set_item("stats", r.stats.to_py(py)?)?;
            if record {
                let t = &r.trace;
                let tr = PyDict::new(py);
                tr.set_item("seat", PyArray1::from_vec(py, t.iter().map(|x| x.seat).collect()))?;
                tr.set_item("net", PyArray1::from_vec(py, t.iter().map(|x| x.net).collect()))?;
                tr.set_item("turn", PyArray1::from_vec(py, t.iter().map(|x| x.turn).collect()))?;
                tr.set_item("pick", PyArray1::from_vec(py, t.iter().map(|x| x.pick).collect()))?;
                tr.set_item("moves", PyArray1::from_vec(py, t.iter().map(|x| x.moves).collect()))?;
                tr.set_item("logp", PyArray1::from_vec(py, t.iter().map(|x| x.logp).collect()))?;
                tr.set_item("value", PyArray1::from_vec(py, t.iter().map(|x| x.value).collect()))?;
                d.set_item("trace", tr)?;
            }
            out.append(d)?;
        }
        Ok(out)
    }
}

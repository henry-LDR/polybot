//! Training positions made on the fly, so no positions are ever stored: recorded human games are replayed from their
//! save files, and built-in-AI games are played from a seed. A `Stream` replays games on worker threads into a
//! buffer and hands out shuffled batches in the layout `polybot.shards.Batch` holds.
//!
//! A position is a decision of the recorded (or AI) player: the mover's fogged view, the rows `engine_fast.Batch`
//! would offer, and which row was played. Human positions are exactly those of `engine_fast.replay_decisions` (the old
//! exporter); AI positions are those of `polybot.gen_ai`.

use crate::effects::{self, EFFECTS};
use crate::extras::{self, History, EXTRA_GLOBALS, EXTRA_PLANES, FUTURE, LABEL_GLOBALS, LABEL_PLANES, STEP1_PLANES, STEP2_PLANES};
use crate::view::{self, Row, MAX_SEATS, MOVE_FIELDS, PLAYER_FIELDS, SCALAR_FIELDS, TILE_PLANES};
use numpy::{PyArray1, PyArrayMethods};
use polytopia_sim as engine;
use engine::{BotDifficulty, Command, Engine, NATURE};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use rayon::prelude::*;
use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Mutex;

const MIGHT: i32 = 4;
const AI_MOVES_PER_TURN: u32 = 400;

/// One training position.
struct Pos {
    tiles: Box<[i16]>,
    scalars: [i32; SCALAR_FIELDS],
    players: [i64; MAX_SEATS * PLAYER_FIELDS],
    tech: Box<[i16]>,
    rows: Box<[Row]>,
    target: i32,
    mover: u8,
    rating: f32,
    outcome: f32,
    game: i32,
    extra: Option<Box<Extra>>,
    /// Step 3: what each offered move does (see `effects`), in the order of `rows`.
    effects: Option<Box<[[i16; EFFECTS]]>>,
}

/// What to collect besides the view: the extra inputs and labels, and the move effects (which need the extras).
#[derive(Clone, Copy, Default)]
struct Want {
    /// Steps of extra inputs (0 for none; see `extras::steps_of`).
    extra: u8,
    effects: bool,
}

fn effects_of(e: &Engine, offer: &[(Row, Option<Command>)], x: &Extra) -> Box<[[i16; EFFECTS]]> {
    let cells = e.s.map.tiles.len();
    let mut out = Vec::with_capacity(offer.len());
    effects::effects(e, offer, &x.planes[(STEP1_PLANES + STEP2_PLANES) * cells..], &mut out);
    out.into_boxed_slice()
}

/// Step-1 inputs and labels of a position (see `extras`).
struct Extra {
    globals: [i32; EXTRA_GLOBALS],
    planes: Box<[i16]>,
    label_globals: [i32; LABEL_GLOBALS],
    label_planes: Box<[i16]>,
    future: [i32; FUTURE],
    /// The mover's first decision of its turn (where the value is trained when only turn starts are used).
    start: bool,
}

fn extra_of(e: &Engine, h: &History, steps: u8, start: bool) -> Box<Extra> {
    let cells = e.s.map.tiles.len();
    let mut x = Extra {
        globals: [-1; EXTRA_GLOBALS],
        planes: vec![0i16; EXTRA_PLANES * cells].into_boxed_slice(),
        label_globals: [-1; LABEL_GLOBALS],
        label_planes: vec![-1i16; LABEL_PLANES * cells].into_boxed_slice(),
        future: [-1; FUTURE],
        start,
    };
    h.globals(e, steps, &mut x.globals);
    extras::planes(e, h, steps, &mut x.planes);
    extras::labels(e, &mut x.label_globals, &mut x.label_planes);
    Box::new(x)
}

/// The futures, once the game is over.
fn fill_futures(out: &mut [Pos], h: &History) {
    for p in out.iter_mut() {
        if let Some(x) = p.extra.as_mut() {
            x.future = h.future(p.mover, p.scalars[1].max(0) as u32);
        }
    }
}

/// Where a game comes from.
#[derive(Clone)]
enum Source {
    /// A recorded game: its save file and the two seats' ratings.
    Human { path: String, ratings: [f32; 2] },
    /// A built-in-AI game: both seats at the same difficulty.
    Ai { seed: i32, tribes: Vec<i32>, map: i32, handicap: i32 },
}

#[derive(Default, Clone, Copy)]
struct Counts {
    games: u64,
    failed: u64,
    positions: u64,
    not_offered: u64,
    skipped: u64,
    truncated: u64,
}

impl Counts {
    fn add(&mut self, o: &Counts) {
        self.games += o.games;
        self.failed += o.failed;
        self.positions += o.positions;
        self.not_offered += o.not_offered;
        self.skipped += o.skipped;
        self.truncated += o.truncated;
    }
}

/// The view of the player to move, and the offered rows, as a position (target, outcome and rating filled later).
fn snapshot(e: &Engine, side: usize, tw: usize, offer: &[(Row, Option<Command>)], target: usize, game: i32) -> Pos {
    let cells = side * side;
    let mut p = Pos {
        tiles: vec![-1i16; TILE_PLANES * cells].into_boxed_slice(),
        scalars: [-1; SCALAR_FIELDS],
        players: [-1; MAX_SEATS * PLAYER_FIELDS],
        tech: vec![-1i16; tw].into_boxed_slice(),
        rows: offer.iter().map(|(r, _)| *r).collect(),
        target: target as i32,
        mover: e.current_player(),
        rating: 1500.0,
        outcome: 0.5,
        game,
        extra: None,
        effects: None,
    };
    view::write_view(e, &mut p.tiles, &mut p.scalars, &mut p.players, &mut p.tech);
    p
}

fn outcome_of(mover: u8, winners: &[u8]) -> f32 {
    if winners.is_empty() {
        0.5
    } else if winners.contains(&mover) {
        1.0
    } else {
        0.0
    }
}

/// Every human decision of a recorded game, as `engine_fast.replay_decisions` collects them.
fn human_game(path: &str, ratings: [f32; 2], side: usize, tw: usize, game: i32, want: Want) -> Result<(Vec<Pos>, Counts), String> {
    let save = engine::engine::replay::SaveFile::open(path)?;
    let winners = Engine::from_state(save.current).game_winners();
    let mut e = Engine::from_state(save.initial);
    if e.s.map.tiles.len() != side * side {
        return Err(format!("the map has {} tiles, not {}", e.s.map.tiles.len(), side * side));
    }
    if save.commands.iter().any(|c| c.kind == 20) {
        e.start_match();
    }
    let mut out = Vec::new();
    let mut n = Counts { games: 1, ..Counts::default() };
    let mut hist = History::default();
    let mut started = false;
    for c in &save.commands {
        if c.kind == 20 || c.player == NATURE {
            continue;
        }
        if c.kind == 22 {
            if e.end_match().is_err() {
                e.s.current_command += 1;
            }
            continue;
        }
        if c.kind == 35 {
            if e.resign(c.n as u8).is_err() {
                e.s.current_command += 1;
            }
            continue;
        }
        let Some(cmd) = e.command_from_raw(c) else {
            n.skipped += 1;
            e.s.current_command += 1;
            continue;
        };
        if e.current_player() != c.player {
            return Err(format!("a record by player {} with player {} to move", c.player, e.current_player()));
        }
        if want.extra > 0 && !e.is_over() {
            started |= hist.update(&e);
        }
        let human = e.player(c.player).is_some_and(|p| !p.auto_play);
        if human && !e.is_over() {
            let offer = view::offered(&e);
            let key = view::sort_key(&view::row(&e, c.player, &cmd));
            match offer.iter().position(|(r, _)| view::sort_key(r) == key) {
                Some(pick) => {
                    let mut p = snapshot(&e, side, tw, &offer, pick, game);
                    p.outcome = outcome_of(c.player, &winners);
                    p.rating = match c.player {
                        1 => ratings[0],
                        2 => ratings[1],
                        _ => 1500.0,
                    };
                    if want.extra > 0 {
                        let x = extra_of(&e, &hist, want.extra, std::mem::take(&mut started));
                        if want.effects {
                            p.effects = Some(effects_of(&e, &offer, &x));
                        }
                        p.extra = Some(x);
                    }
                    out.push(p);
                }
                None => n.not_offered += 1,
            }
        }
        if catch_unwind(AssertUnwindSafe(|| e.apply_unchecked(cmd))).is_err() {
            return Err("the engine panicked applying a recorded command".into());
        }
    }
    fill_futures(&mut out, &hist);
    n.positions = out.len() as u64;
    Ok((out, n))
}

/// Every decision of a built-in-AI game (both seats), as `polybot.gen_ai` records them.
fn ai_game(src: (i32, &[i32], i32, i32), side: usize, tw: usize, action_limit: u32, game: i32, want: Want) -> Result<(Vec<Pos>, Counts), String> {
    let (seed, tribes, map, handicap) = src;
    let mut e = view::new_game(seed, side as u16, tribes, map, MIGHT)?;
    for p in e.s.players.iter_mut().filter(|p| p.id != NATURE) {
        p.handicap = handicap;
        p.auto_play = true;
    }
    let mut out = Vec::new();
    let mut n = Counts { games: 1, ..Counts::default() };
    let (mut decisions, mut this_turn) = (0u32, 0u32);
    let mut hist = History::default();
    let mut started = false;
    loop {
        if e.is_over() {
            break;
        }
        if decisions >= action_limit {
            n.truncated += 1;
            break;
        }
        if want.extra > 0 {
            started |= hist.update(&e);
        }
        let me = e.current_player();
        let mut cmd = e.ai_get_move();
        this_turn += 1;
        if this_turn > AI_MOVES_PER_TURN {
            cmd = Command::EndTurn;
        }
        if !matches!(cmd, Command::EndTurn | Command::Stay { .. }) && !e.is_legal(&cmd) {
            cmd = Command::EndTurn;
        }
        let offer = view::offered(&e);
        let key = view::sort_key(&view::row(&e, me, &cmd));
        if let Some(pick) = offer.iter().position(|(r, _)| view::sort_key(r) == key) {
            let mut p = snapshot(&e, side, tw, &offer, pick, game);
            if want.extra > 0 {
                let x = extra_of(&e, &hist, want.extra, std::mem::take(&mut started));
                if want.effects {
                    p.effects = Some(effects_of(&e, &offer, &x));
                }
                p.extra = Some(x);
            }
            out.push(p);
        } else {
            n.not_offered += 1;
        }
        let before = e.s.current_turn;
        decisions += 1;
        if catch_unwind(AssertUnwindSafe(|| e.apply_unchecked(cmd))).is_err() {
            return Err("the engine panicked applying an AI move".into());
        }
        if matches!(cmd, Command::EndTurn) || e.s.current_turn != before || e.current_player() != me {
            this_turn = 0;
        }
    }
    let winners = if e.is_over() { e.game_winners() } else { Vec::new() };
    for p in &mut out {
        p.outcome = outcome_of(p.mover, &winners);
    }
    fill_futures(&mut out, &hist);
    n.positions = out.len() as u64;
    Ok((out, n))
}

/// A small deterministic generator (xorshift64*), so a seed gives the same batches on every machine.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

struct Inner {
    sources: Vec<Source>,
    game_nos: Vec<i32>,
    order: Vec<usize>,
    next: usize,
    shuffle: bool,
    buffer: VecDeque<Pos>,
    capacity: usize,
    rng: Rng,
    threads: rayon::ThreadPool,
    chunk: usize,
    side: usize,
    tech_width: usize,
    action_limit: u32,
    want: Want,
    counts: Counts,
}

impl Inner {
    /// Replay games until the buffer is full or no games are left.
    fn fill(&mut self) {
        while self.buffer.len() < self.capacity && self.next < self.order.len() {
            let end = (self.next + self.chunk).min(self.order.len());
            let picked: Vec<usize> = self.order[self.next..end].to_vec();
            self.next = end;
            let (sources, game_nos) = (&self.sources, &self.game_nos);
            let (side, tw, limit, want) = (self.side, self.tech_width, self.action_limit, self.want);
            let results: Vec<Result<(Vec<Pos>, Counts), String>> = self.threads.install(|| {
                picked
                    .par_iter()
                    .map(|&i| {
                        let game = game_nos[i];
                        catch_unwind(AssertUnwindSafe(|| match &sources[i] {
                            Source::Human { path, ratings } => human_game(path, *ratings, side, tw, game, want),
                            Source::Ai { seed, tribes, map, handicap } => {
                                ai_game((*seed, tribes, *map, *handicap), side, tw, limit, game, want)
                            }
                        }))
                        .unwrap_or_else(|_| Err("the engine panicked".into()))
                    })
                    .collect()
            });
            for r in results {
                match r {
                    Ok((positions, n)) => {
                        self.counts.add(&n);
                        self.buffer.extend(positions);
                    }
                    Err(_) => {
                        self.counts.games += 1;
                        self.counts.failed += 1;
                    }
                }
            }
        }
    }

    fn take(&mut self, n: usize) -> Vec<Pos> {
        self.fill();
        let k = n.min(self.buffer.len());
        let mut out = Vec::with_capacity(k);
        for _ in 0..k {
            let p = if self.shuffle {
                let j = self.rng.below(self.buffer.len());
                self.buffer.swap_remove_back(j).expect("index in range")
            } else {
                self.buffer.pop_front().expect("buffer not empty")
            };
            out.push(p);
        }
        out
    }
}

/// Training positions replayed from games on worker threads; see the module documentation.
#[pyclass(module = "polybot_core")]
pub struct Stream {
    inner: Mutex<Inner>,
}



fn handicap(difficulty: &str) -> PyResult<i32> {
    let d = difficulty.parse::<BotDifficulty>().map_err(|e| PyValueError::new_err(format!("{difficulty:?}: {e}")))?;
    Ok(engine::ai::decide::handicap_from_difficulty(d))
}

#[pymethods]
impl Stream {
    /// `human`: recorded games as `(save path, rating of seat 1, rating of seat 2, game number)`; the path is
    /// `init.bin+cur.bin` (or any form `replay_decisions` reads). `ai`: built-in-AI games as `(seed, tribes, map,
    /// difficulty, game number)`. One pass over all of them, in a shuffled order when `shuffle`; positions are drawn
    /// at random from a buffer of `buffer` positions (in order when not shuffled).
    #[new]
    #[pyo3(signature = (human=Vec::new(), ai=Vec::new(), side=14, buffer=32768, shuffle=true, seed=0, workers=0, chunk=0, action_limit=3000, extras=None, effects=false))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        human: Vec<(String, f32, f32, i32)>,
        ai: Vec<(i64, Vec<i32>, i32, String, i32)>,
        side: usize,
        buffer: usize,
        shuffle: bool,
        seed: u64,
        workers: usize,
        chunk: usize,
        action_limit: u32,
        extras: Option<&Bound<'_, PyAny>>,
        effects: bool,
    ) -> PyResult<Self> {
        let steps = extras::steps_of(extras)?;
        if effects && steps < extras::ALL_STEPS {
            return Err(PyValueError::new_err("effects=True needs extras=True (or 3)"));
        }
        let mut sources = Vec::with_capacity(human.len() + ai.len());
        let mut game_nos = Vec::with_capacity(sources.capacity());
        for (path, r1, r2, no) in human {
            sources.push(Source::Human { path, ratings: [r1, r2] });
            game_nos.push(no);
        }
        for (s, tribes, map, difficulty, no) in ai {
            let seed = i32::try_from(s).map_err(|_| PyValueError::new_err("seed out of range"))?;
            sources.push(Source::Ai { seed, tribes, map, handicap: handicap(&difficulty)? });
            game_nos.push(no);
        }
        let threads = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mut rng = Rng::new(seed);
        let mut order: Vec<usize> = (0..sources.len()).collect();
        if shuffle {
            for i in (1..order.len()).rev() {
                order.swap(i, rng.below(i + 1));
            }
        }
        let chunk = if chunk == 0 { 4 * threads.current_num_threads() } else { chunk };
        Ok(Stream {
            inner: Mutex::new(Inner {
                sources,
                game_nos,
                order,
                next: 0,
                shuffle,
                buffer: VecDeque::new(),
                capacity: buffer.max(1),
                rng,
                threads,
                chunk,
                side,
                tech_width: view::tech_width(),
                action_limit,
                want: Want { extra: steps, effects },
                counts: Counts::default(),
            }),
        })
    }

    /// The next `n` positions (fewer at the end; `None` once every game is used up) as `(tiles, scalars, players,
    /// tech, rating, moves, move_pos, target_flat, outcome, game)`: the fields of `polybot.shards.Batch` (rating not
    /// yet normalised) plus each position's game number; with `extras`, then also `(extra_globals, extra_planes,
    /// label_globals, label_planes, future, turn_start)` (see `extras.rs`); with `effects`, then also each move's effects
    /// `[moves, EFFECTS]` (see `effects.rs`).
    fn batch<'py>(&self, py: Python<'py>, n: usize) -> PyResult<Option<Bound<'py, PyTuple>>> {
        let mut g = self.inner.try_lock().map_err(|_| PyValueError::new_err("the stream is in use by another thread"))?;
        let inner = &mut *g;
        let side = inner.side;
        let tw = inner.tech_width;
        let picked = py.allow_threads(|| inner.take(n));
        if picked.is_empty() {
            return Ok(None);
        }
        let k = picked.len();
        let cells = side * side;
        let m: usize = picked.iter().map(|p| p.rows.len()).sum();
        let mut tiles = Vec::with_capacity(k * TILE_PLANES * cells);
        let mut scalars = Vec::with_capacity(k * SCALAR_FIELDS);
        let mut players = Vec::with_capacity(k * MAX_SEATS * PLAYER_FIELDS);
        let mut tech = Vec::with_capacity(k * tw);
        let mut rating = Vec::with_capacity(k);
        let mut moves = Vec::with_capacity(m * MOVE_FIELDS);
        let mut move_pos = Vec::with_capacity(m);
        let mut target = Vec::with_capacity(k);
        let mut outcome = Vec::with_capacity(k);
        let mut game = Vec::with_capacity(k);
        for (i, p) in picked.iter().enumerate() {
            tiles.extend_from_slice(&p.tiles);
            scalars.extend_from_slice(&p.scalars);
            players.extend(p.players.iter().map(|&v| v as i32));
            tech.extend_from_slice(&p.tech);
            rating.push(p.rating);
            target.push((move_pos.len() + p.target as usize) as i64);
            for r in p.rows.iter() {
                moves.extend(r.iter().map(|&v| i64::from(v)));
                move_pos.push(i as i64);
            }
            outcome.push(p.outcome);
            game.push(p.game);
        }
        let mut items: Vec<Bound<'py, PyAny>> = vec![
            PyArray1::from_vec(py, tiles).reshape([k, TILE_PLANES, cells])?.into_any(),
            PyArray1::from_vec(py, scalars).reshape([k, SCALAR_FIELDS])?.into_any(),
            PyArray1::from_vec(py, players).reshape([k, MAX_SEATS, PLAYER_FIELDS])?.into_any(),
            PyArray1::from_vec(py, tech).reshape([k, tw])?.into_any(),
            PyArray1::from_vec(py, rating).into_any(),
            PyArray1::from_vec(py, moves).reshape([m, MOVE_FIELDS])?.into_any(),
            PyArray1::from_vec(py, move_pos).into_any(),
            PyArray1::from_vec(py, target).into_any(),
            PyArray1::from_vec(py, outcome).into_any(),
            PyArray1::from_vec(py, game).into_any(),
        ];
        if inner.want.extra > 0 {
            let (mut xg, mut xp, mut lg, mut lp, mut fu) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let mut st: Vec<bool> = Vec::with_capacity(picked.len());
            for p in &picked {
                let x = p.extra.as_ref().expect("extras were collected");
                xg.extend_from_slice(&x.globals);
                xp.extend_from_slice(&x.planes);
                lg.extend_from_slice(&x.label_globals);
                lp.extend_from_slice(&x.label_planes);
                fu.extend_from_slice(&x.future);
                st.push(x.start);
            }
            items.push(PyArray1::from_vec(py, xg).reshape([k, EXTRA_GLOBALS])?.into_any());
            items.push(PyArray1::from_vec(py, xp).reshape([k, EXTRA_PLANES, cells])?.into_any());
            items.push(PyArray1::from_vec(py, lg).reshape([k, LABEL_GLOBALS])?.into_any());
            items.push(PyArray1::from_vec(py, lp).reshape([k, LABEL_PLANES, cells])?.into_any());
            items.push(PyArray1::from_vec(py, fu).reshape([k, FUTURE])?.into_any());
            items.push(PyArray1::from_vec(py, st).into_any());
        }
        if inner.want.effects {
            let mut fx: Vec<i16> = Vec::with_capacity(m * EFFECTS);
            for p in &picked {
                for f in p.effects.as_ref().expect("effects were collected").iter() {
                    fx.extend_from_slice(f);
                }
            }
            items.push(PyArray1::from_vec(py, fx).reshape([m, EFFECTS])?.into_any());
        }
        Ok(Some(PyTuple::new(py, items)?))
    }

    /// Games used so far and what came of them.
    fn counts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let g = self.inner.try_lock().map_err(|_| PyValueError::new_err("the stream is in use by another thread"))?;
        let d = PyDict::new(py);
        d.set_item("games", g.counts.games)?;
        d.set_item("failed", g.counts.failed)?;
        d.set_item("positions", g.counts.positions)?;
        d.set_item("not_offered", g.counts.not_offered)?;
        d.set_item("skipped", g.counts.skipped)?;
        d.set_item("truncated", g.counts.truncated)?;
        d.set_item("buffered", g.buffer.len())?;
        d.set_item("games_left", g.order.len() - g.next)?;
        Ok(d)
    }
}

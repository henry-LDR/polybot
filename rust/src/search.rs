//! Search inside the turn (item 28 of docs/mechanics_and_ideas.md), kept honest.
//!
//! `Pool.fork` copies the games waiting on a network into lines, one per candidate first move; Python then plays each
//! line on with the network's policy (`observe`, `act`, as on the pool) and scores where it stops with the value.
//! The opponent does not move during the turn, so a line shows what the mover's own moves lead to. But the copies
//! hold the whole truth, so a line stops before any move that would show the mover something it does not know yet:
//! a move that explores a tile, brings an enemy unit into view or meets a tribe (the line is put back to before it),
//! and examining ruins, whose reward is random. A line also stops when the mover ends its turn, after `max_steps`
//! moves, or when the game is over.

use crate::effects::{self, EFFECTS};
use crate::extras::{self, History, EXTRA_GLOBALS, EXTRA_PLANES};
use crate::view::{self, Row, MAX_SEATS, MOVE_FIELDS, PLAYER_FIELDS, SCALAR_FIELDS, TILE_PLANES};
use engine::{Command, Engine, NATURE};
use numpy::{PyArray1, PyArrayMethods};
use polytopia_sim as engine;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Mutex};

pub const LIVE: u8 = 0;
/// The mover chose to end its turn (or the move ended it).
pub const ENDED: u8 = 1;
/// The next move would have shown hidden information.
pub const REVEAL: u8 = 2;
/// `max_steps` moves were played.
pub const CAP: u8 = 3;
pub const WON: u8 = 4;
pub const LOST: u8 = 5;
/// The engine failed on a move (the line is put back to before it).
pub const FAILED: u8 = 6;

const EXAMINE_RUINS: i32 = 14;

/// What the mover knows that a move could add to: tiles explored, tribes met, enemy units in view.
#[derive(PartialEq)]
struct Known {
    explored: usize,
    met: usize,
    enemies: Vec<u32>,
}

fn known(e: &Engine, me: u8) -> Known {
    let mut enemies: Vec<u32> =
        e.s.units
            .iter()
            .filter(|u| u.owner != me && u.owner != 0 && u.owner != NATURE)
            .filter(|u| {
                e.visible_unit_for(u.coordinates, me)
                    .is_some_and(|v| v.id == u.id)
            })
            .map(|u| u.id)
            .collect();
    enemies.sort_unstable();
    Known {
        explored: (0..e.s.map.tiles.len())
            .filter(|&i| e.is_explored(me, i))
            .count(),
        met: e.player_runtime(me).map_or(0, |r| r.known_players.len()),
        enemies,
    }
}

/// Whether `after` shows the mover something `before` did not (units leaving its view do not count).
fn reveals(before: &Known, after: &Known) -> bool {
    after.explored > before.explored
        || after.met > before.met
        || after
            .enemies
            .iter()
            .any(|id| before.enemies.binary_search(id).is_err())
}

pub struct Line {
    root: u32,
    game: Engine,
    hist: History,
    mover: u8,
    rows: Vec<Row>,
    commands: Vec<Option<Command>>,
    status: u8,
    steps: u32,
}

impl Line {
    pub fn new(root: u32, game: Engine, hist: History) -> Line {
        let mover = game.current_player();
        Line {
            root,
            game,
            hist,
            mover,
            rows: Vec::new(),
            commands: Vec::new(),
            status: LIVE,
            steps: 0,
        }
    }

    /// Play `cmd` (offered as `row`) on the line, or stop the line before it (see the module documentation).
    pub fn step(&mut self, row: &Row, cmd: Option<Command>, max_steps: u32) {
        self.rows.clear();
        self.commands.clear();
        let Some(cmd) = cmd else {
            self.status = ENDED;
            return;
        };
        if matches!(cmd, Command::EndTurn) {
            self.status = ENDED;
            return;
        }
        if row[0] == EXAMINE_RUINS {
            self.status = REVEAL;
            return;
        }
        let before = known(&self.game, self.mover);
        let backup = self.game.clone();
        if catch_unwind(AssertUnwindSafe(|| self.game.apply_unchecked(cmd))).is_err() {
            self.game = backup;
            self.status = FAILED;
            return;
        }
        if self.game.is_over() {
            self.status = if self.game.game_winners().contains(&self.mover) {
                WON
            } else {
                LOST
            };
            return;
        }
        if self.game.current_player() != self.mover {
            self.game = backup;
            self.status = ENDED;
            return;
        }
        if reveals(&before, &known(&self.game, self.mover)) {
            self.game = backup;
            self.status = REVEAL;
            return;
        }
        self.steps += 1;
        if self.steps >= max_steps {
            self.status = CAP;
            return;
        }
        self.offer();
    }

    /// Fill the offered rows of a live line (it ends if there are none).
    pub fn offer(&mut self) {
        let offer = view::offered(&self.game);
        if offer.is_empty() {
            self.status = ENDED;
        } else {
            (self.rows, self.commands) = offer.into_iter().unzip();
        }
    }
}

pub struct LinesInner {
    pub lines: Vec<Line>,
    pub max_steps: u32,
    pub threads: Arc<rayon::ThreadPool>,
    pub side: usize,
    pub tech_width: usize,
    /// Steps of extra inputs (0 for none; see `extras::steps_of`).
    pub extras: u8,
}

/// The lines of one search; see the module documentation.
#[pyclass(module = "polybot_core")]
pub struct Lines {
    pub inner: Mutex<LinesInner>,
}

fn locked(l: &Lines) -> PyResult<std::sync::MutexGuard<'_, LinesInner>> {
    l.inner
        .try_lock()
        .map_err(|_| PyValueError::new_err("the lines are in use by another thread"))
}

type Views = (Vec<i16>, Vec<i32>, Vec<i64>, Vec<i16>);

impl LinesInner {
    fn views(&mut self, live_only: bool) -> (Vec<i64>, Views) {
        let cells = self.side * self.side;
        let width = self.tech_width.max(1);
        let tw = self.tech_width;
        let (tp, sp, pp) = (
            TILE_PLANES * cells,
            SCALAR_FIELDS,
            MAX_SEATS * PLAYER_FIELDS,
        );
        let (ids, mut targets): (Vec<i64>, Vec<&mut Line>) = self
            .lines
            .iter_mut()
            .enumerate()
            .filter(|(_, l)| !live_only || l.status == LIVE)
            .map(|(i, l)| (i as i64, l))
            .unzip();
        let k = ids.len();
        let (mut t, mut s, mut p, mut q) = (
            vec![-1; k * tp],
            vec![-1; k * sp],
            vec![-1; k * pp],
            vec![-1; k * width],
        );
        self.threads.install(|| {
            t.par_chunks_mut(tp.max(1))
                .zip(s.par_chunks_mut(sp))
                .zip(p.par_chunks_mut(pp))
                .zip(q.par_chunks_mut(width))
                .zip(targets.par_iter_mut())
                .for_each(|((((t, s), p), q), l)| view::write_view(&l.game, t, s, p, &mut q[..tw]))
        });
        (ids, (t, s, p, q))
    }

    fn extras(&mut self, live_only: bool) -> (Vec<i32>, Vec<i16>) {
        let cells = self.side * self.side;
        let steps = self.extras;
        let mut targets: Vec<&mut Line> = self
            .lines
            .iter_mut()
            .filter(|l| !live_only || l.status == LIVE)
            .collect();
        let k = targets.len();
        let (mut g, mut p) = (
            vec![-1i32; k * EXTRA_GLOBALS],
            vec![0i16; k * EXTRA_PLANES * cells],
        );
        self.threads.install(|| {
            g.par_chunks_mut(EXTRA_GLOBALS)
                .zip(p.par_chunks_mut((EXTRA_PLANES * cells).max(1)))
                .zip(targets.par_iter_mut())
                .for_each(|((g, p), l)| {
                    l.hist.globals(&l.game, steps, g);
                    extras::planes(&l.game, &l.hist, steps, p);
                })
        });
        (g, p)
    }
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

type Extras<'py> = (
    Bound<'py, numpy::PyArray2<i32>>,
    Bound<'py, numpy::PyArray3<i16>>,
);

#[pymethods]
impl Lines {
    /// How many lines are still being played.
    fn live(&self) -> PyResult<usize> {
        Ok(locked(self)?
            .lines
            .iter()
            .filter(|l| l.status == LIVE)
            .count())
    }

    /// For every line, in order: the waiting position it came from (its index in the pool's `observe`).
    fn roots(&self) -> PyResult<Vec<u32>> {
        Ok(locked(self)?.lines.iter().map(|l| l.root).collect())
    }

    /// For every line, in order: why it stopped (`LIVE` while it goes on) and how many moves it played.
    fn status(&self) -> PyResult<(Vec<u8>, Vec<u32>)> {
        let g = locked(self)?;
        Ok(g.lines.iter().map(|l| (l.status, l.steps)).unzip())
    }

    /// The live lines as the pool's `observe` gives positions: `(lines, tiles, scalars, players, tech, offsets,
    /// rows)`.
    fn observe<'py>(&self, py: Python<'py>) -> PyResult<Observation<'py>> {
        let mut g = locked(self)?;
        let inner = &mut *g;
        let cells = inner.side * inner.side;
        let width = inner.tech_width.max(1);
        let (ids, (t, s, p, q)) = py.allow_threads(|| inner.views(true));
        let mut offsets = vec![0i64];
        let mut rows: Vec<i32> = Vec::new();
        for &i in &ids {
            for r in &inner.lines[i as usize].rows {
                rows.extend_from_slice(r);
            }
            offsets.push((rows.len() / MOVE_FIELDS) as i64);
        }
        let (k, m) = (ids.len(), rows.len() / MOVE_FIELDS);
        Ok((
            PyArray1::from_vec(py, ids),
            PyArray1::from_vec(py, t).reshape([k, TILE_PLANES, cells])?,
            PyArray1::from_vec(py, s).reshape([k, SCALAR_FIELDS])?,
            PyArray1::from_vec(py, p).reshape([k, MAX_SEATS, PLAYER_FIELDS])?,
            PyArray1::from_vec(py, q).reshape([k, width])?,
            PyArray1::from_vec(py, offsets),
            PyArray1::from_vec(py, rows).reshape([m, MOVE_FIELDS])?,
        ))
    }

    /// The extra inputs of the live lines, as the pool's `extras` (needs a pool made with `extras=True`).
    fn extras<'py>(&self, py: Python<'py>) -> PyResult<Extras<'py>> {
        self.extras_of(py, true)
    }

    /// The effects of the live lines' rows, as the pool's `effects`.
    fn effects<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray2<i16>>> {
        let mut g = locked(self)?;
        let inner = &mut *g;
        let mut targets: Vec<&mut Line> = inner
            .lines
            .iter_mut()
            .filter(|l| l.status == LIVE)
            .collect();
        let per: Vec<Vec<[i16; EFFECTS]>> = py.allow_threads(|| {
            inner.threads.install(|| {
                targets
                    .par_iter_mut()
                    .map(|l| {
                        let cells = l.game.s.map.tiles.len();
                        let mut threat = vec![0i16; effects::THREAT_PLANES * cells];
                        effects::threat(&l.game, &mut threat);
                        let offer: Vec<(Row, Option<Command>)> = l
                            .rows
                            .iter()
                            .copied()
                            .zip(l.commands.iter().copied())
                            .collect();
                        let mut out = Vec::with_capacity(offer.len());
                        effects::effects(&l.game, &offer, &threat, &mut out);
                        out
                    })
                    .collect()
            })
        });
        let fx: Vec<i16> = per.into_iter().flatten().flatten().collect();
        let m = fx.len() / EFFECTS;
        PyArray1::from_vec(py, fx).reshape([m, EFFECTS])
    }

    /// Play row `picks[i]` (within that line's own rows) on line `lines[i]`.
    fn act(&self, py: Python<'_>, lines: Vec<i64>, picks: Vec<i64>) -> PyResult<()> {
        if lines.len() != picks.len() {
            return Err(PyValueError::new_err("one pick per line"));
        }
        let mut g = locked(self)?;
        let inner = &mut *g;
        let mut work: Vec<Option<i64>> = vec![None; inner.lines.len()];
        for (&l, &p) in lines.iter().zip(&picks) {
            let line = usize::try_from(l)
                .ok()
                .and_then(|l| inner.lines.get(l))
                .filter(|l| l.status == LIVE);
            let line =
                line.ok_or_else(|| PyValueError::new_err(format!("line {l} is not live")))?;
            if p < 0 || p as usize >= line.rows.len() {
                return Err(PyValueError::new_err(format!(
                    "pick {p} out of range for line {l}"
                )));
            }
            work[l as usize] = Some(p);
        }
        let max_steps = inner.max_steps;
        let lines_ = &mut inner.lines;
        py.allow_threads(|| {
            inner.threads.install(|| {
                lines_
                    .par_iter_mut()
                    .zip(work.par_iter())
                    .for_each(|(line, w)| {
                        if let Some(p) = w {
                            let (row, cmd) = (line.rows[*p as usize], line.commands[*p as usize]);
                            line.step(&row, cmd, max_steps);
                        }
                    })
            })
        });
        Ok(())
    }

    /// Every line's position where it stopped (or now, if still live), as `(lines, tiles, scalars, players, tech)`,
    /// for scoring with the value.
    fn final_views<'py>(&self, py: Python<'py>) -> PyResult<FinalViews<'py>> {
        let mut g = locked(self)?;
        let inner = &mut *g;
        let cells = inner.side * inner.side;
        let width = inner.tech_width.max(1);
        let (ids, (t, s, p, q)) = py.allow_threads(|| inner.views(false));
        let k = ids.len();
        Ok((
            PyArray1::from_vec(py, ids),
            PyArray1::from_vec(py, t).reshape([k, TILE_PLANES, cells])?,
            PyArray1::from_vec(py, s).reshape([k, SCALAR_FIELDS])?,
            PyArray1::from_vec(py, p).reshape([k, MAX_SEATS, PLAYER_FIELDS])?,
            PyArray1::from_vec(py, q).reshape([k, width])?,
        ))
    }

    /// The extra inputs of every line where it stopped, in the order of `final_views`.
    fn final_extras<'py>(&self, py: Python<'py>) -> PyResult<Extras<'py>> {
        self.extras_of(py, false)
    }
}

type FinalViews<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, numpy::PyArray3<i16>>,
    Bound<'py, numpy::PyArray2<i32>>,
    Bound<'py, numpy::PyArray3<i64>>,
    Bound<'py, numpy::PyArray2<i16>>,
);

impl Lines {
    fn extras_of<'py>(&self, py: Python<'py>, live_only: bool) -> PyResult<Extras<'py>> {
        let mut g = locked(self)?;
        if g.extras == 0 {
            return Err(PyValueError::new_err(
                "the pool was made without extras=True",
            ));
        }
        let inner = &mut *g;
        let cells = inner.side * inner.side;
        let (gl, pl) = py.allow_threads(|| inner.extras(live_only));
        let k = gl.len() / EXTRA_GLOBALS;
        Ok((
            PyArray1::from_vec(py, gl).reshape([k, EXTRA_GLOBALS])?,
            PyArray1::from_vec(py, pl).reshape([k, EXTRA_PLANES, cells])?,
        ))
    }
}

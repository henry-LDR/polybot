//! Item 9 of docs/mechanics_and_ideas.md: fresh maps from the simulator's map generator, covered with fog a few scouts
//! would leave, for pretraining the "what's under the fog" output without playing any games.
//!
//! Each map is a new two-player Might game (random tribes and map type) at its start. The player to move then gets
//! 0-5 scout walks (the engine's `explorer_walk`, 2-14 steps each, from its capital or a tile it has already
//! explored), so the fog ranges from the starting view to a good part of the map.

use crate::extras::{self, History, EXTRA_GLOBALS, EXTRA_PLANES, LABEL_GLOBALS, LABEL_PLANES};
use crate::view::{self, MAX_SEATS, PLAYER_FIELDS, SCALAR_FIELDS, TILE_PLANES};
use numpy::{PyArray1, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use rayon::prelude::*;
use std::panic::{catch_unwind, AssertUnwindSafe};

const TRIBES: std::ops::RangeInclusive<i32> = 2..=17;
const MIGHT: i32 = 4;

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn range(&mut self, lo: i32, hi: i32) -> i32 {
        lo + (self.next() % (hi - lo + 1) as u64) as i32
    }
}

struct Map {
    tiles: Vec<i16>,
    scalars: [i32; SCALAR_FIELDS],
    players: [i64; MAX_SEATS * PLAYER_FIELDS],
    tech: Vec<i16>,
    globals: [i32; EXTRA_GLOBALS],
    planes: Vec<i16>,
    labels: Vec<i16>,
}

fn one_map(seed: i64, side: u16, tw: usize) -> Option<Map> {
    let mut rng = Rng::new(seed as u64);
    let a = rng.range(*TRIBES.start(), *TRIBES.end());
    let mut b = rng.range(*TRIBES.start(), *TRIBES.end() - 1);
    if b >= a {
        b += 1;
    }
    let map = rng.range(1, 6);
    let game_seed = (seed % i64::from(i32::MAX)) as i32;
    let mut e = view::new_game(game_seed, side, &[a, b], map, MIGHT).ok()?;
    let me = e.current_player();
    let cells = e.s.map.tiles.len();
    let capital = e.s.map.tiles.iter().find(|t| t.capital_of == me).map(|t| t.coordinates)?;
    for _ in 0..rng.range(0, 5) {
        let explored: Vec<usize> = (0..cells).filter(|&i| e.is_explored(me, i)).collect();
        let from = if rng.range(0, 2) == 0 || explored.is_empty() {
            capital
        } else {
            e.s.map.tiles[explored[rng.range(0, explored.len() as i32 - 1) as usize]].coordinates
        };
        let steps = rng.range(2, 14);
        e.explorer_walk(me, from, steps);
    }
    let mut m = Map {
        tiles: vec![-1; TILE_PLANES * cells],
        scalars: [-1; SCALAR_FIELDS],
        players: [-1; MAX_SEATS * PLAYER_FIELDS],
        tech: vec![-1; tw.max(1)],
        globals: [-1; EXTRA_GLOBALS],
        planes: vec![0; EXTRA_PLANES * cells],
        labels: vec![-1; LABEL_PLANES * cells],
    };
    view::write_view(&e, &mut m.tiles, &mut m.scalars, &mut m.players, &mut m.tech[..tw]);
    let mut hist = History::default();
    hist.update(&e);
    hist.globals(&e, extras::ALL_STEPS, &mut m.globals);
    extras::planes(&e, &hist, extras::ALL_STEPS, &mut m.planes);
    let mut unused = [0; LABEL_GLOBALS];
    extras::labels(&e, &mut unused, &mut m.labels);
    Some(m)
}

/// Fresh maps with scout fog, `batch(n)` at a time; see the module documentation.
#[pyclass(module = "polybot_core")]
pub struct Maps {
    next: i64,
    side: u16,
    tech_width: usize,
    threads: rayon::ThreadPool,
}

#[pymethods]
impl Maps {
    /// Maps are numbered from 2,000,000,000 + 10,000,000 x `seed` upwards, so every call of `batch` gives new ones.
    #[new]
    #[pyo3(signature = (seed=0, side=14, workers=0))]
    fn new(seed: i64, side: u16, workers: usize) -> PyResult<Self> {
        let threads = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Maps { next: 2_000_000_000 + 10_000_000 * seed, side, tech_width: view::tech_width(), threads })
    }

    /// `n` new maps as `(tiles, scalars, players, tech, extra_globals, extra_planes, label_planes)`: the view of the
    /// player to move, its step-1 inputs, and what is under its fog (as `Stream` gives them). A map the generator
    /// cannot make is skipped, so a batch can hold a few fewer.
    fn batch<'py>(&mut self, py: Python<'py>, n: usize) -> PyResult<Bound<'py, PyTuple>> {
        let (side, tw) = (self.side, self.tech_width);
        let seeds: Vec<i64> = (0..n as i64).map(|k| self.next + k).collect();
        self.next += n as i64;
        let threads = &self.threads;
        let maps: Vec<Map> = py.allow_threads(|| {
            threads.install(|| {
                seeds
                    .par_iter()
                    .filter_map(|&s| catch_unwind(AssertUnwindSafe(|| one_map(s, side, tw))).ok().flatten())
                    .collect()
            })
        });
        let k = maps.len();
        let cells = usize::from(side) * usize::from(side);
        let width = tw.max(1);
        let (mut t, mut s, mut p, mut q, mut g, mut x, mut l) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for m in &maps {
            t.extend_from_slice(&m.tiles);
            s.extend_from_slice(&m.scalars);
            p.extend_from_slice(&m.players);
            q.extend_from_slice(&m.tech);
            g.extend_from_slice(&m.globals);
            x.extend_from_slice(&m.planes);
            l.extend_from_slice(&m.labels);
        }
        let items: Vec<Bound<'py, PyAny>> = vec![
            PyArray1::from_vec(py, t).reshape([k, TILE_PLANES, cells])?.into_any(),
            PyArray1::from_vec(py, s).reshape([k, SCALAR_FIELDS])?.into_any(),
            PyArray1::from_vec(py, p).reshape([k, MAX_SEATS, PLAYER_FIELDS])?.into_any(),
            PyArray1::from_vec(py, q).reshape([k, width])?.into_any(),
            PyArray1::from_vec(py, g).reshape([k, EXTRA_GLOBALS])?.into_any(),
            PyArray1::from_vec(py, x).reshape([k, EXTRA_PLANES, cells])?.into_any(),
            PyArray1::from_vec(py, l).reshape([k, LABEL_PLANES, cells])?.into_any(),
        ];
        PyTuple::new(py, items)
    }
}

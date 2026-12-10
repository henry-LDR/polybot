//! Per-game measures, read from the full game state as the game is played (no extra games): each seat's numbers at
//! the start of chosen turns, when it reached 2 and 3 cities, when it lost its capital, its city-reward choices, and
//! its kills and losses at the end.

use crate::view::CITY;
use polytopia_sim as engine;
use engine::rules::economy;
use engine::Engine;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Turns at whose start each seat's numbers are noted.
pub const CHECKPOINTS: [u32; 9] = [5, 6, 8, 10, 15, 20, 30, 40, 50];
/// The parts of the score, in this order.
pub const SCORE_PARTS: [&str; 6] = ["units", "territory", "exploration", "cities", "buildings", "techs"];

/// A seat's numbers at the start of one of its turns.
#[derive(Clone, Default)]
pub struct Snapshot {
    pub turn: u32,
    pub stars: i32,
    pub income: i32,
    pub score: i64,
    pub parts: [i32; 6],
    pub cities: i32,
    pub city_levels: i32,
    pub units: i32,
    pub army_value: i32,
    pub techs: i32,
    pub explored: i32,
}

#[derive(Clone, Default)]
pub struct SeatStats {
    pub snapshots: Vec<Snapshot>,
    pub second_city_turn: Option<u32>,
    pub third_city_turn: Option<u32>,
    pub capital_tile: Option<usize>,
    pub capital_lost_turn: Option<u32>,
    /// City-reward choices by the game's reward number.
    pub rewards: [u16; 16],
    pub kills: u32,
    pub casualties: u32,
    pub final_score: i64,
}

#[derive(Clone, Default)]
pub struct GameStats {
    /// Index 0 unused; seats are player ids 1..
    pub seats: Vec<SeatStats>,
}

/// The six parts of `p`'s score, as the simulator's `compute_score` adds them up.
pub fn score_parts(e: &Engine, p: u8) -> [i32; 6] {
    let (mut owned, mut explored, mut city, mut culture) = (0, 0, 0, 0);
    for t in &e.s.map.tiles {
        if t.owner == p {
            owned += 1;
            if t.improvement != 0 {
                let s = e.improvement_score(t.coordinates);
                if t.improvement == CITY {
                    city += s;
                } else {
                    culture += s;
                }
            }
        }
        if e.is_explored(p, t.index as usize) {
            explored += 1;
        }
    }
    let units: i32 = e.s.units.iter().filter(|u| u.owner == p).map(|u| e.unit_score(u)).sum();
    let tech: i32 = e.techs(p).iter().filter_map(|&tc| e.t.tech(tc)).map(|td| economy::tech_score_points(td.cost)).sum();
    [units, owned * economy::TILE_VALUE, explored * economy::EXPLORE_VALUE, city, culture, tech]
}

fn snapshot(e: &Engine, p: u8, turn: u32) -> Snapshot {
    let (mut cities, mut levels, mut explored) = (0, 0, 0);
    for t in &e.s.map.tiles {
        if t.owner == p && t.improvement == CITY {
            cities += 1;
            levels += e.improvement_rt(t.coordinates).map_or(0, |m| i32::from(m.level));
        }
        if e.is_explored(p, t.index as usize) {
            explored += 1;
        }
    }
    let mine = e.s.units.iter().filter(|u| u.owner == p);
    let (units, army_value) = mine.fold((0, 0), |(n, v), u| (n + 1, v + e.t.unit(u.type_idx).map_or(0, |i| i.data.cost)));
    let player = e.s.players.iter().find(|q| q.id == p);
    Snapshot {
        turn,
        stars: player.map_or(0, |q| q.currency),
        income: e.income(p),
        score: player.map_or(0, |q| i64::from(q.score)),
        parts: score_parts(e, p),
        cities,
        city_levels: levels,
        units,
        army_value,
        techs: e.techs(p).len() as i32,
        explored,
    }
}

fn city_count(e: &Engine, p: u8) -> usize {
    e.s.map.tiles.iter().filter(|t| t.owner == p && t.improvement == CITY).count()
}

impl GameStats {
    pub fn new(e: &Engine, seats: usize) -> Self {
        let mut s = GameStats { seats: vec![SeatStats::default(); seats + 1] };
        for t in &e.s.map.tiles {
            let c = usize::from(t.capital_of);
            if c > 0 && c <= seats {
                s.seats[c].capital_tile = Some(t.index as usize);
            }
        }
        s
    }

    /// At the start of `p`'s turn `turn`.
    pub fn turn_start(&mut self, e: &Engine, p: u8, turn: u32) {
        let Some(st) = self.seats.get_mut(usize::from(p)) else { return };
        if CHECKPOINTS.contains(&turn) && st.snapshots.last().is_none_or(|s| s.turn != turn) {
            st.snapshots.push(snapshot(e, p, turn));
        }
        let n = city_count(e, p);
        if n >= 2 && st.second_city_turn.is_none() {
            st.second_city_turn = Some(turn);
        }
        if n >= 3 && st.third_city_turn.is_none() {
            st.third_city_turn = Some(turn);
        }
        self.check_capitals(e, turn);
    }

    fn check_capitals(&mut self, e: &Engine, turn: u32) {
        for (p, st) in self.seats.iter_mut().enumerate().skip(1) {
            if let (Some(tile), None) = (st.capital_tile, st.capital_lost_turn) {
                if e.s.map.tiles.get(tile).is_some_and(|t| usize::from(t.owner) != p) {
                    st.capital_lost_turn = Some(turn);
                }
            }
        }
    }

    pub fn reward(&mut self, p: u8, reward: i32) {
        if let (Some(st), Ok(r)) = (self.seats.get_mut(usize::from(p)), usize::try_from(reward)) {
            if r < st.rewards.len() {
                st.rewards[r] += 1;
            }
        }
    }

    pub fn finish(&mut self, e: &Engine) {
        let turn = e.s.current_turn;
        self.check_capitals(e, turn);
        for (p, st) in self.seats.iter_mut().enumerate().skip(1) {
            let id = p as u8;
            if let Some(r) = e.player_runtime(id) {
                st.kills = r.kills;
                st.casualties = r.casualties;
            }
            st.final_score = e.s.players.iter().find(|q| q.id == id).map_or(0, |q| i64::from(q.score));
        }
    }

    pub fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for (p, st) in self.seats.iter().enumerate().skip(1) {
            let d = PyDict::new(py);
            let snaps = PyDict::new(py);
            for s in &st.snapshots {
                let x = PyDict::new(py);
                x.set_item("stars", s.stars)?;
                x.set_item("income", s.income)?;
                x.set_item("score", s.score)?;
                let parts = PyDict::new(py);
                for (name, v) in SCORE_PARTS.iter().zip(s.parts) {
                    parts.set_item(*name, v)?;
                }
                x.set_item("score_parts", parts)?;
                x.set_item("cities", s.cities)?;
                x.set_item("city_levels", s.city_levels)?;
                x.set_item("units", s.units)?;
                x.set_item("army_value", s.army_value)?;
                x.set_item("techs", s.techs)?;
                x.set_item("explored", s.explored)?;
                snaps.set_item(s.turn, x)?;
            }
            d.set_item("turns", snaps)?;
            d.set_item("second_city_turn", st.second_city_turn)?;
            d.set_item("third_city_turn", st.third_city_turn)?;
            d.set_item("capital_lost_turn", st.capital_lost_turn)?;
            let rewards = PyDict::new(py);
            for (r, &n) in st.rewards.iter().enumerate() {
                if n > 0 {
                    rewards.set_item(r, n)?;
                }
            }
            d.set_item("rewards", rewards)?;
            d.set_item("kills", st.kills)?;
            d.set_item("casualties", st.casualties)?;
            d.set_item("final_score", st.final_score)?;
            out.set_item(p, d)?;
        }
        Ok(out)
    }
}

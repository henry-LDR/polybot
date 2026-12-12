//! Step 1 of docs/mechanics_and_ideas.md: extra inputs (what a human player also knows or can work out) and labels
//! (hidden truths the guessing outputs learn from).
//!
//! Inputs, for the player to move:
//! - globals: the map type; the mover's score at the start of each of its last `HISTORY` turns; the opponent's score
//!   at those times, -1 where the mover had not met it yet (items 1 and 6); and the part of the opponent's score the
//!   mover cannot explain from what it sees (its seen units, territory, cities and buildings), 0 before they met
//!   (item 2);
//! - tile planes, from the map generator's rules (polytopia-sim src/map) applied to what the mover has explored
//!   (item 7): a village is possible here (not on the edge, no city, village or ruin seen within 2 tiles); the enemy
//!   capital is possible here (see `capital_possible`); and how many seen resources within 2 tiles have no city seen
//!   within 2 tiles of them (resources only appear within 2 tiles of a village or city, so one must be hidden near).
//!
//! Step 2 (items 17, 18, 21, 22 and 23) adds, after those:
//! - globals: next turn's income, stars after it, cities, units, free unit slots in all cities;
//! - tile planes: population a seen city still needs to level up; free unit slots of my cities; a seen city with
//!   another player's unit on it (siege); the defence bonus my unit would get on each explored tile (10, 15 with the
//!   terrain's defence tech, 15 in my city, 40 behind its wall); the defence bonus of each visible enemy unit; attack,
//!   defence, movement, range and maximum health of each visible unit; where enemy units stood at the start of my
//!   previous two turns; and the travel cost from my nearest unit to each tile (see `travel_cost`).
//!
//! Step 3 adds the threat planes of `effects::threat` (item 27).
//!
//! Networks trained on step 1 read only the first `STEP1_GLOBALS` globals and `STEP1_PLANES` planes.
//!
//! Labels (training only): the opponent's hidden numbers (item 3); what is under the fog (item 8); and, once the game
//! is over, the mover's score gap, cities and income at the start of its turn `AHEAD` turns on (items 4 and 10).

use crate::view::{other_seat, CITY};
use polytopia_sim as engine;
use engine::rules::economy;
use engine::engine::tables::terrain;
use engine::{Engine, NATURE};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBool;

const RUIN: i32 = 2;
pub const HISTORY: usize = 5;
pub const AHEAD: u32 = 5;
pub const STEP1_GLOBALS: usize = 1 + 3 * HISTORY;
pub const STEP1_PLANES: usize = 3;
pub const STEP2_GLOBALS: usize = 5;
pub const STEP2_PLANES: usize = 13;
pub const STEP3_PLANES: usize = crate::effects::THREAT_PLANES;
pub const EXTRA_GLOBALS: usize = STEP1_GLOBALS + STEP2_GLOBALS;
pub const EXTRA_PLANES: usize = STEP1_PLANES + STEP2_PLANES + STEP3_PLANES;
/// Every step's inputs: what `extras=True` asks for.
pub const ALL_STEPS: u8 = 3;

/// The steps of extra inputs a Python `extras` argument asks for: `True` every step, `False` or `None` none, or a
/// number of steps (1 to 3). Steps not asked for stay 0, so the arrays keep their shapes (a network reads only its
/// own steps anyway), and fewer steps are faster: on Colab's 2 cores the stream made about a third fewer step-1
/// positions a second when it also computed steps 2 and 3, whose threat maps cost the most.
pub fn steps_of(obj: Option<&Bound<'_, PyAny>>) -> PyResult<u8> {
    let Some(o) = obj.filter(|o| !o.is_none()) else { return Ok(0) };
    if let Ok(b) = o.downcast::<PyBool>() {
        return Ok(if b.is_true() { ALL_STEPS } else { 0 });
    }
    let bad = || PyValueError::new_err("extras must be True, False or a number of steps (1 to 3)");
    let n: u8 = o.extract().map_err(|_| bad())?;
    if n > ALL_STEPS {
        return Err(bad());
    }
    Ok(n)
}
/// The opponent's techs, cities, city levels, units, army value (unit costs), stars and score.
pub const LABEL_GLOBALS: usize = 7;
/// Under the fog (-1 on explored tiles): city kind (0 none, 1 village, 2 enemy city, 3 enemy capital, 4 other),
/// terrain, resource.
pub const LABEL_PLANES: usize = 3;
/// Score gap, cities and income at the start of the mover's turn `AHEAD` turns on (the last one recorded if the game
/// ends sooner).
pub const FUTURE: usize = 3;

/// What has to be remembered across a game: the scores at the start of each turn and the marks the futures are read
/// from.
#[derive(Default, Clone)]
pub struct History {
    /// Per player id: (turn, own score, opponent's score or -1, unexplained part of it) at the start of each turn.
    seen: Vec<Vec<(u32, i32, i32, i32)>>,
    /// Per player id: (turn, [score gap, cities, income]) at the start of each of its turns.
    marks: Vec<Vec<(u32, [i32; FUTURE])>>,
    /// Per player id: the tiles of the enemy units it could see at the start of each of its turns.
    enemies: Vec<Vec<Vec<u16>>>,
    last: Option<(u32, u8)>,
}

fn cities_of(e: &Engine, p: u8) -> i32 {
    e.s.map.tiles.iter().filter(|t| t.owner == p && t.improvement == CITY).count() as i32
}

fn score_of(e: &Engine, p: u8) -> i32 {
    e.s.players.iter().find(|q| q.id == p).map_or(0, |q| q.score as i32)
}

/// The points of `opp`'s score that `me` can account for from what it sees: `opp`'s units it can see, and `opp`'s
/// territory, cities and buildings on tiles it has explored (the rules of `stats::score_parts`). Techs and
/// exploration stay hidden.
pub fn explained_score(e: &Engine, me: u8, opp: u8) -> i32 {
    let mut pts = 0;
    for t in &e.s.map.tiles {
        if t.owner == opp && e.is_explored(me, t.index as usize) {
            pts += economy::TILE_VALUE + e.improvement_score(t.coordinates);
        }
    }
    for u in e.s.units.iter().filter(|u| u.owner == opp) {
        if e.visible_unit_for(u.coordinates, me).is_some_and(|v| v.id == u.id) {
            pts += e.unit_score(u);
        }
    }
    pts
}

fn knows(e: &Engine, viewer: u8, other: u8) -> bool {
    e.player_runtime(viewer).is_some_and(|r| r.known_players.contains(&other))
}

impl History {
    /// Call before every decision: records the scores when a new (turn, mover) starts, and says whether one did.
    pub fn update(&mut self, e: &Engine) -> bool {
        let key = (e.s.current_turn, e.current_player());
        if self.last == Some(key) {
            return false;
        }
        self.last = Some(key);
        let (turn, me) = key;
        let i = usize::from(me);
        if self.seen.len() <= i {
            self.seen.resize(i + 1, Vec::new());
            self.marks.resize(i + 1, Vec::new());
            self.enemies.resize(i + 1, Vec::new());
        }
        let seen_enemies = e
            .s
            .units
            .iter()
            .filter(|u| u.owner != me && e.visible_unit_for(u.coordinates, me).is_some_and(|v| v.id == u.id))
            .filter_map(|u| e.tile_index(u.coordinates).map(|t| t as u16))
            .collect();
        self.enemies[i].push(seen_enemies);
        let opp = other_seat(e, me);
        let mine = score_of(e, me);
        let theirs = score_of(e, opp);
        let met = knows(e, me, opp);
        let hidden = if met { theirs - explained_score(e, me, opp) } else { 0 };
        self.seen[i].push((turn, mine, if met { theirs } else { -1 }, hidden));
        self.marks[i].push((turn, [mine - theirs, cities_of(e, me), e.income(me)]));
        true
    }

    /// The futures for a decision of `p` at `turn`: the mark `AHEAD` turns on, or the last one.
    pub fn future(&self, p: u8, turn: u32) -> [i32; FUTURE] {
        let Some(m) = self.marks.get(usize::from(p)) else { return [-1; FUTURE] };
        m.iter().find(|(t, _)| *t >= turn + AHEAD).or(m.last()).map_or([-1; FUTURE], |(_, v)| *v)
    }

    /// The extra globals of the player to move (`EXTRA_GLOBALS` values), for `steps` steps (see `steps_of`).
    pub fn globals(&self, e: &Engine, steps: u8, out: &mut [i32]) {
        out.fill(-1);
        out[1 + 2 * HISTORY..STEP1_GLOBALS].fill(0);
        if steps >= 2 {
            step2_globals(e, &mut out[STEP1_GLOBALS..]);
        } else {
            out[STEP1_GLOBALS..].fill(0);
        }
        out[0] = e.s.settings.map_preset;
        let me = usize::from(e.current_player());
        if let Some(s) = self.seen.get(me) {
            for (k, (_, mine, theirs, hidden)) in s.iter().rev().take(HISTORY).enumerate() {
                out[1 + k] = *mine;
                out[1 + HISTORY + k] = *theirs;
                out[1 + 2 * HISTORY + k] = *hidden;
            }
        }
    }
}

fn city_level(e: &Engine, t: &engine::Tile) -> i32 {
    e.improvement_rt(t.coordinates).map_or(0, |m| i32::from(m.level))
}

fn step2_globals(e: &Engine, out: &mut [i32]) {
    let me = e.current_player();
    let income = e.income(me);
    let stars = e.s.players.iter().find(|p| p.id == me).map_or(0, |p| p.currency);
    let (mut cities, mut free) = (0, 0);
    for t in e.s.map.tiles.iter().filter(|t| t.owner == me && t.improvement == CITY) {
        cities += 1;
        free += (city_level(e, t) + 1 - e.city_unit_count(t.coordinates)).max(0);
    }
    let units = e.s.units.iter().filter(|u| u.owner == me).count() as i32;
    out.copy_from_slice(&[income, stars + income, cities, units, free]);
}

/// Step-2 tile planes of the player to move (`STEP2_PLANES` x cells).
fn step2_planes(e: &Engine, hist: &History, out: &mut [i16]) {
    let me = e.current_player();
    let cells = e.s.map.tiles.len();
    let my_techs = e.techs(me);
    for (i, t) in e.s.map.tiles.iter().enumerate() {
        if !e.is_explored(me, i) {
            continue;
        }
        let mut set = |k: usize, v: i32| out[k * cells + i] = v.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
        let unit = e.visible_unit_for(t.coordinates, me);
        if t.improvement == CITY {
            let rt = e.improvement_rt(t.coordinates);
            let level = rt.map_or(0, |m| i32::from(m.level));
            set(0, (level + 1 - rt.map_or(0, |m| i32::from(m.population))).max(0));
            if t.owner == me {
                set(1, (level + 1 - e.city_unit_count(t.coordinates)).max(0));
            }
            set(2, i32::from(unit.is_some_and(|u| u.owner != t.owner && t.owner != 0)));
        }
        let wall = t.improvement == CITY
            && t.owner == me
            && e.improvement_rt(t.coordinates).is_some_and(|r| r.rewards.contains(&engine::CityReward::CityWall));
        let mine = if wall {
            40
        } else if (t.improvement == CITY && t.owner == me) || e.t.unlocked_defence_bonus(my_techs, t.terrain) >= 2 {
            15
        } else {
            10
        };
        set(3, mine);
        if let Some(u) = unit {
            if u.owner != me {
                set(4, e.defence_bonus(u));
            }
            if let Some(info) = e.t.unit(u.type_idx) {
                set(5, info.data.attack);
                set(6, info.data.defence);
                set(7, info.data.movement);
                set(8, info.data.range);
            }
            set(9, e.max_health(u));
        }
    }
    travel_cost(e, &mut out[12 * cells..13 * cells]);
    if let Some(past) = hist.enemies.get(usize::from(me)) {
        // the newest record is this turn's start (what the view already shows); memory is the two before it
        for (k, rec) in past.iter().rev().skip(1).take(2).enumerate() {
            for &t in rec {
                out[(10 + k) * cells + usize::from(t)] = 1;
            }
        }
    }
}

/// Item 19: 1 + the cheapest travel cost from any of my units to each tile (0: none can get there), at most 30. A
/// step to one of the 8 neighbours costs 1, or 2 onto a forest or mountain without a road (they end the move); each
/// unit enters only terrain it may. Unexplored tiles count as passable at cost 1, since the mover cannot know better.
fn travel_cost(e: &Engine, out: &mut [i16]) {
    let me = e.current_player();
    travel_cost_from(e, e.s.units.iter().filter(|u| u.owner == me), out);
}

/// `travel_cost` from the given units, over what the player to move has explored.
///
/// The cheapest cost over all units equals, per group of units that may enter the same terrain, one search from all of
/// the group's tiles at once (they share the step costs), so there is one search per group rather than per unit. Each
/// search is Dijkstra with a bucket per cost (steps cost 1 or 2), and as before it never extends a path from a tile
/// that costs 29 or more to reach.
pub(crate) fn travel_cost_from<'a>(e: &'a Engine, units: impl Iterator<Item = &'a engine::UnitState>, out: &mut [i16]) {
    const LIMIT: u8 = 29;
    const NO: u8 = u8::MAX;
    let me = e.current_player();
    let tiles = &e.s.map.tiles;
    let cells = tiles.len();
    let side = (cells as f64).sqrt().round() as i32;
    let mut groups: Vec<(Vec<i32>, Vec<usize>)> = Vec::new();
    for u in units {
        let Some(start) = e.tile_index(u.coordinates) else { continue };
        let allowed = e.allowed_terrain(u);
        match groups.iter_mut().find(|(a, _)| *a == allowed) {
            Some((_, starts)) => starts.push(start),
            None => groups.push((allowed, vec![start])),
        }
    }
    let mut best = vec![NO; cells];
    if !groups.is_empty() {
        let explored: Vec<bool> = (0..cells).map(|i| e.is_explored(me, i)).collect();
        let mut step = vec![NO; cells];
        let mut dist = vec![NO; cells];
        let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); usize::from(LIMIT) + 2];
        for (allowed, starts) in &groups {
            for (j, (s, t)) in step.iter_mut().zip(tiles).enumerate() {
                *s = if !explored[j] {
                    1
                } else if !allowed.contains(&t.terrain) {
                    NO
                } else if !t.has_road && matches!(t.terrain, terrain::FOREST | terrain::MOUNTAIN) {
                    2
                } else {
                    1
                };
            }
            dist.fill(NO);
            for &s in starts {
                dist[s] = 0;
            }
            buckets[0].extend(starts.iter().copied());
            for d in 0..LIMIT {
                let now = std::mem::take(&mut buckets[usize::from(d)]);
                for &i in &now {
                    if dist[i] != d {
                        continue;  // reached more cheaply since it was queued
                    }
                    let (x, y) = ((i as i32) % side, (i as i32) / side);
                    for ny in (y - 1).max(0)..=(y + 1).min(side - 1) {
                        for nx in (x - 1).max(0)..=(x + 1).min(side - 1) {
                            let j = (ny * side + nx) as usize;
                            let s = step[j];
                            if s != NO && d + s < dist[j] {
                                dist[j] = d + s;
                                buckets[usize::from(d + s)].push(j);
                            }
                        }
                    }
                }
                let mut now = now;
                now.clear();
                buckets[usize::from(d)] = now;
            }
            for b in buckets.iter_mut() {
                b.clear();
            }
            for (b, d) in best.iter_mut().zip(&dist) {
                *b = (*b).min(*d);
            }
        }
    }
    for (o, b) in out.iter_mut().zip(best) {
        *o = if b == NO { 0 } else { i16::from(b.min(LIMIT)) + 1 };
    }
}

/// `ceil(sqrt(players))`: the capital grid's side (polytopia-sim map/shape.rs).
fn grid_side(players: i32) -> i32 {
    (f64::from(players.max(1))).sqrt().ceil() as i32
}

fn cell_adjust(remainder: i32, index: i32) -> i32 {
    remainder.min(1.max(remainder.min(index) - 1))
}

/// Where the map generator can put a capital, per grid cell: `(cell origin x, cell origin y, x range, y range)`
/// (ranges end-exclusive), as `generate_player_capital_positions` (the noise generator) draws them.
fn noise_cells(width: i32, players: i32) -> Vec<(i32, i32, (i32, i32), (i32, i32))> {
    let side = grid_side(players);
    let cell = width / side;
    let rem = width % side;
    let inset = if cell < 5 { 1 } else { 2 };
    let mut out = Vec::new();
    for row in 0..side {
        for col in 0..side {
            let ox = cell * col + cell_adjust(rem, col);
            let oy = cell * row + cell_adjust(rem, row);
            let xr = (2.max(ox + inset), (width - 2).min(ox + cell - inset));
            let yr = (2.max(oy + inset), (width - 2).min(oy + cell - inset));
            out.push((ox, oy, xr, yr));
        }
    }
    out
}

/// Whether the enemy capital could be on tile (x, y) of a `width`-wide map, given the mover's capital `mine`.
/// - Dryland, lakes, archipelago and water world use the noise generator: the map is cut into a grid of
///   `ceil(sqrt(players))` squared cells, each capital takes its own cell and sits in that cell's inner range.
/// - Continents and pangea use the island generator (`is_valid_capital_location`): 2+ tiles from every edge, not
///   exactly 3 from an edge on either axis, and more than 3 tiles (2 on small maps) from another capital. When it
///   fails, the game falls back to the noise generator, so the noise rule is allowed too.
#[cfg(test)]
fn capital_possible(map: i32, width: i32, players: i32, x: i32, y: i32, mine: Option<(i32, i32)>) -> bool {
    capital_guess(map, width, players, mine)(x, y)
}

/// `capital_possible` for every tile of one map: the grid cells worked out once, then a test per tile.
fn capital_guess(map: i32, width: i32, players: i32, mine: Option<(i32, i32)>) -> impl Fn(i32, i32) -> bool {
    let cells = noise_cells(width, players);
    let side = grid_side(players);
    let cell = width / side;
    let my_cell = mine.map(|(mx, my)| {
        cells.iter().position(|&(ox, oy, _, _)| mx >= ox && mx < ox + cell && my >= oy && my < oy + cell)
    });
    let domain = (width - 1) / side;
    let radius = if domain >= 5 { 3 } else { 2 };
    move |x: i32, y: i32| {
        let in_range = |r: (i32, i32), v: i32| v >= r.0 && v < r.1;
        let noise = cells.iter().enumerate().any(|(k, &(_, _, xr, yr))| {
            in_range(xr, x) && in_range(yr, y) && my_cell.flatten() != Some(k)
        });
        if !matches!(map, 3 | 6) {
            return noise;
        }
        let (ex, ey) = (x.min(width - 1 - x), y.min(width - 1 - y));
        let far = mine.is_none_or(|(mx, my)| (mx - x).abs().max((my - y).abs()) > radius);
        noise || (ex.min(ey) >= 2 && ex != 3 && ey != 3 && far)
    }
}

/// How many of `flags` are set within Chebyshev distance `r` of each tile of a `side` x `side` map (the tile itself
/// included), from a summed-area table.
fn near_counts(flags: &[bool], side: i32, r: i32) -> Vec<u16> {
    let s = side as usize;
    let mut sat = vec![0u16; (s + 1) * (s + 1)];
    for y in 0..s {
        let mut row = 0u16;
        for x in 0..s {
            row += u16::from(flags[y * s + x]);
            sat[(y + 1) * (s + 1) + x + 1] = sat[y * (s + 1) + x + 1] + row;
        }
    }
    (0..s * s)
        .map(|i| {
            let (x, y) = ((i % s) as i32, (i / s) as i32);
            let (x0, x1) = ((x - r).max(0) as usize, ((x + r).min(side - 1) + 1) as usize);
            let (y0, y1) = ((y - r).max(0) as usize, ((y + r).min(side - 1) + 1) as usize);
            sat[y1 * (s + 1) + x1] + sat[y0 * (s + 1) + x0] - sat[y0 * (s + 1) + x1] - sat[y1 * (s + 1) + x0]
        })
        .collect()
}

pub(crate) fn chebyshev_near(side: i32, i: usize, r: i32) -> impl Iterator<Item = usize> {
    let (x, y) = ((i as i32) % side, (i as i32) / side);
    (-r..=r).flat_map(move |dy| (-r..=r).map(move |dx| (x + dx, y + dy))).filter_map(move |(xx, yy)| {
        (xx >= 0 && yy >= 0 && xx < side && yy < side).then_some((yy * side + xx) as usize)
    })
}

/// The extra tile planes of the player to move (`EXTRA_PLANES` x cells, row-major by plane), for `steps` steps (see
/// `steps_of`; the rest stay 0).
pub fn planes(e: &Engine, hist: &History, steps: u8, out: &mut [i16]) {
    let me = e.current_player();
    let tiles = &e.s.map.tiles;
    let cells = tiles.len();
    let side = (cells as f64).sqrt().round() as i32;
    let explored: Vec<bool> = (0..cells).map(|i| e.is_explored(me, i)).collect();
    let city_seen: Vec<bool> = (0..cells).map(|i| explored[i] && tiles[i].improvement == CITY).collect();
    let object_seen: Vec<bool> =
        (0..cells).map(|i| explored[i] && (tiles[i].improvement == CITY || tiles[i].improvement == RUIN || tiles[i].has_ruin)).collect();
    let my_capital = tiles.iter().position(|t| t.capital_of == me).map(|c| ((c as i32) % side, (c as i32) / side));
    let players = e.s.players.iter().filter(|p| p.id != NATURE && p.id != 0).count() as i32;
    let map = e.s.settings.map_preset;
    out.fill(0);
    let edge = |i: usize| {
        let (x, y) = ((i as i32) % side, (i as i32) / side);
        (x.min(side - 1 - x), y.min(side - 1 - y))
    };
    let near_city = near_counts(&city_seen, side, 2);
    let near_object = near_counts(&object_seen, side, 2);
    // seen resources with no city seen within 2 tiles: one is hidden near
    let mut orphan = vec![false; cells];
    for i in 0..cells {
        if explored[i] && e.get_resource(tiles[i].coordinates, me).is_some_and(|r| r != 0) {
            orphan[i] = near_city[i] == 0;
        }
    }
    let near_orphans = near_counts(&orphan, side, 2);
    let capital = capital_guess(map, side, players, my_capital);
    for i in 0..cells {
        let (ex, ey) = edge(i);
        if !explored[i] {
            out[i] = i16::from(ex.min(ey) >= 1 && near_object[i] == 0);
            let (x, y) = ((i as i32) % side, (i as i32) / side);
            out[cells + i] = i16::from(near_city[i] == 0 && capital(x, y));
        }
        out[2 * cells + i] = near_orphans[i] as i16;
    }
    if steps >= 2 {
        step2_planes(e, hist, &mut out[STEP1_PLANES * cells..(STEP1_PLANES + STEP2_PLANES) * cells]);
    }
    if steps >= 3 {
        crate::effects::threat(e, &mut out[(STEP1_PLANES + STEP2_PLANES) * cells..]);
    }
}

/// The labels of the player to move: the opponent's hidden numbers (`LABEL_GLOBALS`) and what is under the fog
/// (`LABEL_PLANES` x cells).
pub fn labels(e: &Engine, globals: &mut [i32], planes: &mut [i16]) {
    let me = e.current_player();
    let opp = other_seat(e, me);
    let (mut cities, mut levels) = (0, 0);
    for t in &e.s.map.tiles {
        if t.owner == opp && t.improvement == CITY {
            cities += 1;
            levels += e.improvement_rt(t.coordinates).map_or(0, |m| i32::from(m.level));
        }
    }
    let theirs = e.s.units.iter().filter(|u| u.owner == opp);
    let (units, army) = theirs.fold((0, 0), |(n, v), u| (n + 1, v + e.t.unit(u.type_idx).map_or(0, |i| i.data.cost)));
    let player = e.s.players.iter().find(|p| p.id == opp);
    globals.copy_from_slice(&[
        e.techs(opp).len() as i32,
        cities,
        levels,
        units,
        army,
        player.map_or(0, |p| p.currency),
        player.map_or(0, |p| p.score as i32),
    ]);
    let cells = e.s.map.tiles.len();
    planes.fill(-1);
    for (i, t) in e.s.map.tiles.iter().enumerate() {
        if e.is_explored(me, i) {
            continue;
        }
        planes[i] = if t.improvement != CITY {
            0
        } else if t.owner == 0 || t.owner == NATURE {
            1
        } else if t.owner == opp && t.capital_of == opp {
            3
        } else if t.owner == opp {
            2
        } else {
            4
        };
        planes[cells + i] = t.terrain as i16;
        planes[2 * cells + i] = if t.improvement == 0 { t.resource as i16 } else { 0 };
    }
}

#[cfg(test)]
mod timing {
    //! `cargo test --release --lib extras::timing -- --ignored --nocapture`: where the time of the extra inputs goes,
    //! over positions from random games, and a hash of every output (unchanged by any speed-up).
    use super::*;
    use crate::view;
    use std::time::{Duration, Instant};

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    fn positions() -> Vec<(Engine, History)> {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let mut out = Vec::new();
        for g in 0..60 {
            let tribes = [2 + (g % 16) as i32, 2 + ((g * 7 + 3) % 16) as i32];
            let tribes = if tribes[0] == tribes[1] { [tribes[0], 2 + (tribes[0] - 1) % 16] } else { tribes };
            let Ok(mut e) = view::new_game(77_000_000 + g, 14, &tribes, 1 + (g % 6) as i32, 4) else { continue };
            let mut hist = History::default();
            let mut k = 0u32;
            while !e.is_over() && e.s.current_turn < 40 && k < 4000 {
                hist.update(&e);
                let offer = view::offered(&e);
                let moves: Vec<_> = offer.iter().filter_map(|(_, c)| *c).collect();
                if moves.is_empty() {
                    break;
                }
                if k % 5 == 0 {
                    out.push((e.clone(), hist.clone()));
                }
                let c = moves[(rng.next() % moves.len() as u64) as usize];
                e.apply_unchecked(c);
                k += 1;
            }
        }
        out
    }

    fn fnv(h: &mut u64, v: i64) {
        *h = (*h ^ (v as u64)).wrapping_mul(0x100_0000_01b3);
    }

    #[test]
    #[ignore]
    fn time_extras() {
        let pos = positions();
        let cells = 14 * 14;
        let n = pos.len() as u32;
        let mut p = vec![0i16; EXTRA_PLANES * cells];
        let mut g = vec![0i32; EXTRA_GLOBALS];
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        let t = Instant::now();
        for (e, h) in &pos {
            h.globals(e, 2, &mut g);
            planes(e, h, 2, &mut p);
            for &v in &g {
                fnv(&mut hash, i64::from(v));
            }
            for &v in &p {
                fnv(&mut hash, i64::from(v));
            }
        }
        let all = t.elapsed() / n;
        let time = |f: &dyn Fn(&Engine, &History, &mut [i16]) | -> Duration {
            let mut p = vec![0i16; EXTRA_PLANES * cells];
            let t = Instant::now();
            for (e, h) in &pos {
                f(e, h, &mut p);
            }
            t.elapsed() / n
        };
        let globals2 = time(&|e, h, _| {
            let mut g = vec![0i32; EXTRA_GLOBALS];
            h.globals(e, 2, &mut g);
        });
        let step1 = time(&|e, h, p| planes(e, h, 1, p));
        let step2 = time(&|e, h, p| step2_planes(e, h, &mut p[STEP1_PLANES * cells..(STEP1_PLANES + STEP2_PLANES) * cells]));
        let travel = time(&|e, _, p| travel_cost(e, &mut p[..cells]));
        let resources = time(&|e, _, p| {
            let me = e.current_player();
            for (i, t) in e.s.map.tiles.iter().enumerate() {
                p[i] = i16::from(e.is_explored(me, i) && e.get_resource(t.coordinates, me).is_some_and(|r| r != 0));
            }
        });
        let capital = time(&|e, _, p| {
            let me = e.current_player();
            let side = 14;
            let tiles = &e.s.map.tiles;
            let my_capital = tiles.iter().position(|t| t.capital_of == me).map(|c| ((c as i32) % side, (c as i32) / side));
            let players = e.s.players.iter().filter(|p| p.id != NATURE && p.id != 0).count() as i32;
            for i in 0..cells {
                if !e.is_explored(me, i) {
                    p[i] = i16::from(capital_possible(e.s.settings.map_preset, side, players, (i as i32) % side, (i as i32) / side, my_capital));
                }
            }
        });
        let units = time(&|e, _, p| {
            let me = e.current_player();
            for (i, t) in e.s.map.tiles.iter().enumerate() {
                p[i] = i16::from(e.visible_unit_for(t.coordinates, me).is_some());
            }
        });
        let tw = view::tech_width();
        let mut tiles = vec![0i16; crate::view::TILE_PLANES * cells];
        let (mut sc, mut pl, mut te) = (vec![0i32; crate::view::SCALAR_FIELDS], vec![0i64; crate::view::MAX_SEATS * crate::view::PLAYER_FIELDS], vec![0i16; tw.max(1)]);
        let t = Instant::now();
        for (e, _) in &pos {
            view::write_view(e, &mut tiles, &mut sc, &mut pl, &mut te[..tw]);
        }
        let write_view = t.elapsed() / n;
        let t = Instant::now();
        let mut rows = 0usize;
        for (e, _) in &pos {
            rows += view::offered(e).len();
        }
        let offered = t.elapsed() / n;
        let t = Instant::now();
        for (e, _) in &pos {
            rows += e.legal_commands().len();
        }
        let legal = t.elapsed() / n;
        let t = Instant::now();
        for (e, _) in &pos {
            let _ = e.clone();
        }
        let clone = t.elapsed() / n;
        // applying one move (with the legal moves it was picked from), a new game, and the history update
        let mut rng = Rng(12345);
        let t = Instant::now();
        let mut applied = 0u32;
        for (e, _) in &pos {
            let moves = e.legal_commands();
            if moves.is_empty() {
                continue;
            }
            let mut e2 = e.clone();
            e2.apply_unchecked(moves[(rng.next() % moves.len() as u64) as usize]);
            applied += 1;
        }
        let apply = t.elapsed() / applied.max(1);
        let t = Instant::now();
        for g in 0..50 {
            let _ = view::new_game(88_000_000 + g, 14, &[2 + (g % 16), 2 + ((g + 5) % 16)], 1 + (g % 6), 4);
        }
        let new_game = t.elapsed() / 50;
        let t = Instant::now();
        let mut hist = History::default();
        for (e, _) in &pos {
            hist.update(e);
        }
        let hist_update = t.elapsed() / n;
        println!("clone + legal moves + apply one {apply:?} | new game {new_game:?} | history update {hist_update:?}");
        println!("board view {write_view:?} | offered moves {offered:?} (engine's legal_commands {legal:?}) | engine clone {clone:?} | {rows} rows");
        println!("{n} positions; per position: all {all:?} | globals {globals2:?} | step-1 planes {step1:?} | step-2 planes {step2:?} \
                  (travel cost {travel:?}) | resource checks {resources:?} | capital guesses {capital:?} | unit lookups {units:?}");
        println!("output hash {hash:016x}");
    }
}

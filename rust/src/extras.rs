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
//! Labels (training only): the opponent's hidden numbers (item 3); what is under the fog (item 8); and, once the game
//! is over, the mover's score gap, cities and income at the start of its turn `AHEAD` turns on (items 4 and 10).

use crate::view::{other_seat, CITY};
use polytopia_sim as engine;
use engine::rules::economy;
use engine::{Engine, NATURE};

const RUIN: i32 = 2;
pub const HISTORY: usize = 5;
pub const AHEAD: u32 = 5;
pub const EXTRA_GLOBALS: usize = 1 + 3 * HISTORY;
pub const EXTRA_PLANES: usize = 3;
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
        }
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

    /// The extra globals of the player to move (`EXTRA_GLOBALS` values).
    pub fn globals(&self, e: &Engine, out: &mut [i32]) {
        out.fill(-1);
        out[1 + 2 * HISTORY..].fill(0);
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
fn capital_possible(map: i32, width: i32, players: i32, x: i32, y: i32, mine: Option<(i32, i32)>) -> bool {
    let cells = noise_cells(width, players);
    let in_range = |r: (i32, i32), v: i32| v >= r.0 && v < r.1;
    let side = grid_side(players);
    let cell = width / side;
    let my_cell = mine.map(|(mx, my)| {
        cells.iter().position(|&(ox, oy, _, _)| mx >= ox && mx < ox + cell && my >= oy && my < oy + cell)
    });
    let noise = cells.iter().enumerate().any(|(k, &(_, _, xr, yr))| {
        in_range(xr, x) && in_range(yr, y) && my_cell.flatten() != Some(k)
    });
    if !matches!(map, 3 | 6) {
        return noise;
    }
    let (ex, ey) = (x.min(width - 1 - x), y.min(width - 1 - y));
    let domain = (width - 1) / side;
    let radius = if domain >= 5 { 3 } else { 2 };
    let far = mine.is_none_or(|(mx, my)| (mx - x).abs().max((my - y).abs()) > radius);
    noise || (ex.min(ey) >= 2 && ex != 3 && ey != 3 && far)
}

fn chebyshev_near(side: i32, i: usize, r: i32) -> impl Iterator<Item = usize> {
    let (x, y) = ((i as i32) % side, (i as i32) / side);
    (-r..=r).flat_map(move |dy| (-r..=r).map(move |dx| (x + dx, y + dy))).filter_map(move |(xx, yy)| {
        (xx >= 0 && yy >= 0 && xx < side && yy < side).then_some((yy * side + xx) as usize)
    })
}

/// The extra tile planes of the player to move (`EXTRA_PLANES` x cells, row-major by plane).
pub fn planes(e: &Engine, out: &mut [i16]) {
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
    // seen resources with no city seen within 2 tiles: one is hidden near
    let mut orphan = vec![false; cells];
    for i in 0..cells {
        if explored[i] && e.get_resource(tiles[i].coordinates, me).is_some_and(|r| r != 0) {
            orphan[i] = !chebyshev_near(side, i, 2).any(|j| city_seen[j]);
        }
    }
    for i in 0..cells {
        let (ex, ey) = edge(i);
        if !explored[i] {
            let near_object = chebyshev_near(side, i, 2).any(|j| object_seen[j]);
            out[i] = i16::from(ex.min(ey) >= 1 && !near_object);
            let near_city = chebyshev_near(side, i, 2).any(|j| city_seen[j]);
            let (x, y) = ((i as i32) % side, (i as i32) / side);
            out[cells + i] = i16::from(!near_city && capital_possible(map, side, players, x, y, my_capital));
        }
        out[2 * cells + i] = chebyshev_near(side, i, 2).filter(|&j| orphan[j]).count() as i16;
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

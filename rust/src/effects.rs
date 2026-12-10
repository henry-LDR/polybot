//! Step 3 of docs/mechanics_and_ideas.md: what each legal move does (item 26), and threat and reach maps (item 27).
//!
//! Move effects: every offered move is applied to a copy of the game and compared with the game before it, from the
//! mover's side. Combat and everything else in the rules is deterministic except examining ruins, whose reward is
//! drawn at random, so ruins (and ending the turn, and resigning) get no preview. The preview only counts what the
//! mover will see anyway once the move is made: units it can see, its own numbers, and the scores. A move that meets
//! a new tribe pays a star bonus, which would give away that the tribe is just past the fog, so a move that meets
//! one shows no change in stars.
//!
//! Road builds make the engine recompute every route (about 40 microseconds each, and there are dozens of road moves
//! in a position), so a road with no road, route, city or port next to it shows only its price. Such a road can still
//! change routes in rare cases (when the routes were out of date before the move), which the bot could not foresee
//! anyway. In all, the previews cost about 2 ms per position.
//!
//! Threat maps (tile planes, for the player to move), from the units it can see:
//! - how many enemy units could attack each tile next turn (moving first), and the largest attack among them;
//! - how many of my units could attack each tile this turn, moving first if they still can;
//! - enemy zone of control (tiles next to an enemy unit, where my units must stop);
//! - the tiles enemy units can see;
//! - 1 + the travel cost from the nearest enemy unit (0: none can get there), as `extras::travel_cost`.

use crate::extras::{chebyshev_near, travel_cost_from};
use crate::view::{Row, CITY};
use polytopia_sim as engine;
use engine::engine::tables::improvement;
use engine::{Command, Engine, UnitState, NATURE};
use std::panic::{catch_unwind, AssertUnwindSafe};

pub const THREAT_PLANES: usize = 6;
/// Change in: stars; next turn's income; my score; the opponent's score; enemy units (killed or converted); my
/// units; damage dealt (health taken from enemy units I can see, kills included); damage taken; tiles I have
/// explored; my cities; my cities' population; my cities' levels. Last: how many enemy units could attack the moved
/// unit's tile next turn (from the threat map before the move).
pub const EFFECTS: usize = 13;

const BUILD: i32 = 1;
const EXAMINE_RUINS: i32 = 14;
const MOVE: i32 = 6;
const TRAIN: i32 = 5;

fn side_of(e: &Engine) -> i32 {
    (e.s.map.tiles.len() as f64).sqrt().round() as i32
}

fn sees(e: &Engine, me: u8, u: &UnitState) -> bool {
    e.visible_unit_for(u.coordinates, me).is_some_and(|v| v.id == u.id)
}

fn is_enemy(me: u8, u: &UnitState) -> bool {
    u.owner != me && u.owner != 0 && u.owner != NATURE
}

/// The tiles `u` could attack after moving (ignoring whether it has moved or attacked already).
fn attack_tiles(e: &Engine, u: &UnitState, side: i32, hit: &mut [bool]) {
    hit.fill(false);
    let range = e.unit_range(u).max(1);
    let mut from: Vec<usize> = e.movement_options_ignoring_state(u).into_iter().filter_map(|c| e.tile_index(c)).collect();
    from.extend(e.tile_index(u.coordinates));
    for i in from {
        for j in chebyshev_near(side, i, range) {
            hit[j] = true;
        }
    }
}

fn attack_of(e: &Engine, u: &UnitState) -> i32 {
    e.t.unit(u.type_idx).map_or(0, |i| i.data.attack)
}

/// The threat planes of the player to move (`THREAT_PLANES` x cells).
pub fn threat(e: &Engine, out: &mut [i16]) {
    let me = e.current_player();
    let cells = e.s.map.tiles.len();
    let side = side_of(e);
    out.fill(0);
    let mut hit = vec![false; cells];
    let enemies: Vec<&UnitState> = e.s.units.iter().filter(|u| is_enemy(me, u) && sees(e, me, u)).collect();
    for u in &enemies {
        let attack = attack_of(e, u);
        if attack > 0 {
            attack_tiles(e, u, side, &mut hit);
            for (i, _) in hit.iter().enumerate().filter(|(_, h)| **h) {
                out[i] += 1;
                out[cells + i] = out[cells + i].max(attack as i16);
            }
        }
        let Some(at) = e.tile_index(u.coordinates) else { continue };
        for j in chebyshev_near(side, at, 1).filter(|&j| j != at) {
            out[3 * cells + j] = 1;
        }
        for j in chebyshev_near(side, at, e.sight_range(u)) {
            out[4 * cells + j] = 1;
        }
    }
    for u in e.s.units.iter().filter(|u| u.owner == me && !u.attacked && attack_of(e, u) > 0) {
        if u.moved {
            hit.fill(false);
            if let Some(at) = e.tile_index(u.coordinates) {
                for j in chebyshev_near(side, at, e.unit_range(u).max(1)) {
                    hit[j] = true;
                }
            }
        } else {
            attack_tiles(e, u, side, &mut hit);
        }
        for (i, _) in hit.iter().enumerate().filter(|(_, h)| **h) {
            out[2 * cells + i] += 1;
        }
    }
    travel_cost_from(e, enemies.into_iter(), &mut out[5 * cells..6 * cells]);
}

/// The numbers a move's effects are measured with.
struct Summary {
    stars: i32,
    met: usize,
    income: i32,
    score: i32,
    opp_score: i32,
    /// (id, health) of my units, and of the enemy units I can see, sorted by id.
    mine: Vec<(u32, i32)>,
    theirs: Vec<(u32, i32)>,
    explored: i32,
    cities: i32,
    population: i32,
    levels: i32,
}

fn summary(e: &Engine, me: u8, opp: u8) -> Summary {
    let player = |p: u8| e.s.players.iter().find(|q| q.id == p);
    let mut mine: Vec<(u32, i32)> =
        e.s.units.iter().filter(|u| u.owner == me).map(|u| (u.id, i32::from(u.health))).collect();
    let mut theirs: Vec<(u32, i32)> = e
        .s
        .units
        .iter()
        .filter(|u| is_enemy(me, u) && sees(e, me, u))
        .map(|u| (u.id, i32::from(u.health)))
        .collect();
    mine.sort_unstable();
    theirs.sort_unstable();
    let (mut cities, mut population, mut levels) = (0, 0, 0);
    for t in e.s.map.tiles.iter().filter(|t| t.owner == me && t.improvement == CITY) {
        cities += 1;
        if let Some(rt) = e.improvement_rt(t.coordinates) {
            population += i32::from(rt.population);
            levels += i32::from(rt.level);
        }
    }
    Summary {
        stars: player(me).map_or(0, |p| p.currency),
        met: e.player_runtime(me).map_or(0, |r| r.known_players.len()),
        income: e.income(me),
        score: player(me).map_or(0, |p| p.score as i32),
        opp_score: player(opp).map_or(0, |p| p.score as i32),
        mine,
        theirs,
        explored: (0..e.s.map.tiles.len()).filter(|&i| e.is_explored(me, i)).count() as i32,
        cities,
        population,
        levels,
    }
}

/// Health lost by the units of `before` (kills count their whole health), looked up by id in `after`.
fn health_lost(before: &[(u32, i32)], after: &[(u32, i32)]) -> i32 {
    before
        .iter()
        .map(|(id, h)| {
            let now = after.binary_search_by_key(id, |(i, _)| *i).map_or(0, |k| after[k].1);
            (h - now).max(0)
        })
        .sum()
}

/// Whether a road on tile `at` could join a route: a neighbour is a road, route, city or port.
fn road_may_join(e: &Engine, at: usize) -> bool {
    let tiles = &e.s.map.tiles;
    let joins = |t: &engine::Tile| {
        t.has_road || t.has_route || t.improvement == CITY || t.improvement == improvement::PORT
    };
    chebyshev_near(side_of(e), at, 1).any(|j| j != at && joins(&tiles[j]))
}

/// The effects (`EFFECTS` each) of the offered moves, in their order; `threat` is this position's threat planes.
pub fn effects(e: &Engine, offer: &[(Row, Option<Command>)], threat: &[i16], out: &mut Vec<[i16; EFFECTS]>) {
    let me = e.current_player();
    let opp = crate::view::other_seat(e, me);
    let cells = e.s.map.tiles.len();
    let before = summary(e, me, opp);
    let clamp = |v: i32| v.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
    for (row, cmd) in offer {
        let mut fx = [0i16; EFFECTS];
        let Some(cmd) = cmd else {
            out.push(fx);
            continue;
        };
        if row[0] == EXAMINE_RUINS || matches!(cmd, Command::EndTurn) {
            out.push(fx);
            continue;
        }
        let threat_at = |t: i32| if t >= 0 && (t as usize) < cells { threat[t as usize] } else { 0 };
        let quick = row[0] == BUILD && row[3] == improvement::ROAD && row[2] >= 0 && !road_may_join(e, row[2] as usize);
        if quick {
            fx[0] = clamp(-row[5]);
            fx[EFFECTS - 1] = threat_at(row[2]);
            out.push(fx);
            continue;
        }
        let mut copy = e.clone();
        if catch_unwind(AssertUnwindSafe(|| copy.apply_unchecked(*cmd))).is_err() {
            out.push(fx);
            continue;
        }
        let after = summary(&copy, me, opp);
        // enemy units I could see that are gone or no longer enemies; units that came into view do not count
        let gone = before.theirs.iter().filter(|(id, _)| after.theirs.binary_search_by_key(id, |(i, _)| *i).is_err());
        let killed = gone.filter(|(id, _)| !copy.s.units.iter().any(|u| u.id == *id && is_enemy(me, u))).count() as i32;
        let theirs_now: Vec<(u32, i32)> = before
            .theirs
            .iter()
            .map(|(id, _)| {
                let h = copy.s.units.iter().find(|u| u.id == *id && is_enemy(me, u)).map_or(0, |u| i32::from(u.health));
                (*id, h)
            })
            .collect();
        let dest = if row[0] == MOVE || row[0] == TRAIN { row[2] } else if row[1] >= 0 { row[1] } else { row[2] };
        fx = [
            if after.met > before.met { 0 } else { clamp(after.stars - before.stars) },
            clamp(after.income - before.income),
            clamp(after.score - before.score),
            clamp(after.opp_score - before.opp_score),
            clamp(killed),
            clamp(before.mine.len() as i32 - after.mine.iter().filter(|(id, _)| before.mine.binary_search_by_key(id, |(i, _)| *i).is_ok()).count() as i32),
            clamp(health_lost(&before.theirs, &theirs_now)),
            clamp(health_lost(&before.mine, &after.mine)),
            clamp(after.explored - before.explored),
            clamp(after.cities - before.cities),
            clamp(after.population - before.population),
            clamp(after.levels - before.levels),
            threat_at(dest),
        ];
        out.push(fx);
    }
}

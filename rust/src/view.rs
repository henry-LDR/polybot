//! What the player to move sees, and the moves offered to it, in the same layout as the simulator's
//! `engine_fast.Batch` (python/src/batch.rs at the pinned commit), so models trained on that layout keep working.
//! Ported from batch.rs (MIT OR Apache-2.0).

use polytopia_sim as engine;
use engine::rules::diplomacy::get_relation;
use engine::{BotDifficulty, CityReward, Command, Engine, GameOptions, MapPreset, MapSize, PlayerSetup, UnitState, NATURE};

pub type Wc = engine::WorldCoordinates;
pub type Row = [i32; 6];

/// The game version whose rules are played.
pub const RULES: i32 = 124;
pub const MOVE_FIELDS: usize = 6;
pub const SCALAR_FIELDS: usize = 3;
pub const PLAYER_FIELDS: usize = 4;
pub const MAX_SEATS: usize = 4;
pub const TILE_PLANES: usize = 29;
pub const RESIGN: i32 = 35;
pub const CITY: i32 = 1;
const RUIN: i32 = 2;

pub fn tile_index(e: &Engine, c: Wc) -> i32 {
    e.tile_index(c).map_or(-1, |i| i as i32)
}

/// The seat that wins when `loser` resigns a two-seat game.
pub fn other_seat(e: &Engine, loser: u8) -> u8 {
    e.s.players.iter().map(|p| p.id).find(|&id| id != loser && id != NATURE).unwrap_or(0)
}

fn map_size(side: u16) -> Option<MapSize> {
    [MapSize::Tiny, MapSize::Small, MapSize::Normal, MapSize::Large, MapSize::Huge, MapSize::Massive]
        .into_iter()
        .find(|s| s.width() == side)
}

pub fn preset(map: i32) -> Option<MapPreset> {
    Some(match map {
        1 => MapPreset::Dryland,
        2 => MapPreset::Lakes,
        3 => MapPreset::Continents,
        4 => MapPreset::Archipelago,
        5 => MapPreset::WaterWorld,
        6 => MapPreset::Pangea,
        _ => return None,
    })
}

/// A new game: the same seed, tribes, map and mode give the same game as `engine_fast.Batch.reset`.
pub fn new_game(seed: i32, side: u16, tribes: &[i32], map: i32, mode: i32) -> Result<Engine, String> {
    let preset = preset(map).ok_or("unknown map type")?;
    let (turn_limit, score_limit) = match mode {
        engine::GAME_MODE_PERFECTION => (30, 0),
        engine::GAME_MODE_DOMINATION | engine::GAME_MODE_MIGHT => (0, 0),
        engine::GAME_MODE_GLORY => (0, 10_000),
        _ => return Err("unknown game mode".into()),
    };
    if !(2..=MAX_SEATS).contains(&tribes.len()) || tribes.iter().any(|&t| engine::game::tribe_name(RULES, t).is_none()) {
        return Err("tribes outside scope".into());
    }
    let options = GameOptions {
        version: RULES,
        seed,
        size: map_size(side).unwrap_or(MapSize::None),
        preset,
        players: tribes.iter().map(|&tribe| PlayerSetup { tribe, human: true }).collect(),
        difficulty: BotDifficulty::Easy,
        mode,
        turn_limit,
        score_limit,
    };
    let mut random = engine::rng::DotNetRandom::new(seed);
    let game_seed = random.next();
    random.next();
    Engine::try_new_game_with_seeds(&options, side, game_seed, &mut || random.next()).map_err(|e| e.to_string())
}

/// The row a command takes in the move list.
pub fn row(e: &Engine, me: u8, c: &Command) -> Row {
    use Command::*;
    let unit_tile = |id: u32| e.unit(id).map_or(-1, |u| tile_index(e, u.coordinates));
    let unit_cost = |ty: i32| e.t.unit(ty).map_or(-1, |u| u.data.cost);
    let n = -1;
    match *c {
        Move { unit, to } => [6, unit_tile(unit), tile_index(e, to), n, n, n],
        Attack { unit, target } => [2, unit_tile(unit), tile_index(e, target), n, n, n],
        Capture { unit, .. } => [7, unit_tile(unit), n, n, n, n],
        Train { city, unit_type } => [5, n, tile_index(e, city), unit_type, n, unit_cost(unit_type)],
        Build { at, improvement } => {
            let price = e.t.improvement(improvement).map_or(0, |i| i.data.cost.unwrap_or(0));
            [1, n, tile_index(e, at), improvement, n, price]
        }
        Research { tech } => [8, n, n, tech, n, e.tech_price(me, tech)],
        CityReward { city, reward } => [11, n, tile_index(e, city), reward as i32, n, n],
        Promote { unit } => [13, unit_tile(unit), n, n, n, n],
        Recover { unit } => [3, unit_tile(unit), n, n, n, n],
        HealOthers { unit } => [4, unit_tile(unit), n, n, n, n],
        Explode { unit } => [24, unit_tile(unit), n, n, n, n],
        Disband { unit } => [10, unit_tile(unit), n, n, n, n],
        Destroy { at } => [9, n, tile_index(e, at), n, n, n],
        Decompose { at } => [26, n, tile_index(e, at), n, n, n],
        Upgrade { unit, to } => [16, unit_tile(unit), n, to, n, unit_cost(to)],
        ExamineRuins { unit } => [14, unit_tile(unit), n, n, n, n],
        Stay { unit } => [21, unit_tile(unit), n, n, n, n],
        Swarm { unit } => [38, unit_tile(unit), n, n, n, n],
        Boost { unit } => [25, unit_tile(unit), n, n, n, n],
        Disembark { unit } => [36, unit_tile(unit), n, n, n, n],
        FreezeArea { unit } => [17, unit_tile(unit), n, n, n, n],
        BreakIce { unit } => [18, unit_tile(unit), n, 0, n, n],
        ClearTileEffect { at, effect } => [39, n, tile_index(e, at), i32::from(effect), n, n],
        BreakPeace { with } => [29, n, n, n, i32::from(with), n],
        PeaceTreaty { with } => [27, n, n, n, i32::from(with), n],
        PeaceResponse { with, accept } => [28, n, n, i32::from(accept), i32::from(with), n],
        EstablishEmbassy { with } => [30, n, n, n, i32::from(with), e.embassy_cost(me)],
        EndTurn => [15, n, n, n, n, n],
    }
}

/// The order of rows within a position: by the first five fields.
pub fn sort_key(r: &Row) -> [i32; 5] {
    [r[0], r[1], r[2], r[3], r[4]]
}

/// The rows offered to the player to move: its legal commands on explored tiles, plus Resign in a two-seat game,
/// sorted and without repeats, each with the command it stands for (`None`: Resign).
pub fn offered(e: &Engine) -> Vec<(Row, Option<Command>)> {
    let me = e.current_player();
    let explored = |r: &Row| {
        let anchor = if r[1] >= 0 { r[1] } else { r[2] };
        anchor < 0 || e.is_explored(me, anchor as usize)
    };
    let mut offered: Vec<(Row, Option<Command>)> =
        e.legal_commands().into_iter().map(|c| (row(e, me, &c), Some(c))).filter(|(r, _)| explored(r)).collect();
    let seats = e.s.players.iter().filter(|p| p.id != NATURE).count();
    if seats == 2 && !offered.is_empty() {
        offered.push(([RESIGN, -1, -1, -1, -1, -1], None));
    }
    offered.sort_by_key(|(r, _)| sort_key(r));
    offered.dedup_by_key(|(r, _)| sort_key(r));
    offered
}

/// The unit on `c` as `viewer` sees it: none on unexplored tiles, and an invisible foreign unit only at peace.
pub fn visible_unit(e: &Engine, c: Wc, viewer: u8) -> Option<&UnitState> {
    let i = e.tile_index(c)?;
    if !e.is_explored(viewer, i) {
        return None;
    }
    e.unit_at(c).filter(|u| u.owner == viewer || !u.invisible || e.at_peace(viewer, u.owner))
}

fn unit_effect_bits(u: &UnitState) -> i16 {
    [u.frozen, u.poisoned, u.boosted, u.invisible, u.bubble, u.petrified, u.swift, u.double_ready, u.charmed]
        .iter()
        .enumerate()
        .fold(0, |acc, (bit, &on)| acc | (i16::from(on) << bit))
}

/// The player to move's view: tile planes, scalars, player rows and techs, all -1 where unknown. The slices must be
/// pre-filled with -1.
pub fn write_view(e: &Engine, tiles: &mut [i16], scalars: &mut [i32], players: &mut [i64], tech: &mut [i16]) {
    let viewer = e.current_player();
    let cells = e.s.map.tiles.len();
    let plane = |k: usize| k * cells;
    let rainbow = e.has_tribe_ability(viewer, "rainbowvision");
    for (i, x) in e.s.map.tiles.iter().enumerate() {
        let mut set = |k: usize, v: i16| tiles[plane(k) + i] = v;
        if !e.is_explored(viewer, i) {
            set(0, 0);
            set(12, i16::from(rainbow && (x.improvement == RUIN || x.has_ruin)));
            continue;
        }
        set(0, 1);
        set(12, 0);
        set(1, x.terrain as i16);
        set(2, x.climate as i16);
        set(3, e.get_resource(x.coordinates, viewer).map_or(0, |r| r as i16));
        set(6, i16::from(x.owner));
        set(7, i16::from(x.capital_of));
        set(8, tile_index(e, x.ruling_city) as i16);
        set(9, i16::from(x.has_road));
        set(10, i16::from(x.has_route));
        set(11, x.effects as i16);
        let known = x.improvement != 0 && e.t.improvement(x.improvement).is_some();
        set(4, if known { x.improvement as i16 } else { 0 });
        set(5, 0);
        if known && x.improvement == CITY {
            if let Some(m) = e.improvement_rt(x.coordinates) {
                set(5, m.level as i16);
                set(27, m.rewards.iter().filter(|&&r| r == CityReward::Park).count() as i16);
                set(28, m.rewards.iter().filter(|&&r| r == CityReward::SuperUnit).count() as i16);
                if x.owner == viewer {
                    set(23, m.population);
                    set(24, i16::from(m.connected_to_capital_of_player));
                    set(25, m.xp);
                    set(26, i16::from(m.rewards.contains(&CityReward::CityWall)));
                }
            }
        }
        set(13, 0);
        set(14, 0);
        let Some(u) = visible_unit(e, x.coordinates, viewer) else { continue };
        set(13, u.type_idx as i16);
        set(14, i16::from(u.owner));
        set(15, u.health.div_ceil(10) as i16);
        set(16, i16::from(u.promotion != 0));
        set(21, u.xp as i16);
        if u.owner == viewer {
            set(17, unit_effect_bits(u));
            set(18, u.passenger.as_ref().map_or(0, |p| p.type_idx as i16));
            set(19, i16::from(u.moved));
            set(20, i16::from(u.attacked));
            set(22, tile_index(e, u.home) as i16);
        }
    }
    let me = e.s.players.iter().find(|p| p.id == viewer);
    scalars[0] = i32::from(viewer);
    scalars[1] = e.s.current_turn as i32;
    scalars[2] = me.map_or(0, |p| p.currency);
    let known: Vec<u8> = e.player_runtime(viewer).map(|r| r.known_players.clone()).unwrap_or_default();
    let mut rows: Vec<&engine::PlayerState> = me.into_iter().collect();
    let mut met: Vec<&engine::PlayerState> =
        e.s.players.iter().filter(|p| p.id != viewer && p.id != NATURE && known.contains(&p.id)).collect();
    met.sort_by_key(|p| p.id);
    rows.extend(met);
    for (k, p) in rows.iter().take(MAX_SEATS).enumerate() {
        let relation = if p.id == viewer { 0 } else { get_relation(&e.s, viewer, p.id).state as i64 };
        players[k * 4..k * 4 + 4].copy_from_slice(&[i64::from(p.id), i64::from(p.tribe), relation, i64::from(p.score)]);
    }
    let mut techs: Vec<i16> = e.techs(viewer).iter().map(|&t| t as i16).collect();
    techs.sort_unstable();
    for (slot, t) in tech.iter_mut().zip(techs) {
        *slot = t;
    }
}

/// How many tech slots a view has (the largest tech index + 1).
pub fn tech_width() -> usize {
    let tables = Engine::tables_for(RULES);
    tables.logic.tech.values().map(|t| t.idx + 1).max().unwrap_or(0).max(0) as usize
}

//! Analysis helper: one JSON line per game folder (init.bin + cur.bin), accounts hashed, names never read out.
use polytopia_sim::engine::load::LOADED_PLAYERS;
use polytopia_sim::engine::replay::SaveFile;
use polytopia_sim::Engine;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::io::Write;

fn h(s: &str) -> String {
    if s.is_empty() {
        return String::new();
    }
    let mut x = DefaultHasher::new();
    ("polytopia-matches-salt", s).hash(&mut x);
    format!("{:016x}", x.finish())
}

fn main() {
    let root = std::env::args().nth(1).expect("games folder");
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());
    let mut dirs: Vec<_> = std::fs::read_dir(&root).unwrap().flatten().map(|d| d.path()).collect();
    dirs.sort();
    for d in dirs {
        let mut games: Vec<_> = std::fs::read_dir(&d).unwrap().flatten().map(|g| g.path()).collect();
        games.sort();
        for g in games {
            let id = g.file_name().unwrap().to_string_lossy().to_string();
            let gp = g.to_string_lossy().to_string();
            let path = format!("{gp}/init.bin+{gp}/cur.bin");
            LOADED_PLAYERS.with(|v| v.borrow_mut().clear());
            let res = std::panic::catch_unwind(|| SaveFile::open(&path));
            let save = match res {
                Ok(Ok(s)) => s,
                Ok(Err(e)) => {
                    writeln!(out, "{{\"id\":\"{id}\",\"error\":{:?}}}", e).unwrap();
                    continue;
                }
                Err(_) => {
                    writeln!(out, "{{\"id\":\"{id}\",\"error\":\"panic\"}}").unwrap();
                    continue;
                }
            };
            let loaded = LOADED_PLAYERS.with(|v| v.borrow().clone());
            let st = &save.current;
            let n = st.players.len();
            let cur = &loaded[loaded.len().saturating_sub(n)..];
            let mut per_player_cmds = std::collections::BTreeMap::<u8, usize>::new();
            for c in &save.commands {
                *per_player_cmds.entry(c.player).or_default() += 1;
            }
            let s = &st.settings;
            let head = format!(
                "\"id\":\"{id}\",\"version\":{},\"seed\":{},\"w\":{},\"h\":{},\"turn\":{},\"status\":{},\"commands\":{},\"base_mode\":{},\"rules_mode\":{},\"map_preset\":{},\"difficulty\":{},\"opponents\":{},\"game_type\":{},\"turn_limit\":{},\"score_limit\":{},\"special_tribes\":{}",
                st.version, st.seed, st.map.width, st.map.height, st.current_turn, st.current_state as u8,
                save.commands.len(), s.base_game_mode, s.rules_game_mode, s.map_preset, s.difficulty,
                s.opponent_count, s.game_type, s.turn_limit, s.score_limit, s.allow_special_tribes
            );
            let players: Vec<String> = cur
                .iter()
                .filter(|p| p.id != 255)
                .map(|p| {
                    format!(
                        "{{\"id\":{},\"acct\":\"{}\",\"bot\":{},\"handicap\":{},\"tribe\":{},\"score\":{},\"end_score\":{},\"cities\":{},\"techs\":{},\"kills\":{},\"losses\":{},\"killed_turn\":{},\"resigned_at\":{},\"wiped_at\":{},\"resigned_turn\":{},\"cmds\":{}}}",
                        p.id, h(&p.account), p.auto_play, p.handicap, p.tribe, p.score, p.end_score, p.cities,
                        p.tech_count, p.kills, p.casualties, p.killed_turn, p.resigned_at, p.wiped_at,
                        p.resigned_turn, per_player_cmds.get(&p.id).copied().unwrap_or(0)
                    )
                })
                .collect();
            let state = save.current;
            let winners = std::panic::catch_unwind(move || Engine::from_state(state).game_winners()).unwrap_or_default();
            writeln!(out, "{{{head},\"winners\":{:?},\"players\":[{}]}}", winners, players.join(",")).unwrap();
        }
    }
}

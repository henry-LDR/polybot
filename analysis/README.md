# How the labels were made

1. **Extract** (`sim_patch/`): a local patch to polytopia-sim (`load_hook.patch`, against `a272e23`) records what the
   save loader reads per player; `game_meta.rs` (copy into polytopia-sim's `examples/`) prints one JSON line per game:
   settings, turns, commands, winner, and per player the tribe, kills, losses, resignation turn and a salted hash of
   the account id. Player names are never read out.

       cd polytopia-sim && git apply ../polybot/analysis/sim_patch/load_hook.patch
       cp ../polybot/analysis/sim_patch/game_meta.rs examples/
       cargo run --release --example game_meta -- ../polytopia-matches/games > games.jsonl

2. **Tournament ids**: `git grep '"ExternalTournamentId"' -- 'games/*/*/meta.json'` in polytopia-matches, turned
   into `tourn.json` (game id -> tournament id).
3. **Ratings** (`rate_players.py`): Bradley-Terry on decisive 1v1 games past turn 3, with a prior of two virtual
   games against a 1500 player; Elo scale.
4. **Tiers** (`label_tiers.py`): per game, from the two players' ratings (elite: both in the top 20%; strong:
   average above the median and no weak player; middle; low; unknown skill: a player with under 5 rated games), plus
   forfeit, other format, unreadable, and one high-volume account kept apart.
5. **Split** (`make_splits.py`): one elite/strong account in ten is a validation player; all their games are
   validation.

The scripts take the working folder as their first argument and expect `out/games.jsonl`, `out/tourn.json`.

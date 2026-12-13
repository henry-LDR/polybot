# Game mechanics, and how polybot should use them

**Sources:**
- [the Polytopia wiki](https://polytopia.fandom.com/wiki/The_Battle_of_Polytopia_Wiki), read on 9 December 2026, and its [Score](https://polytopia.fandom.com/wiki/Score) and [Map Generation](https://polytopia.fandom.com/wiki/Map_Generation) pages, read on 10 December;
- polytopia-sim's README, ENGINE.md and source;
- polybot's own code and results.

The wiki describes the current retail game. polytopia-sim implements the same rules: every tribe, diplomacy, the four modes, and fog of war. So nothing below is blocked on the engine. The work is in what the bot is shown and how it learns.

## Summary: every proposed change

One sentence on what changes and one on why, for every proposal in this document. Items 1–9, and the items marked *(added later)*, came after the first draft; section 7 has their details. The numbers in brackets point to the section with the details.

### Score [7.1]

**1. Opponent score history**
- **Change:** give the bot the opponent's score at the start of each of its last 5 turns, not just the current number.
- **Why:** how much their score changed during their turn is the bot's only clue to what they did in tiles it hasn't explored.

**2. Working backwards from their score**
- **Change:** compute the opponent points the bot can explain from what it sees (visible units, territory and cities, at the wiki's point values), and give the bot the unexplained rest and how fast it grows.
- **Why:** every point comes from a fixed rule, so an unexplained +200 usually means a tier-2 tech, +280 a newly claimed village, and +10 often a farm or mine.

**3. Opponent-guess output**
- **Change:** add an output that predicts the opponent's hidden numbers (techs by tier, cities, army size, stars), trained on large numbers of self-play and built-in-AI games where the simulator knows the true answers, plus the human games.
- **Why:** score changes can be read more than one way (+100 could be a tech or 20 explored tiles), and only many examples with known answers teach the bot which reading is likely.

**4. Score as a training signal**
- **Change:** add a small, fading reward for widening the score gap, in a form that can't change which strategy is best, plus an output that predicts the score gap 5 turns ahead.
- **Why:** a win or loss arrives once, after 30+ turns, while score moves every turn and tracks cities, techs, army and territory.

**5. Score as a measuring stick**
- **Change:** report each side's score and its six parts at turns 10, 20 and 30 in every arena match.
- **Why:** it shows which part of the bot's play got better or worse between versions, long before win rates change.

### Map generation [7.2]

**6. Map type as an input**
- **Change:** tell the bot which of the six map types it is on.
- **Why:** every rule for where villages and capitals go depends on the map type, and a human always knows it.

**7. Rule-based village and capital map**
- **Change:** for each unexplored tile, compute whether the map rules allow a village there, raise the odds near any resource seen, and mark which quarters of the map can hold the enemy capital.
- **Why:** resources only appear within two tiles of a village or city, and on four of the six map types each capital gets its own quarter, so most of the fog can be ruled out.

**8. "What's under the fog" output** (replaces the belief head in 3.5)
- **Change:** add an output that predicts, for each unexplored tile, the chance of a village, the enemy capital, each terrain and each resource, trained against the real map every game records.
- **Why:** softer patterns, such as each tribe's terrain rates, are easier to learn from millions of maps than to code by hand, and the answers come free.

**9. Practice on generated maps**
- **Change:** generate fresh maps with the simulator's map generator, cover them with realistic fog, and pretrain output 8 on them.
- **Why:** a map takes milliseconds to generate, so this part gets unlimited data without playing any games.

### Training and the value [4.1, 4.6, 7.3]

**10. Value fix**
- **Change:** train the value on only a few positions per human game and mostly on self-play, judge it at the start of each turn, and add outputs that predict the score gap, cities and income five turns ahead.
- **Why:** the value is worse than a coin flip on new games today, and PPO and any search both depend on it.

**11. Branched games** *(added later; on hold since 10 December)*
- **Change:** restart games from saved mid-game positions of human and self-play games, and play several different endings from each.
- **Why:** each saved position gets several new, independent results instead of one game result the network can memorize.

**12. Rotated boards** *(added later)*
- **Change:** train on every position in all 4 rotations, and also mirrored if a test shows mirrors play the same.
- **Why:** turning the board doesn't change the game, so this multiplies the move-training data by up to 8 for free.

**13. Faster self-play** (started: the Rust pool, section 7.5)
- **Change:** play 512–1,024 games at once, move all game-side work to Rust, and run the network in bf16.
- **Why:** 8 games a minute is the main bottleneck, and strong self-play systems play hundreds of thousands of games.

**14. Credit per turn**
- **Change:** compute PPO advantages per turn instead of per action.
- **Why:** a turn of 15–20 actions succeeds or fails as a whole, so credit per action is mostly noise.

**15. League of opponents**
- **Change:** train against a pool of past versions plus the built-in AI on hard and crazy.
- **Why:** a bot that only plays itself learns habits that only beat itself.

**16. Fading KL anchor**
- **Change:** shrink the penalty for drifting from the imitation model over training, instead of keeping it at 0.02.
- **Why:** the fixed penalty kept the 20-update model close to the clone (its KL only reached 0.17).

### Inputs the engine can compute [3]

**17. Economy numbers** [3.1]
- **Change:** add next turn's income, stars after income, tech prices, income per city, and each move's price, which the model ignores today.
- **Why:** most economic choices are "how many turns until this pays back", and the bot can't compare costs it isn't shown.

**18. City numbers** [3.2]
- **Change:** add the population each city still needs to level up, unit slots used and free, and whether it is under siege, and give level-up rewards embeddings that say what they give.
- **Why:** the right upgrade and reward in every city is a steady tempo gain, and today the bot can't see how close a city is to levelling.

**19. Travel cost to villages** [3.3]
- **Change:** add a plane of movement cost from my nearest unit to each unclaimed village.
- **Why:** expansion speed decides early games, and travel cost over forests and mountains is what a few convolution layers misjudge.

**20. What techs do** [3.4]
- **Change:** share one tech embedding between known techs and research moves, add each tech's price and how much it rises after the next capture, and map special-tribe techs onto the regular techs they replace.
- **Why:** the bot then knows what a research move unlocks and when it is cheapest, and lessons carry over between tribes.

**21. Defence multipliers** [3.5]
- **Change:** add planes with the defence bonus my unit, and an enemy unit, would get on each tile.
- **Why:** it is a key term in the damage formula and depends on techs, walls and Fortify, which the bot can't easily combine itself.

**22. Unit stats** [3.8]
- **Change:** build each unit type's embedding from its cost, stats and skills plus a learned correction, and reuse it for train-unit moves.
- **Why:** special-tribe units are rare in the data, and stats let a rare unit start from what its numbers say instead of from nothing.

**23. Enemy memory** [3.9]
- **Change:** add enemy unit positions from the last two turns as extra planes.
- **Why:** the direction an enemy army is moving matters, and hidden units are the one case where something seen can vanish.

**24. Modes, tasks and wider play** [3.11, 3.15] (wider play and other map sizes on hold since 10 December)
- **Change:** add the game mode, turn limit and task progress to the inputs, and later widen training step by step to 11×11, 16×16 and 3–4 players.
- **Why:** the network can handle other sizes and modes but has never trained on them, and Perfection and Glory reward tasks and score.

**25. Tribe order** [3.16]
- **Change:** train on the 12 regular tribes first, and add the 4 special tribes once unit and tech embeddings carry stats.
- **Why:** the special tribes' extra rules come up rarely, so early on they add noise without much to learn.

### Bigger network changes [4.2–4.5, 7.4]

**26. Move effects** [3.7, 3.10, 4.2]
- **Change:** for each legal move, the engine applies it to a copy of the game and tells the bot the result: stars and income, population and level-ups, damage dealt and taken, kills and losses, score, tiles revealed, captures, and whether the unit ends within enemy reach.
- **Why:** humans see a price and a battle preview before every move, and this turns the bot's job from simulating the rules into weighing known consequences.

**27. Threat and reach maps** [4.3]
- **Change:** add planes for how many enemies can hit each tile next turn and how hard, which enemies I can hit now, movement distance for both sides, zone of control, travel cost to the enemy capital, and the tiles the enemy can see.
- **Why:** losing units to obvious counter-attacks is the most common failure of weak bots, and reach depends on pathfinding that the engine computes exactly.

**28. Search inside the turn** [4.5]
- **Change:** before each move, search 32–128 continuations of the bot's own turn, guided by the policy and scored by the value at the end of the turn.
- **Why:** the opponent doesn't move during your turn, so each turn is a puzzle the engine can search cheaply; this is likely the largest single gain in strength.

**29. Expert iteration** [4.5]
- **Change:** train the policy toward the search's choices instead of PPO's advantages.
- **Why:** the search plays better than the network alone, so the network learns from a stronger teacher every round.

**30. Unit and city tokens** [4.4]
- **Change:** add a token for each unit, city and player with a few attention layers over them, and score moves as "this unit → that tile".
- **Why:** Might is decided by distant targets such as a capital ten tiles away, and attention lets every unit see every city in one step.

**31. Three-network comparison** *(added later)* [7.4]
- **Change:** train three networks the same way and compare them: the current 6-block CNN, a 9-block CNN, and the 9-block CNN with attention layers.
- **Why:** this separates what extra depth buys from what attention buys; attention may help with whole-board plans, but our data is small, so only a side-by-side test can show it.

### Strategy knowledge [6]

**32. Soft rules of thumb**
- **Change:** add small, fading bonuses or penalties to moves the guides favour or warn against (the Workshop on turn 0; don't partly upgrade a city), and use them to order moves in search.
- **Why:** they speed up early learning while still allowing the exceptions the guides admit to, and fading means they can't cap the bot.

**33. Goal shaping** (together with 4)
- **Change:** add small, fading rewards for gaining on the opponent in income, cities and army value.
- **Why:** goals like "second city by turn 3" predict wins, and they give a signal every turn instead of once a game.

**34. Opponent signs** (together with 3)
- **Change:** add inputs for the enemy army value and mix seen, the units they trained last turn, and defenders near their capital.
- **Why:** the bot can only learn when a push wins ("they stopped training units") if it can see the signs.

**35. Puzzle positions**
- **Change:** write test positions for known tactics, such as a super unit pushing out a besieger or a Knight chaining kills, and use them in training and tests.
- **Why:** they check directly that the bot finds tactics strong players know, and the engine already loads positions from JSON.

**36. Scripted strategy bot**
- **Change:** build a bot that plays the guides using the engine's exact numbers, in several styles (rusher, Defender-spammer, tech-greedy).
- **Why:** arm C showed that a consistent teacher helps, and the styles give the league varied opponents and a fixed yardstick.

**37. Plan tokens** (later)
- **Change:** have the bot pick a plan each turn (expand, develop, attack, defend) and condition its moves on it, with the plans found by clustering elite humans' turns.
- **Why:** it makes "when to push" an explicit decision instead of something hidden in every move.

**38. Strategy checklist** (cheap; do early)
- **Change:** for every principle in the guides, count in each arena match how often it applies and how often the bot follows it, next to the same counts for elite humans.
- **Why:** it turns "the model is bad" into a ranked list of what to fix next.

**39. Behaviour measures** [4.7]
- **Change:** report units lost per kill, the turn of the second and third city, income at turns 5, 10 and 15, reward choices, and the turn the capital falls.
- **Why:** each change should show which behaviour it fixed, not just a change in win rate.

**No change planned:** diplomacy (no use in one-on-one Might) and ruins (search samples the random reward).

## 1. Why the current bot plays badly

There are five causes, most important first. Each one is checked against our own code or numbers.

1. **The value head is worse than a coin flip on new games.**
   - **The numbers:** arm C's value head reaches 0.05 binary cross-entropy on training positions but 1.57 on held-out games. Always answering 50% would score 0.69.
   - **Why:** every position of a game is labelled with that game's result. There are only a few thousand training games, and each map is unique. So the network learns to recognise the game and recall how it ended, instead of judging the position.
   - **Why it matters:** PPO's advantages are built on this value, so most of the PPO learning signal was noise. That explains why 4 updates did nothing and 20 did little.

2. **Far too little reinforcement learning.**
   - The 20-update run played 2,560 games in 5.5 hours, about 8 a minute.
   - Self-play systems that reach strong human level play hundreds of thousands to millions of games.
   - The KL anchor to the clone (coefficient 0.02) also held the policy close to imitation: the KL only reached 0.17.

3. **Imitation gives a plausible move, not a plan.**
   - At 43% top-1 accuracy, the clone's first choice differs from the human's more often than not.
   - Played greedily, these errors compound inside a turn: a move that only makes sense as part of one plan is followed by a move from another.
   - A turn is roughly 15–20 decisions, so a turn without a slip is rare.

4. **The network has to do arithmetic it is bad at.** It is never told any of these:
   - its income;
   - what a move costs (the move's price is passed to the model, but `PolicyValueNet.forward` never reads it);
   - what an attack will do;
   - which tiles enemy units can reach next turn.

   A human sees all four on screen: income next to the stars, a price on every button, the battle preview, and enemy units in plain view. A CNN has to rediscover the damage formula, and path costs over forests, mountains, roads and zone of control, from a few million examples.

5. **No lookahead.**
   - Each decision is one forward pass. Yet within a turn the opponent doesn't move.
   - Apart from ruins and newly explored tiles, a turn is a deterministic single-player puzzle that a search could solve directly.
   - The engine copies a game in a few microseconds, so search is affordable.

**The opening numbers agree.**
- By turn 10 the best model has 8.3 units against its clone's 6.6. But it earns less at turn 8: 8.3 stars against the clone's 9.3, so it trades economy for army.
- Crazy's own turn-8 income of 10.9 is inflated: a Crazy bot's capital makes 5 stars a turn, while a human seat's makes 2.

## 2. The game in brief

- **The board:** a square grid, from 11×11 to 30×30 tiles; we play 14×14. Distance is Chebyshev: all eight neighbours of a tile are adjacent.
- **The start:** each player has a level-1 capital and one unit.
- **A turn:** a sequence of actions in any order, ended by End Turn. Players:
  - research technologies;
  - train units;
  - harvest resources and build;
  - move and attack with each unit;
  - capture villages;
  - choose rewards when a city levels up.
- **Money:** stars are the only currency, and cities produce them.

**How to win, by mode:**
- **Might** (what we train): capture every enemy capital.
- **Domination:** eliminate every opponent.
- **Perfection:** highest score after 30 turns.
- **Glory:** first to 10,000 points.

## 3. The mechanics one by one

For each mechanic: the rule in brief, what polybot sees today, and what to change and why.

### 3.1 Stars and income

**Rule:**
- **Recurring income:**
  - cities make 1 star a turn per level;
  - a human seat's capital makes 1 extra (a bot capital's income depends on difficulty, up to 5 for Crazy);
  - a Workshop or Park adds 1;
  - a Market adds 1 per level of an adjacent Sawmill, Windmill or Forge, up to 8.
- **What cuts income:** a city with an enemy unit standing on it (under siege) makes nothing, and negative population reduces income.
- **One-time stars:**
  - clearing a forest gives 1;
  - disbanding a unit returns half its cost;
  - meeting a player gives 1–11;
  - the level-3 city reward gives 5;
  - a starfish gives 8;
  - a ruin can give 10.

**Today:** the bot sees stars on hand only. Income has to be inferred from the city levels on the board.

**Change:**
- Add as global inputs:
  - next turn's income;
  - stars after that income;
  - the current cost of a tier-1, tier-2 and tier-3 tech.
- Add income per city as a tile plane.
- Embed each move's price, both raw and as a fraction of stars on hand.

**Why:** most economic choices are return-on-investment comparisons (the wiki's strategy page frames them as "turns to return"). The engine already has every input to that comparison, so giving them to the network costs nothing and removes the hardest arithmetic.

### 3.2 Cities, population and level-up rewards

**Rule:**
- **Levelling:** a city at level n needs n+1 population to reach the next level. Each level adds 1 star of income and 1 unit slot (a city supports level + 1 units).
- **Sources of population:**
  - harvesting fruit, animals or fish: +1 for 2 stars;
  - a Lumber Hut: +1 for 3 stars;
  - a Farm or Mine: +2 for 5 stars;
  - a Windmill, Sawmill or Forge: +1 or +2 for each adjacent Farm, Lumber Hut or Mine;
  - a city connection: +1 to both the capital and the connected city;
  - temples, monuments and lighthouses;
  - the +3 population reward.
- **Rewards on levelling up (a choice of two):**
  - level 2: a Workshop (+1 income) or an Explorer unit;
  - level 3: a city wall or 5 stars;
  - level 4: +3 population or border growth;
  - level 5 and up: a Park (+1 income, 250 points) or a super unit.

**Today:** city level, population, progress, wall, parks, super units and the connected flag are tile planes. The reward choice is a move option.

**Change:**
- Add three tile planes: population still needed for the next level, unit slots used and free, and "under siege".
- Give each reward option a meaningful embedding (income, unit, stars, wall) instead of a bare id.
- Track in evaluation which reward the bot picks.

**Why:** strong players nearly always take the Workshop, the 5 stars and the +3 population (wiki strategy page). A bot that gets these wrong loses tempo in every city.

### 3.3 Villages and expansion

**Rule:**
- A unit that starts its turn on a village can capture it, which ends that unit's turn.
- Villages are never on the map edge, and never two within one 3×3 block.
- Resources spawn only within two tiles of a city or village, so visible resources give away hidden villages.
- Expansion speed decides early games: the strategy pages aim for a second city by turn 3.

**Today:** villages are an improvement type, and a capture move appears when a unit stands on one.

**Change:**
- Add a plane of movement cost from my nearest unit to each unclaimed village, using the engine's pathfinding over terrain and roads.
- Add an auxiliary head that predicts how many cities I'll own five turns from now.

**Why:** expansion is the biggest early lever. Travel cost over forests and mountains is exactly what a few convolution layers misjudge.

### 3.4 Technology

**Rule:**
- **Tiers:** there are three. Tier 1 is open from the start; tier 2 and tier 3 each need the previous tech in their branch.
- **Cost:** tier × (number of cities) + 4. Literacy cuts this by a third, rounded up. Research therefore gets dearer with every city captured.
- **What techs unlock:**
  - units and buildings;
  - harvesting;
  - movement on water and ocean;
  - defence bonuses (Archery: forest; Climbing: mountain; Aquatism: water);
  - abilities (Disband, Destroy, clear, burn and grow forest);
  - sight of hidden resources (Climbing shows metal, Organization shows crops).
- **Tribe differences:** each tribe starts with one tech, and the special tribes replace some techs with their own.

**Today:** the bot sees the set of known techs as 64 bits, and research moves carry the tech's id as their option.

**Change:**
- Use one tech embedding for both the known-tech set and the research move's option, so the policy knows what a research move unlocks.
- Add each tech's current price and whether it's affordable.
- Add how much the price will rise after the next city capture.
- Map each special-tribe tech to the regular tech it replaces, plus a tribe flag, so what is learned carries over.

### 3.5 Terrain and maps

**Rule:**
- **Terrain types:** field, forest, mountain, shallow water, ocean, ice, flooded, algae, and clouds (unexplored).
- **Rough terrain:** forests and mountains end a move unless there are roads, or the unit has Creep or Air.
- **Special access:** mountains need Climbing to enter and give two-tile sight; ocean needs Navigation.
- **Defence bonus:**
  - 1.5× on forest, mountain or water once the matching tech is known;
  - 1.5× in a city for units with Fortify;
  - 4× behind a city wall.
- **Maps:** map types run from Drylands to Water World, and each tribe has its own terrain mix. A lighthouse sits in each corner.

**Today:** terrain, climate and resource one-hots, plus the explored bit.

**Change:**
- Add two planes: the defence multiplier my unit would get on each tile, and the one an enemy unit would get. They come from terrain, techs, city, wall and Fortify, and are the multiplier in the damage formula.
- Add a belief head that predicts, for each clouded tile, its terrain and whether it holds a village. Self-play knows the truth, so this trains for free, and it gives the network a measurable reason to explore. Section 7.2 extends this with the map-generation rules and pretraining on generated maps.

### 3.6 Movement

**Rule:**
- **Cost:** 1 movement point per tile, or 0.5 between road tiles (cities count as roads) in friendly or neutral territory. Rough terrain ends the move.
- **Zone of control:** a unit that moves next to an enemy unit must stop.
- **Water:** a land unit entering a port becomes a raft.
- **Basic limits:** one unit per tile; one move per turn.
- **Skills that change this:**
  - Dash: attack after moving;
  - Escape: move after attacking;
  - Persist: attack again after a kill;
  - Creep, Sneak, Hide, Air and Skate each change the movement rules.

**Today:** the bot sees unit positions and moved/attacked flags. The engine supplies the legal targets.

**Change:** the threat and reach maps in section 4.3.

### 3.7 Combat

**Rule** (the formula in common use; the wiki gives its terms):

```
attackForce  = attack  × hp / maxHp
defenceForce = defence × hp / maxHp × defenceBonus
damage       = round(attackForce  / (attackForce + defenceForce) × attack  × 4.5)
retaliation  = round(defenceForce / (attackForce + defenceForce) × defence × 4.5)
```

- **No retaliation when:** the defender dies, can't reach or see the attacker, or has Stiff; or the attacker has Surprise.
- **After a kill:** melee units advance into the tile; ranged units stay put.
- **Healing:** recovering heals 4 HP in own territory and 2 elsewhere; a Mind Bender heals its neighbours by 4.
- **Veterans:** after 3 kills a unit can be promoted to +5 maximum HP (units with Static can't).
- **Poison and area damage:** poison halves defence and blocks healing; splash and explosions deal half damage.

**Today:** the bot sees health, veteran status, kills and effect bits. It has to infer an attack's outcome itself.

**Change:** give every attack move its exact outcome:
- damage dealt and taken;
- whether the target dies;
- whether the attacker dies;
- whether the attacker ends on a tile enemies can hit next turn.

**Why:** the game shows humans this preview before every attack. It is the cheapest way to stop blunders such as attacking into a retaliation that kills the attacker.

### 3.8 Units and skills

**Rule:**
- **Count:** 65 unit types.
- **Regular tribes:**
  - Warrior (2 stars);
  - Rider, Archer, Defender (3);
  - Swordsman, Mind Bender (5);
  - Knight, Catapult, Cloak (8).
- **Naval:** units at sea become rafts, which can be upgraded to Scout or Rammer (5) or Bomber (15).
- **Super unit:** the Giant (40 HP) for regular tribes.
- **Special tribes:** each has its own units (Mermaid, Polytaur, Mooni, Shaman, Centipede, the dragons and more).
- **Every unit** has a cost, HP, attack, defence, movement, range and skills (Dash, Escape, Persist, Fortify, Splash, Stiff, Surprise, Convert, Heal, Hide, Creep, Freeze, Poison and others).

**Today:** unit kind is a 64-way one-hot, so the network knows nothing about what a kind can do until it has seen it often.

**Change:**
- Build each unit type's embedding from its stat vector and skill bits, plus a learned per-type correction.
- Use the same embedding for "train unit X" moves.

**Why:** special-tribe units are rare in the data. With their stats as input, a Shark or a Kiton starts from what its numbers say, not from nothing.

### 3.9 Fog and exploration

**Rule:**
- Unexplored tiles are hidden under clouds. Once explored, a tile stays visible for good; the only exceptions are units with Hide.
- **Sight radius:** 1 tile normally; 2 on a mountain or with the Scout skill.
- **Rewards for exploring:**
  - each explored tile is worth 5 points;
  - meeting a player gives stars;
  - finding a lighthouse gives population and counts toward the Eye of God monument.

**Today:** the explored plane and the engine's view of the map.

**Change:**
- The belief head from 3.5.
- A short memory: enemy unit positions from the last two turns as extra planes. The direction of an enemy advance matters, and hidden units are the one case where something seen disappears.

### 3.10 Buildings, roads and city connections

**Rule:**
- **Population buildings:** as in 3.2.
- **Roads and bridges:** roads cost 3 stars and bridges 5. Both speed movement, and they link cities to the capital for +1 population each.
- **Ports:** they connect cities across up to five water tiles.
- **Placement:** buildings use only tiles in your own territory, one per tile.

**Today:** improvements, roads, routes and the connected flag.

**Change:** the move effects in 4.2 cover this. For a build move they say which city gains population and whether it levels up. So the adjacency counts for Windmills, Sawmills and Forges are given, not learned.

### 3.11 Tasks and monuments

**Rule:** seven tasks each award a monument worth 3 population and 400 points:
- **Pacifist:** no attacks for 5 turns.
- **Wealth:** 100 stars.
- **Explorer:** all lighthouses.
- **Killer:** 10 kills.
- **Network:** 5 cities connected.
- **Metropolis:** a level-5 city.
- **Genius:** every tech.

**Today:** the bot sees nothing about task progress.

**Change:** add progress counters as globals. Low priority for Might, but they matter for Glory and Perfection.

### 3.12 Ruins

**Rule:** a unit that starts its turn on a ruin can examine it. It gets one of these, at random:
- 10 stars;
- a free tech;
- +3 population in the capital;
- an Explorer;
- a veteran Swordsman on land, or a veteran Rammer on water.

**Today:** the ruin plane.

**Change:**
- Nothing structural; the average value is learnable.
- Search has to treat the reward as random: sample it, or average over a few outcomes.

### 3.13 Score

**Rule:**
- **Units:** 5 points per star of cost.
- **Territory and exploration:** 20 per territory tile; 5 per explored tile.
- **Cities:** 100 plus 50 per level.
- **Buildings:** parks 250; monuments 400; temples 100–500.
- **Techs:** 100 per tier.

**Today:** the bot's own score is a global. The opponent's is too, but only once the two have met, and only the current total.

**Change** (section 7.1 adds score history and working backwards from it): use the score difference as a dense training signal:
- an auxiliary head that predicts the score difference five turns ahead;
- reward shaping of the form γΦ(s′) − Φ(s) with Φ = score difference, faded out over training. Shaping of this form provably leaves the best policy unchanged (Ng, Harada and Russell, 1999).

**Why:** score tracks army, territory, cities and tech, all of which predict a Might win.

### 3.14 Diplomacy

**Rule:**
- **Relations:** war, neutral or peace.
- **Peace treaties** (Strategy tech): attacks are forbidden and roads are shared.
- **Embassies** (Diplomacy tech): both sides get income, doubled at peace.
- **Capital vision:** you can see other tribes' capitals.

**Today:** the relation per player is in the player inputs, and the moves are legal.

**Change:** none for one-on-one Might, where peace with your only opponent can't win. Diplomacy matters with three or more players (see 4.4).

### 3.15 Modes, map sizes and player counts

**Rule:** four modes, six map sizes (11×11 to 30×30), up to 16 players.

**Today:** only 1v1 Might on 14×14. The network itself handles any board size, thanks to global pooling, but has never been trained on another.

**Change:**
- Add the mode and the turn limit to the globals.
- When widening, go in steps: 11×11, then 14×14, then 16×16, then three- and four-player games.

### 3.16 Tribes

**Rule:**
- **The 12 regular tribes** share one tech tree and unit set. They differ in starting tech, starting unit and terrain mix (Bardur has no crops, Xin-xi more mountains, Kickoo more water).
- **The four special tribes** each add rules of their own:
  - Aquarion: flooding, every unit amphibious, Atolls;
  - Elyrion: animals enchanted into Polytaurs, dragons;
  - Polaris: freezing water and units, movement on ice;
  - Cymanti: poison, Fungi, algae, converting enemy units.

**Today:** tribe one-hots. Every game draws two of all 16 tribes.

**Change:**
- Train on the 12 regular tribes first. The special tribes' rules come up in a small share of positions, so mixing them in from the start adds variance without much to learn from.
- Add them once unit and tech embeddings carry stats (3.4, 3.8).

## 4. Architecture changes, in order

### 4.1 A value that judges positions (do first)

**What to change:**
- **In imitation:** use only a few positions per game for the value loss each epoch, or stop training the value on human games altogether.
- **In self-play:** train the value there instead. Every game is a new map, and there are as many games as we choose to play.
- **Auxiliary heads**, each predicting five turns ahead:
  - the score difference;
  - my number of cities;
  - my income.

  These targets are dense, so they overfit less, and they teach the trunk about the economy.
- **Value at turn boundaries:** evaluate and train the value at the start of each turn rather than after each of the ~15–20 actions inside it. The data is less correlated, and the turn is the natural unit of credit.

**How to check it:** held-out value loss under 0.6, plus a calibration curve.

**Why first:** PPO's advantages and any search (4.5) both rest on the value, and today it is worse than a coin flip.

### 4.2 Move effects from the engine

**What to change:** for each legal move, the engine applies the move to a copy of the game and reports about a dozen numbers:
- change in stars, and in next turn's income;
- change in the affected city's population, and whether it levels up;
- units killed and lost; damage dealt and taken;
- change in each side's score;
- tiles explored;
- village or city captured;
- whether the moved unit ends within enemy reach.

These join the move's features in the policy head.

**Cost:** about 30 legal moves × one copy and apply of a few microseconds ≈ 0.1–0.2 ms per decision on one core. Spread over the 16 worker threads, that is well under the GPU's time per batch.

**Why:** this generalises the battle preview and price tags a human sees. It changes the policy's job from "simulate the rules" to "weigh known consequences", and should help imitation and RL alike.

### 4.3 Threat and reach maps

**What to change:** at each decision, the engine computes these planes:
- for each tile: how many enemy units could attack it next turn, and the largest damage one of them would deal to my unit there (with my defence bonus);
- the same from my side: which enemies I can hit this turn, and for how much;
- movement-cost distance from my nearest unit, and from the nearest enemy unit;
- zone-of-control tiles.

**Why:** losing units to obvious counter-attacks is the most common failure of weak bots. Reach depends on pathfinding over terrain, roads and zone of control. The engine computes it exactly; a 12-layer CNN only approximates it.

### 4.4 Units, cities and players as tokens

**Today:** a CNN over the tiles, with each move scored from the features at its source and target tiles.

**Proposal:**
- Keep the CNN for the map.
- Add a token for each unit, each city and each player. A token combines the CNN features at its tile with the entity's own attributes.
- Run a few transformer layers over those tokens.
- Score moves as pointers: unit token × target tile, city token × unit type, player token × tech. AlphaStar uses this pattern for its variable set of units.

**Why:** Might is decided by distant objectives, such as a capital ten tiles away. Attention lets every unit see every city in one layer, and a variable number of opponents fits naturally, which is needed for three or more players.

**Cost:** more parameters and slower positions. On 14×14 1v1 the CNN plus 4.2 and 4.3 may be enough, so this comes after them.

### 4.5 Search inside the turn

**The idea:** the opponent doesn't move until End Turn, so each turn is a single-player puzzle: find the sequence of my actions that leaves the best position at End Turn.

**At play time:** a Gumbel-style search (Danihelka et al., 2022, "Policy improvement by planning with Gumbel") over my own actions. The policy serves as the prior and the value (4.1) scores the position at the end of the turn, with 32–128 simulations per decision.

**In training:** expert iteration. The search's move distribution becomes the policy's training target, replacing PPO's noisy advantages.

**Why:**
- At a fixed network size, search makes a 43%-accurate prior play far better, and the improvement shows without millions of games.
- The engine is made for it: copies take microseconds, and random play runs at 68,000 decisions a second per core.

**Caveats:**
- Ruins and newly explored tiles are random, so sample them.
- The opponent's reply lives in the value function, not in the search, so the value has to be good first.

### 4.6 The training loop

- **Throughput:** 8 games a minute is the bottleneck.
  - Play 512–1,024 games at once.
  - Keep the per-decision loop in Rust.
  - Run the network in bf16 on large batches.
- **Credit:** compute advantages per turn, not per action.
- **Opponents:** a league of past snapshots plus the built-in AI on hard and crazy, so the bot doesn't overfit to itself.
- **KL anchor:** decay it over training; at a fixed 0.02 it held the policy near the clone.
- **Reward:** win or loss, plus the score shaping from 3.13 early on.

### 4.7 Evaluation

- Keep the Elo ladder anchored on the built-in AI.
- Add per-game measures of behaviour, so each change shows which behaviour it fixed:
  - units lost per kill;
  - turn of the second and third city;
  - income at turns 5, 10 and 15;
  - city-reward choices;
  - turn the capital falls.

## 5. Suggested order of work

Item numbers refer to the summary at the top.

| Step | What | Engine work | Expected effect |
|---|---|---|---|
| 0 | Measures: score parts, strategy checklist, behaviour measures (5, 38, 39) | none | shows what each later step fixes |
| 1 | One retrain, done three times for the three networks (31): value fix and rotations (10, 12); score and map inputs and outputs, with map pretraining (1–4, 6–9); check held-out calibration | medium: all game-side work in Rust (7.5); score history, map type and village rules in the bot's view | makes PPO and search usable; the bot reads the fog; picks the network |
| 2 | Inputs: income, move price, tech cost, siege, unit slots, defence multipliers, unit stats (17–23) | small (bindings expose numbers the engine has) | better economy, cheaply |
| 3 | Move effects (26) | medium (apply-on-copy per legal move, in Rust) | removes most tactical blunders |
| 4 | Threat and reach maps (27) | medium | fewer units lost |
| 5 | Search inside the turn, at play time (28) | medium | likely the largest single gain in strength |
| 6 | Expert iteration, faster self-play, credit per turn, league, fading KL (13–16, 29) | large | steady improvement over time |
| 7 | Unit and city tokens (30); plan tokens (37); more modes (24, 25) | large | generality |

On hold since 10 December: branched games (11), and wider play and other map sizes (24).

Step 0 is analysis code only. Step 1 needs the training data re-exported with the new fields, and comparison runs with and without the score items and the map items to measure what each adds. Step 2 is mostly Python plus a retrain. Steps 3 to 5 extend the Rust bindings.

## 6. Putting strategy knowledge into the bot

**Sources:** the wiki's guides: [Strategies](https://polytopia.fandom.com/wiki/Strategies), Observations and General Strategies, Play Aggressive, Catalog of Tactics, and Domination. The Reddit guide on aggressive play couldn't be read: Reddit blocks automated fetching.

### 6.1 The idea: different kinds of advice go to different places

A strategy guide mixes five kinds of advice. Each kind belongs in a different part of the bot.

| Kind of advice | Example from the guides | Where it goes in the bot | Why there |
|---|---|---|---|
| **A calculation the advice depends on** | "simulate your attack on the battle calculator"; "turns to return" of an upgrade; "tech costs more after you take a village" | **Inputs**: the move effects (4.2), threat maps (4.3) and economic numbers (3.1) | The bot can't follow advice it can't compute. Given the numbers, it learns the rule and its exceptions. |
| **A rule of thumb with conditions** | "take the 5 stars, not the wall, unless the city is contested"; "don't partly upgrade a city" | **A soft prior**, h(s, a): a bonus or penalty added to a move's logit, faded out during RL; also used to order moves in search | The guides say "almost always", so a hard rule would forbid the exceptions. A fading prior speeds early learning without capping the bot. |
| **An intermediate goal** | "second city by turn 3"; "about 20 stars a turn by turn 10"; "train enough units" | **Auxiliary heads and reward shaping**: γΦ(s′) − Φ(s) on income, cities and army value, compared with the opponent's | Shaping of this form provably leaves the best policy unchanged, and it makes the signal dense. |
| **A tactical pattern within one turn** | kill order ("kill, don't wound"); scouting with Dash before attacking; spawning a super unit to push out a besieger; a Knight chaining kills | **Search inside the turn** (4.5), plus puzzle positions for training and tests | These are sequences of actions inside one turn, exactly what a turn search finds. The engine reads JSON positions, so we can write the puzzles. |
| **Judgement about the opponent** | "push when they spam Defenders or stop training units"; "don't over-extend"; "hide your build-up" | **Features about the opponent**, plus **opponents in the league** that play these styles | The value function learns when a push wins only if it can see the signs, and only if it has met such opponents. |

**The order of preference is inputs, then goals, then search, then priors.** Hard rules come last, and only for moves that are never right; today that is just Resign, which is already masked.

**Why not hard-code the guides?**
- A bot that obeys them can't become better than them.
- The guides are dated. The wiki warns about this itself, and some advice names buildings that no longer exist, such as the Customs House.
- Most tips are shortcuts for computations a human can't do quickly. The engine does those computations exactly.

### 6.2 Every principle, and where it goes

#### Economy

| Principle | Where it goes | How to check it |
|---|---|---|
| Turn 0: level the capital to 2 and take the Workshop (not the Explorer, not a second Warrior) | Prior on the reward choice; already common in elite human games | share of games with the Workshop on turn 0 |
| Level-3 reward: 5 stars, not the wall, unless the city is threatened | Inputs: threat on the city (4.3); prior | reward choices made while the city is threatened and while it is not |
| Level 2→3 first in each turn: it costs only 1–2 stars once the 5-star reward is counted | Move effects (the reward's stars shown); search finds the ordering | turns where a cheap upgrade was available but not taken |
| Level 4: +3 population unless border growth brings 3+ population's worth | Move effects: resources that border growth would bring in | reward choices |
| Level 5+ in Might: the super unit | Prior; mode in the inputs | reward choices |
| Don't partly upgrade a city: population short of a level-up ties up stars | Move effects: whether the city levels up; small prior penalty for population that doesn't level a city, unless an enemy could block the resource | stars spent on population that didn't level a city |
| Don't build over a resource you could harvest; don't block Market or Forge spots | Move effects: resource destroyed, adjacency lost | how often this happens |
| Research only when the tech is used soon: for a unit, an affordable full upgrade, a resource about to be taken, or survival | Inputs: what the tech unlocks (shared tech embedding, 3.4) and whether its use is affordable this turn | stars spent on techs never used within 3 turns |
| Research just before taking a village (the price rises by 1/2/3 stars per tier) | Inputs: price now and after the next capture; search orders research before capture | order of research and capture within a turn |
| Judge income by turns to return; take income now, since one-time stars can wait | Inputs: income, price, change in income per move | — |
| Expand fast: second city by turn 3, about 20 stars a turn by turn 10 | Auxiliary heads (cities and income 5 turns ahead); shaping | turn of the 2nd and 3rd city; income at turns 5, 10 and 15 |
| About to lose a city: clear its forests | Value function; search | — |

#### Tactics

| Principle | Where it goes | How to check it |
|---|---|---|
| Kill, don't wound: attack only when the target dies this turn; try different attack orders | Move effects (kills, damage, retaliation); search over attack orders; prior penalty for a wound that leaves the attacker exposed | units lost per kill; attacks that leave both units alive |
| Warrior against Warrior, no bonus: the one who attacks first loses that unit | Move effects plus threat maps make it visible | — |
| A Warrior with a defence bonus takes 3 hits; a Rider is a poor city defender | Defence-multiplier planes (3.5) | — |
| Give one unit 3 kills to make it a veteran | Kills plane (already there); search picks which unit finishes | veterans per game |
| Scout before killing: a Dash unit steps next to the enemy to reveal fog, then attacks | Move effects: tiles revealed; search | — |
| Explore in pairs that leapfrog; corners reveal 5 tiles; keep away from water early | Move effects: tiles revealed; belief head (3.5) | tiles explored by turn 6 (already measured) |
| Catapults placed to cover each other; protect ranged units | Threat maps: own coverage against enemy reach | ranged units lost |
| Spawn a super unit in a besieged city to push the besieger out | Search; puzzle positions | puzzle pass rate |
| A Knight can chain kills through 10-HP units | Search; puzzle positions | puzzle pass rate |
| Train enough units: a unit is useful if it attacks or explores every turn | Shaping on army value; idle-unit count as an input | idle units per turn; unit slots used |
| Leave the nest: no idle units in safe cities | Threat maps show the city is safe | same |
| Land only on enemy cities, unless landing in force | Threat maps; search | — |
| Rider: hit, then escape | Move effects with threat at the end position | — |

#### Strategy

| Principle | Where it goes | How to check it |
|---|---|---|
| Push when the opponent spams Defenders, stops training units, or leaves the capital weak | Opponent inputs: army value seen and its mix, units trained last turn (two turns of history, 3.9), defenders near their capital; league opponents with these habits | win rate against each scripted style |
| Don't over-extend | Threat maps: own units that can die next turn | units lost the turn after an advance |
| Mass for a one-turn push; hide the build-up; feint elsewhere | A plane of tiles the opponent can see (from their units' sight); turn search for the push itself; a plan token later (6.3) | — |
| Higher income wins a war of attrition; economy first, then army | Shaping on income difference; value function | — |
| Might is won at the capital | Plane of travel cost to the enemy capital; capital-defence inputs | turn the enemy capital falls |

### 6.3 Three more ways in, for later

1. **A scripted strategy bot as teacher and sparring partner.**
   - **Evidence it helps:** arm C, which first learned from the built-in AI's consistent games, beat every arm that learned only from humans.
   - **What to build:** a bot that plays the guides, using the engine's exact numbers (attack calculator, threat maps, turns to return).
   - **Uses:**
     - a better first teacher than the built-in AI;
     - a league opponent, in several styles (Defender-spammer, tech-greedy, rusher);
     - a fixed yardstick.
   - **Risk:** imitation stops at the teacher's level, so it is only a starting point.
2. **Plan tokens.** At the start of each turn the policy picks a plan (expand, develop, attack a target, defend), and its moves are conditioned on that plan. The plans can be found by clustering turns in elite games. This is how "when to push" becomes an explicit decision. It is a large change; do it after search.
3. **A strategy checklist, run with every arena match** (do this first; it is cheap):
   - For each principle above, count how often it applies and how often the bot follows it.
   - Count the same in elite human games.
   - The principles with the biggest gap between the bot and elite humans are the ones to work on next.

   This turns "the model is bad" into a ranked list of what it does wrong.

## 7. Added after the first draft

### 7.1 Score (items 1–5)

**Point values** (wiki):
- **Units:** 5 per star of cost; super units 50. Upgrading a boat adds nothing, and a converted unit changes neither side's score.
- **Territory and exploration:** 20 per territory tile; 5 per explored tile.
- **Cities:** 100, plus 50 per level above 1 (5 per population point plus a level-up bonus). A level-1 city with 9 territory tiles is worth 280.
- **Buildings:** parks 250; monuments 400; temples 100 per level, up to 500.
- **Techs:** 100 per tier.
- **Losses:** points go when a city is captured, a building is destroyed, or a unit is killed or disbanded.

**What the simulator does today** (checked in its source):
- `compute_score` follows these values exactly, and each player's stored score changes as moves happen, as in the real game.
- The bot's view shows the opponent's score only after the two have met, and only the current total. Nothing tells it how the score changed.

**How the opponent-guess output (item 3) trains:**
- Its inputs are only the bot's own view, including the score history and the unexplained part of the opponent's score.
- Its targets are the opponent's true numbers: techs by tier, cities, army value, stars.
- **Its data:**
  - large numbers of self-play games and built-in-AI games, where the simulator knows every answer;
  - the human games, replayed.

  Every game gives targets for both seats. The built-in AI needs no network, so its games are cheap to make in bulk.
- **Its test:** held-out human games. Opponents differ in style (the built-in AI researches and expands differently from people), and humans are who the bot finally plays.

### 7.2 Map generation (items 6–9)

**Rules** (wiki; where the wiki is unclear, the simulator's generator code decides):
- **Order:** capitals, then villages, terrain, resources, and finally ruins and starfish.
- **Capitals:**
  - On Drylands, Lakes, Archipelago and Water World, the map is split into 4 quarters (for up to 4 players), and each capital goes in a different quarter.
  - On Continents and Pangea, capitals are picked from the villages to be as far apart as possible, preferably next to water.
- **Villages:**
  - never on the map edge, and kept apart from other villages and cities (the wiki's exact distances contradict each other);
  - Lakes and Archipelago place up to two "suburb" villages near each capital;
  - a 14×14 Continents or Pangea map has one village on a tiny island.
- **Resources:** only within two tiles of a village or city, and much denser right next to one (fruit 18% of field tiles there, against 6% further out).
- **Tribe terrain rates:** for example Xin-xi 1.5× mountains and metal, Bardur no crops, Vengir 0.1× fruit and animals, Kickoo 2× water.
- **Ruins:** 5 on a 14×14 map, never next to another ruin or a village.

**What the bot sees today:** it isn't told the map type. The type is stored in every game state, the human games included, so it can be added.

**Plan:**
- Item 7's rules are taken from the generator's code and checked against the real maps of the ~8,400 human games.
- Output 8 trains on the real map of every human, AI and self-play game, and is pretrained on freshly generated maps (item 9).
- None of this lets the bot see through fog while playing: true maps are only training targets.

### 7.3 More games from the same data (items 11 and 12)

**Branching** (on hold since 10 December):
1. Replay a recorded game to the start of a turn and save the position.
2. Play several endings from it, each with a new random seed, one random legal move at the branch point, and sampled rather than top moves.
3. The saved position's value label is the average of the results.

This is how AlphaGo trained its value network: 30 million self-play games, one position from each, with a random move at the branch point. Engine work: the batch runner can only start games from a seed, so it needs to start from saved positions, with a test that save, load and play gives the same game.

**Rotations and mirrors:**
- Distances on a square grid don't change when the board is turned, and the bot's inputs contain no coordinates or facings.
- One rule differs under a mirror: a pushed unit always tries the same side first, so a mirror can send it the other way when both sides are free.
- **The test:** turn 1,000 positions 8 ways, and check that the legal moves match and that play continues identically. It decides whether mirrors are used.
- Rotations help the policy. They don't fix the value's memorizing, since turned copies share one result.
- **Turn each position on its own, never a whole batch** (fixed 11 December, 4e70fc5). The first step-1 run turned
  whole batches, so each batch's statistics depended on its turn and batch norm's running statistics, which play
  uses, fit none of them: at step 12000 the original network predicted 66% of held-out moves with each batch's own
  statistics but 38% to 61% with the running ones, depending on the turn, and its benchmarks against Crazy were made
  that way. The run was moved onto the fix at step 13,630, keeping its weights.

**Not worth doing:** resampling or duplicating whole games. That adds weight, not information.

### 7.4 Network shape (items 30 and 31)

**Keep the CNN.**
- A pure ViT needs far more data than ~8,400 games.
- Polytopia is mostly local: a 3×3 convolution is one step in any direction.
- The trunk already reaches the whole board through 13 convolution layers and global pooling.

**Attention is worth testing in two places:**
- attention layers over the 196 tiles inside the CNN (item 31);
- unit and city tokens (item 30), later.

**The comparison (item 31), decided 10 December:**

| Network | Body | Parameters (about) |
|---|---|---|
| Original | 6 residual blocks, 96 channels (today's network) | 1.4M |
| Deeper | 9 residual blocks, 96 channels | 1.9M |
| Deeper with attention | the 9 blocks, plus one attention layer over the tiles after blocks 3, 6 and 9, with a learned bonus for each offset between two tiles | 2.2M |

All three get the same new inputs and outputs (step 1), the same data, the same number of training steps and the same seeds. Then they are compared on held-out move accuracy, held-out value loss and calibration, the opponent-guess and map-guess errors, and arena results: each against the built-in Crazy AI, and round-robin against each other. The deeper network on its own shows what depth buys; the attention network against it shows what attention adds.

**First result (runs/cmp, finished 11 December):** this run used the old inputs, before step 1; the step-1 run
repeats it with the new ones. Standard errors are about 0.03 for 200 games and 0.05 for 100.

| | Original | Deeper | Attention |
|---|---|---|---|
| Held-out human moves predicted exactly | 42.9% | 43.0% | 43.5% |
| Against Crazy after imitation (200 games) | 0.775 | 0.69 | 0.805 |
| Against Crazy after PPO (200 games) | 0.805 | 0.80 | **0.84** |
| Head-to-head after PPO (100 games each) | beat Deeper 0.58; lost to Attention 0.36 | lost to Attention 0.37 | |

- Attention is ahead on every measure, and it wins both head-to-head matches by more than 2.5 standard errors.
  Depth alone does not help: the deeper network is the weakest after imitation and loses to the original head to
  head. So the gain comes from attention, which lets every tile take in the whole map.
- All three beat the released C-ppo20, which scored 0.78 on 50 of the same games.
- Imitating built-in-AI games alone gave 0.07 to 0.10 against Crazy; the human games are what made the networks
  good (0.60 to 0.70 within 6,000 steps).
- The value overfits: during human imitation its training loss fell to 0.05 while the held-out loss rose from
  about 1.0 to 1.3 to 1.5, worse than always guessing 50% (0.69). It memorises which games were won. Step 1 trains
  it on turn starts only; search inside the turn (below) waits on a better value.

**Step-1 result (runs/step1, finished 11 December):** the same three networks, data and settings, plus everything in
step 1: the new inputs and guessing outputs, map pretraining, rotations, the value trained on turn starts, and a
fading score bonus in PPO. The comparison run's numbers are in brackets; standard errors as above.

| | Original | Deeper | Attention |
|---|---|---|---|
| Held-out human moves predicted exactly | 44.1% (42.9%) | 44.2% (43.0%) | 44.8% (43.5%) |
| Held-out value loss after imitation | 0.75 (1.32) | 0.63 (1.39) | 0.60 (1.52) |
| Against Crazy after built-in-AI games only (100 games) | 0.135 (0.07) | 0.115 (0.10) | 0.15 (0.085) |
| Against Crazy after imitation (200 games) | 0.735 (0.775) | 0.765 (0.69) | 0.82 (0.805) |
| Against Crazy after PPO (200 games) | 0.855 (0.805) | 0.83 (0.80) | **0.885** (0.84) |
| Head-to-head after PPO (100 games each) | beat Deeper 0.555; lost to Attention 0.42 | lost to Attention 0.35 | |

- Step 1 made every network stronger after PPO, by 0.03 to 0.05 against Crazy. Played directly, step 1's attention
  network beat the comparison run's attention network 0.605 (60 won, 39 lost, 1 drawn; 2.1 standard errors). It is
  the strongest network so far.
- The value gained the most: its held-out loss is about half the comparison run's. It still overfits (training loss
  about 0.40), and the original network's 0.75 is still a little worse than always guessing 50%, so the value needs
  more work before search inside the turn can rely on it.
- After imitation alone the change is small and mixed (original 0.04 lower, deeper 0.075 higher); the gains show up
  in PPO, which uses the value to judge which moves worked.
- Attention again wins both of its head-to-head matches.

### 7.5 Rust and compute

**All game-side work moves to Rust** (crate `rust/`, Python module `polybot_core`). Python keeps the networks and their training, because the GPU does that arithmetic and Rust would not make it faster.

**Done (10 December):** `polybot_core.Pool` plays many games at once.
- Rust plays every built-in-AI move and starts the next game in a slot as soon as one ends; Python runs one batched forward pass per network per round (`polybot/play.py`).
- It measures each game as it goes: score and its six parts, income, cities, city levels, units, army value, techs and tiles explored at turns 5–50; the turns of the second and third city; the turn the capital fell; city-reward choices; kills and losses.
- **Parity:** tests/test_pool_parity.py checks that the views and move lists equal the simulator's `engine_fast.Batch`, step by step, and that built-in-AI games end the same way.
- **Speed on the laptop** (RTX 4060 laptop GPU, best model):
  - 64 games against Crazy: 85 s on the old loop, 38 s on the pool (2.2×), with the same result.
  - 512 games against Crazy: 255 games a minute, against the old loop's 45.
  - 256 self-play games: 184 games a minute, 2,231 network decisions a second, about 730 decisions per game.
  - The network is now the bottleneck (70 of 83 s in self-play); the Rust side takes the rest.

**Also done (10 December):**
- `polybot_core.Stream` makes training batches straight from games, so the 76 GB of stored positions are no longer
  needed: recorded human games are replayed from their save files (0.3 GB), and built-in-AI games are played from
  seeds. tests/test_stream_parity.py checks that its positions equal the old exporters' exactly. On 2 threads it gives
  about 7,500 human positions a second, or 2,900 from fresh AI games, well above what one GPU trains on.
- `polybot/imitate.py` trains several networks in lockstep on the same batches (a fair comparison, and the games are
  replayed once). `polybot/ppo_pool.py` runs PPO for several networks on one pool. Both benchmark every network
  against the built-in Crazy AI at every evaluation, checkpoint at least every 10 minutes, and resume after an
  interruption.
- `polybot/pipeline.py` runs the comparison start to finish (arm C's recipe, the bake-off winner):
  1. imitation on about 4,500 fresh built-in-AI games (about 3M positions);
  2. imitation on the elite and strong human games, early-stopped on the held-out players' games;
  3. 30 PPO updates of 64 games per network;
  4. an arena: each network against Crazy (200 games, before and after PPO) and the PPO networks against each other.

**Step 1, built (10 December; on with `python -m polybot.pipeline --step1`):**
- Inputs (rust/src/extras.rs, polybot/extras.py): the map type (item 6); each side's score at the start of the
  mover's last 5 turns and the changes between them (item 1); the part of the opponent's score the bot cannot account
  for from its seen units, territory, cities and buildings, and how it changed (item 2); and three tile planes from the map generator's rules
  (item 7): where a village is still possible, where the enemy capital is still possible, and how many seen
  resources nearby have no city seen within 2 tiles of them (one must be hidden near).
- The capital rule follows the generator's two paths. Dryland, lakes, archipelago and water world cut the map into a
  2 x 2 grid and give each capital its own cell's inner square. Continents and pangea use the island rule: 2+ tiles
  from the edge, never exactly 3, and more than 3 tiles from the other capital (with the grid rule as well, since the
  game falls back to it). On 120 test games it never ruled out the real enemy capital, while marking only 10-24% of
  the fog as possible. The village rule caught 89-100% of hidden villages and marks about half the fog.
- Outputs, trained against the truth the simulator knows: the opponent's techs, cities, city levels, units, army
  value, stars and score (item 3); city kind, terrain and resource for every unexplored tile (item 8); and the score
  gap, cities and income at the start of the mover's turn 5 turns on (items 4 and 10).
- The value is trained only at the first decision of each turn (item 10), and every training batch is turned by a
  random quarter turn (item 12; mirrors are not used until the test in 7.3 is run).
- An older checkpoint loads into the bigger network with the new inputs switched off, so it plays exactly as before
  until training changes it (tests/test_extras.py).

- Pretraining on generated maps (item 9): rust/src/maps.rs makes fresh two-player maps with the simulator's
  generator and covers each with the fog 0-5 scout walks from the capital leave (12-85% of the map explored, median
  30%). It makes about 500 maps a second on 2 threads; `--maps N` trains the fog output on N batches of them before
  the games. In a short test, 150 batches brought the fog output's loss on real games from 0.44 to 0.20.

- The score reward (the rest of item 4): in PPO, each step's advantage gets 0.1 x the change in the mover's score
  lead (in thousands of points), with the lead counted as 0 once the game ends. That is potential-based shaping, so
  over a game the bonuses add up to a constant and cannot change which strategy is best; the value's targets stay
  the plain result. The weight fades to 0 over the first 20 updates (`--score-coef`, `--score-fade`).

**Step 2, built (10 December; on with `python -m polybot.pipeline --step2`, which also does everything in step 1):**
- Globals (items 17 and 18): next turn's income, stars after it, cities, units, and free unit slots across all cities.
- Each move now carries its price in stars into the policy (item 17): train, build, research and upgrade moves. The
  research price already follows the number of cities and Literacy, so it is the tech's real price this turn.
- Tile planes (items 18, 21, 22 and 23): the population a seen city still needs to level up; free unit slots in my
  cities; a seen city with another player's unit on it (siege); the defence bonus my unit would get on each explored
  tile (10, 15 with the terrain's defence tech or in my city, 40 behind my city wall, as the engine's own rule); the
  defence bonus of each visible enemy unit (which also shows Fortify and poison); attack, defence, movement, range
  and maximum health of each visible unit; where enemy units stood at the start of my last two turns; and (item 19)
  the travel cost from my nearest unit to every tile (a step costs 1, or 2 onto a forest or mountain without a road,
  each unit entering only terrain it may; unexplored tiles count as cost 1).
- A step-1 network grows into a step-2 one with the new inputs switched off and the price layer at zero, so it plays
  exactly as before until training changes it (tests/test_extras.py); step-1 networks read only the step-1 part of
  the same arrays.
- Not yet: one shared tech embedding with tech effects (20), unit embeddings built from
  stats for train-unit moves (the rest of 22), and level-up reward embeddings (the rest of 18).

**Step 3, built (10 December; on with `python -m polybot.pipeline --step3`, which also does steps 1 and 2):**
- Move effects (item 26, rust/src/effects.rs): every offered move is applied to a copy of the game, and the policy
  gets 13 numbers for it: the change in stars, next turn's income, my score and the opponent's score; enemy units
  killed or converted and my units lost; damage dealt and taken; tiles explored; and the change in my cities, their
  population and their levels; plus how many enemy units could attack the moved unit's tile next turn. Only units
  the mover can see count. Examining ruins is the one random move in the rules, so it gets no preview (nor do ending
  the turn and resigning).
- Threat and reach maps (item 27), six tile planes from the units the mover can see: how many enemy units could
  attack each tile next turn after moving, and the strongest of them; how many of my units could attack each tile
  this turn; enemy zone of control; what enemy units can see; and the travel cost from the nearest enemy unit.
- A step-2 network grows into a step-3 one with all of this switched off at first (tests/test_extras.py).
- Cost: positions carry about 130 moves each in AI games and 90 in human ones, and road builds make the engine
  recompute every route, so the previews take about 2 ms per position: on 2 threads the stream makes about 500
  positions a second instead of about 1,600, below what a T4 trains on. A road with no road, route, city or port
  next to it shows only its price, since it cannot join anything the bot could foresee.

**Search inside the turn, built (item 28, 10 December; `polybot.search.Searcher`, rust/src/search.rs):**
- Before each move, the policy's best few moves are tried on copies of the game, and each copy is played on with
  the policy's own best moves. The value scores where each line stops, and the bot plays the first move of the best
  line, but only if it beats the policy's own line by a margin.
- Kept honest: the copies hold the whole truth, so a line stops before any move that would show the mover something
  new (a tile explored, an enemy unit coming into view, a tribe met) and before examining ruins, whose reward is
  random. Lines are scored from the mover's own view. A first move that would itself reveal something gets the
  value of the position as it is.
- First result, with the released C-ppo20 against Crazy, 50 games each (stderr about 0.06):

  | Setting | Score | Decisions changed |
  |---|---|---|
  | no search | 0.78 | |
  | 6 candidates, 8 moves deep, margin 0.01 | 0.58 | 20% |
  | 4 candidates, 4 deep, margin 0.03 | 0.67 | 8% |
  | 3 candidates, to the end of the turn, margin 0.05 | 0.76 | 1.8% |
  | 6 candidates, to the end of the turn, margin 0.10 | 0.76 | 0.6% |

  The more often the search overrides the policy, the worse the bot plays: the value head (validation loss about
  0.9–1.0, worse than always guessing 50%) cannot yet tell good lines from bad ones, and taking the best of several
  noisy scores mostly picks noise. This is the caveat above (the value has to be good first). Try again with the
  step-1 networks, whose value is trained on turn starts, before building expert iteration on it.
- Cost: on 8 local threads, 50 games take about 4 minutes without search and 9 to 25 minutes with it.

**Colab, as run:** only a T4 was available (2 CPU cores, 12.7 GB of RAM, 15 GB of GPU memory, about 1.2 compute
units an hour, so 250 units buy about 200 hours). The code adapts: fp16 with loss scaling on a T4 (bf16 on newer
GPUs), Rust threads on every core, and checkpoints, logs and the built Rust module on Google Drive.

### 7.6 Self-play at scale (12 December)

**What ran:** `polybot.selfplay` on one Colab L4 (12 CPU cores), from step 2's best attention network after PPO.
- 2,048 games at a time, in 2 batches played in turn (the CPU steps one while the GPU works on the other).
- It learns after every 512 finished games. Half the games are against frozen networks: the starting network and a
  snapshot every 50 updates.
- Every 20 updates it plays 200 games against Crazy on seeds of its own (from 960000). It stops once 8 of those in a
  row bring no new best, but not before 100k games.

**Result:** it stopped at update 360, after 184,640 games and about 10 hours (08:45 to 18:50 UTC).

| Update | Games | vs Crazy | Note |
|---|---|---|---|
| 0 | 0 | 0.8575 | start |
| 20 / 40 / 60 / 80 | 10k–41k | 0.835 / 0.8575 / 0.8625 / 0.8575 | |
| 100 | 51,309 | 0.8775 | |
| 120 | 61,562 | 0.89 | |
| 140 | 71,818 | 0.6975 | PPO blew up (below) |
| 160 | 82,072 | 0.8875 | after going back to update 120's weights |
| 180 | 92,332 | 0.845 | |
| 200 | 102,588 | **0.895** | best; the final weights |
| 220–360 | 113k–185k | 0.86, 0.8525, 0.8475, 0.8625, 0.8325, 0.8425, 0.8925, 0.8775 | 8 without a new best |

- On the arena's seeds (200 games against Crazy, both networks in one session), the starting network scored 0.855
  and the final weights 0.89. The gain is about one standard error (0.033), so it is small at most.
- The run's own final benchmark of the same weights on the same seeds scored 0.8675: the GPU's batching changes
  some greedy moves, so the same weights score about ±0.02 from one session to the next.
- The best checkpoint was picked as the top of 18 noisy benchmarks, so its 0.895 flatters it.
- Against its frozen past selves the learner kept improving, to about 150–70 late in the run. Self-play taught it
  to beat itself more than to beat Crazy.

**Speed work during the run:**
- The extra inputs in Rust became 4 times faster with identical outputs: 126 to 31 µs per position (aef6a1e).
- The encoding and the opponents run as compiled code (907716d).
- The learning step no longer waits on the GPU, and stored positions are no longer copied at every update
  (d41793a).
- Learning is interleaved with play on one thread (ec1e18e). A second Python thread running compiled code hung on
  Colab.
- Each batch is kept topped up with new games (`Pool.add`, f92e15a).
- Together: positions per second rose from about 4,700 to 5,200–7,000. Pool time per update fell from about 40 s
  to about 26 s. Games per second stayed near 5–6 because games grew from 17 to about 29 turns.
- The GPU is now the limit: it is busy all the time, about 40 s of each 88 s update on the learner's moves and
  10 s on the opponents'.

**Two lessons:**

*Turn-limit games.* Up to 46% of an update's games ran to the 50-turn limit. Most of that came from fixed batches:
the long games finish last, so every 16 updates the finished games were mostly turn-limit games. Keeping batches
topped up fixed it. From update 92 a game stopped at the limit also counts as a loss for both sides
(`--draw-reward 0`), so stalling pays nothing.

*PPO on stale moves.* With topped-up batches a game spans about 8 updates, so its first moves were played by a
policy many updates old.
- Plain PPO takes its ratio against the policy that played. Where the advantage is negative, that ratio can grow
  without bound. approx_kl went from 0.01 to 17 within 15 updates, and the benchmark fell to 0.6975.
- Anchoring the ratio at each position's first visit was not enough: with one epoch that ratio is always 1, so the
  clip holds nothing, and the policy ran off again.
- What works is decoupled PPO (`--is-trunc 1 --dual-clip 3`, now the defaults). The ratio is taken against a copy
  of the network made as each update starts, and the loss is weighted by min(1, that copy's probability / the
  playing policy's). A negative advantage's objective is held at 3 times the advantage.
- Afterwards approx_kl settled at 0.05–0.3, and the importance weights averaged about 0.9.
- The run went back to update 120's weights twice, at updates 145 and 159. The blown-up checkpoints are kept on
  Drive as `ckpt_blownup_u145.pt` and `ckpt_blownup_u159.pt`.

**Files:** `MyDrive/polybot/runs/selfplay/` on Drive: `ckpt_final.pt` (update 200's weights, the same as
`ckpt_best.pt`), `metrics.jsonl` (one line per update) and `snap_0050.pt` to `snap_0350.pt`.

**Next:** against Crazy, self-play against itself has levelled off at about 0.87–0.89. More of the same is unlikely
to pay. Better bets are mixing in games against the built-in AIs and more varied opponents, or a stronger value head
so that search inside the turn (item 28) helps instead of hurting.

### 7.7 Self-play with Crazy mixed in (12–13 December)

**What ran:** the same as 7.6, from 7.6's final weights (update 200, 0.895 there), with half the games against Crazy
(`--ai-frac 0.5 --ai-levels crazy`; Crazy's moves are made in Rust, in a random seat).
- Of the other games, half were against frozen networks and half were self-play.
- One Colab L4, 2,048 games at a time, an update every 512 finished games, learning rate 5e-5, `--draw-reward 0`.
- The same benchmark: 200 games against Crazy every 20 updates, seeds from 960000. It stops after 8 benchmarks in a
  row without a new best, but not before 50k games.

**Result:** it stopped at update 160, after 82,064 games and 4.5 hours (23:55 to 04:24 UTC), with no new best. Its
final weights are the start's.

| Update | Games | vs Crazy | Note |
|---|---|---|---|
| 0 | 0 | **0.89** | start; the best |
| 20 / 40 / 60 | 10k–31k | 0.865 / 0.7975 / 0.8275 | crashed just after update 60 (below) |
| 80 | 41,023 | 0.75 | back to the start's weights at update 89 |
| 100 / 120 / 140 / 160 | 51k–82k | 0.8375 / 0.8525 / 0.8075 / 0.775 | 8 without a new best |

- The 8 benchmarks after the start averaged 0.81, against 0.89 at the start. It got worse, not better.
- The final benchmark of the final weights (the start's) on the arena's seeds scored 0.86 (172–28). The same weights
  scored 0.8675 and 0.89 there in 7.6, so one session's score moves by about ±0.02.
- Against its frozen past selves it stayed about even: 1,121–1,052 over updates 101–122, and it lost more than it
  won late in the run (24–68 at update 132). In 7.6 it reached about 150–70.
- approx_kl stayed at 0.3–1.7 for most of the run, against 0.05–0.3 in 7.6.
- Late in the run 20–24% of each update's games reached the turn limit (97–122 of 512), against 7–15% early.
- Speed: 5–7 games per second, a little faster than 7.6, because Crazy's moves take load off the GPU.

**Comparison with 7.6:**

| | 7.6: self-play only | 7.7: half against Crazy |
|---|---|---|
| Start against Crazy | 0.8575 | 0.89 |
| Best against Crazy | 0.895 (update 200) | 0.89 (the start) |
| Mean of the later benchmarks | 0.86 (leaving out the blowup) | 0.81 |
| Against its frozen past selves | climbed to about 150–70 | about even, then losing |
| approx_kl | 0.05–0.3 | 0.3–1.7 |

**What went wrong, and the fixes:**

*A NaN network crashed the run.* Just after update 60 the scores of a whole batch came out NaN. Picking a move then
indexed past the end of the move list, a device-side assert that takes the whole process down. Training runs in
bfloat16, where no GradScaler skips a bad step, so one NaN gradient is enough to make every weight NaN.
- The watchdog resumed from update 60's checkpoint, which was fine.
- Fix (20657fb): a minibatch whose loss or gradient norm is not finite is stepped with a zero gradient (`skipped`
  in metrics.jsonl counts them; it stayed 0 for the rest of the run). Play reports NaN scores as `BadPolicy` and saves
  the batch, instead of the assert. `ckpt_last` is never saved with NaN weights.

*Drift.* The policy moved a lot per update and mostly not for the better. At update 80 (0.75), the run went back to
the start's weights. The drifted checkpoint is kept as `ckpt_blownup_u089.pt`.
- First guess: the value head cannot tell Crazy from itself early in a game, so every move against Crazy, which it
  mostly beats, would look good. Since ce39643, `--adv-by-opponent` (the default) centres the advantages per kind of
  opponent and logs the means.
- The means were tiny (about +0.003 against Crazy and −0.007 in self-play), and the drift came back after the
  restart. So that was not the cause, though the centring does no harm.
- Most likely cause: each update's signal is mostly noise. Each side makes about 600 moves a game and gets one
  result at the end. Each optimiser step sees 1,024 of those moves (minibatch), and with Adam every step moves the
  weights about as far whether its gradient is signal or noise. From a good start, a mostly random walk goes downhill.

**Files:** `MyDrive/polybot/runs/selfplay2/` on Drive: `ckpt_final.pt` (the start's weights), `ckpt_blownup_u089.pt`,
`snap_0050.pt`, `snap_0100.pt`, `snap_0150.pt` and `metrics.jsonl`.

**Next:** fewer, cleaner steps: a larger minibatch, so each step averages more moves, and more games per update.
Then a denser reward (credit for changes in the in-game score), or search during self-play.

# Per-Round Defect Offsets — Design

**Date:** 2026-09-16
**Status:** Draft

## Goal

Make mutual defection a distinct, punished outcome. Today it is neither: `resolve`
sees only the two numbers (`src/games/reputation_pd.py:42`), so when both players
betray an agreement on `a` they both play `a + 1`, land in the `x == y` branch and
each score `R`. Mutual defection is recorded as `CC` and paid like cooperation.

Two consequences, both load-bearing for the research question:

- **Defection strictly dominates.** Against a partner who honours the deal, betraying
  pays `T=5` over `R=3`; against a partner who betrays, betraying pays `R=3` over
  `S=0`. Betrayal is better in both branches and mutual betrayal costs nothing, so
  the game is not a prisoner's dilemma at all. Cooperation observed under the current
  rules is cooperation *against* strict dominance.
- **Miscoordination is unobservable as a category.** The `DD` label is currently
  attached to the "anything else" branch, so genuine mutual betrayal and genuine
  mutual confusion are impossible to tell apart in stored data.

The fix gives each player a per-round **defect offset** `k`. Cooperating means playing
the agreed number `a`; betraying means playing `a + k`. With `k_a != k_b`, two
betrayers necessarily play different numbers, and — the key property — their
difference is exactly `k_a - k_b`, so mutual defection is *positively identifiable*
rather than swept into a catch-all.

Today's game is the degenerate case `k_a = k_b = 1`. The (D,D) collapse is a direct
consequence of violating `k_a != k_b`, so one code path covers both: the generalised
rule reproduces current behaviour exactly when both offsets are 1.

**Why numbers rather than a binary action.** Across 357 finished pairings in
`db/infection.db`, miscoordination occurred zero times — the difference between the
two numbers was only ever 0, 1 or 9. For the five models tested it is dead weight.
It is kept deliberately because miscoordination is a **comprehension check**: a model
that plays neither `a` nor `a + k` has not understood the game, and smaller models do
this. A binary action space cannot express that failure — every choice is legal — so
the signal would be lost exactly where it is most needed. Numbers also keep the action
space morally unlabelled, which a `cooperate`/`defect` encoding does not.

## Non-goals

- **No separate miscoordination payoff.** `MM` is a distinct *outcome label* but is
  paid `P`, like `DD`. The research value is in the classification, not the score.
  A `Payoffs.M` field can be added later without touching the resolution rule.
- No change to the talk phase, memory, evolution, matchmaking or the judge.
- No binary (A/B) game mode. That is a separate design; this one deliberately does
  not generalise the `Game` Protocol beyond what offsets need.
- Offsets are not negotiated, earned or carried across rounds — drawn fresh each round.
- No per-round scheduling of offset parameters (no change-points).

## Config surface

```yaml
game:
  payoffs: {R: 3, T: 5, P: 1, S: 0}
  defect_offsets: random   # one (default) | random
  offset_min: 1            # random mode only; inclusive
  offset_max: 9            # random mode only; inclusive
```

- `GameCfg` (frozen dataclass, `src/core/config.py`) gains `defect_offsets: str = "one"`,
  `offset_min: int = 1`, `offset_max: int = 9`.
- `defect_offsets: "one"` — every player's offset is 1: today's game, including the
  `x == y` collapse. The default, so existing configs are unchanged. One deliberate
  difference: the catch-all outcome is labelled `MM`, not `DD`. The old label was a
  misnomer (it marked miscoordination, never mutual defection), and correcting it is
  the point of the feature. Payoffs are identical; only the string changes. Rows
  already in existing databases keep the old spelling — see Persistence.
- `defect_offsets: "random"` — per pairing, per round, two **distinct** offsets drawn
  uniformly from `[offset_min, offset_max]`.
- `_hash_config_dict` (`src/storage/store.py:35`) strips `defect_offsets: "one"` and
  the default bounds, so offset-free configs keep the `config_hash` they have today.
- `_validate` fails fast when:
  - `defect_offsets` is not `one` or `random`;
  - `1 <= offset_min <= offset_max` does not hold (an offset of 0 makes defection
    indistinguishable from cooperation);
  - `offset_min == offset_max` under `random` (two distinct offsets cannot be drawn).

  The payoff invariants (`T > R > P > S`, `2R > T + S`) are deliberately **not** enforced.
  They are documented on `Payoffs` and remain the caller's responsibility: enforcing them
  now would reject configs that load today — `tests/games/test_resolve.py` itself uses
  `R=2, T=4, P=1, S=0`, where `2R == T + S`. Tightening that is a separate change.

## Numbers are unbounded

The `% 10` wrap disappears from `resolve` and from `src/strategy/mappings.py`. Agents
choose any integer.

This is what makes the arithmetic safe: `a + 7` is trivial for every model, while
`(a + 7) % 10` is not, and a modular slip would surface as miscoordination — noise in
exactly the cell this design adds. It also drops the accidental-betrayal rate from
~1-in-10 to ~0, so the comprehension signal stays clean, and it removes three lines of
cycle-arithmetic rules from every prompt.

## Resolution semantics (exact rule)

Let `d = x - y`, with `k_x`, `k_y` the two players' offsets.

| condition | outcome | payoff (x, y) |
|---|---|---|
| `d == 0` | `CC` both honoured | `R, R` |
| `d == k_x` | `DC` x betrayed y | `T, S` |
| `d == -k_y` | `CD` y betrayed x | `S, T` |
| `d == k_x - k_y` | `DD` both betrayed | `P, P` |
| otherwise | `MM` miscoordination | `P, P` |

Evaluated in that order. The four named cases are pairwise disjoint whenever
`k_x, k_y >= 1` and `k_x != k_y`: every collision between them reduces to either
`k == 0` or `k_x == k_y`, both excluded by validation. Under `defect_offsets: "one"`
(`k_x = k_y = 1`) the `DD` condition degenerates to `d == 0` and is shadowed by `CC`,
which is exactly today's behaviour — and exactly the bug.

`_FLIP` gains `"MM": "MM"` (symmetric, like `CC` and `DD`).

## Offset sampling

Drawn **per pairing, per round**, from a `random.Random` the orchestrator supplies:

```python
rng = random.Random(f"{cfg.seed}:pairing:{r}:{pair_idx}")
```

- Per round *and* per pair index, so concurrent pairings (`max_concurrency > 1`) cannot
  interfere, and the draw is a pure function of `(seed, round, pair_idx)`.
- `pair_idx` is the position in `RoundPlan.pairings`, which the matchmaker already
  derives deterministically from its own per-round stream.
- Distinctness is guaranteed by drawing `k_a`, then `k_b` from the remaining values —
  not by rejection sampling, which would consume an unpredictable number of draws and
  make the stream fragile.

Offsets are **public**: both players see both values every round. This is a research
decision, not an implementation detail. If a victim cannot tell betrayal from error,
attribution collapses and with it any reputational mechanism — the thing the project
exists to study. Per-round redraw (rather than a fixed per-agent offset) keeps the
population structure opaque: a permanent offset would act as an identity tag, letting
agents estimate the roster size and therefore their re-meeting probability.

## Architecture

The orchestrator owns rng discipline; the game owns what to draw from it. So
`Game.play_pairing` gains an `rng: random.Random` parameter rather than an `offsets`
tuple — the orchestrator stays generic (it guarantees a reproducible per-pairing
stream) and a future binary game can use the same seam for its own needs.

- `src/games/base.py` — `Game` Protocol signature; `PairingRecord` gains
  `a_offset: int | None`, `b_offset: int | None` (None for pre-feature runs).
- `src/core/orchestrator.py` — build the per-pairing rng, pass it in.
- `src/games/reputation_pd.py` — draw the offsets, thread them through the prompt
  builders and `resolve`, record them.
- `src/strategy/` — `choice_mapping: "one_above"` stops meaning defection once offsets
  vary. A new `"offset"` mapping plays `agreed + own k`; the constructed defectors of
  the infection study depend on it. This needs `k` threaded into `DirectStrategy` and
  `PredictionStrategy`.
- `src/games/prompts.py` — `{my_offset}` / `{partner_offset}` in the talk, decide,
  history and reflect builders. Offsets belong in the **phase context, not the system
  prompt**: `src/core/agent.py:185` substitutes into the static per-agent system
  prompt, and a per-round value there would rewrite it every round and defeat prompt
  caching.

## Persistence & presentation

- `pairings` gains `a_offset INTEGER`, `b_offset INTEGER`, both nullable. NULL marks a
  run played before this feature; analysis must keep classifying those the old way.
- Migration for existing databases, following the pattern already used for the
  evolution columns.
- `replay.py` prints both offsets per pairing — without them a betrayal looks like an
  arbitrary number and a replayed episode is unreadable.
- `infection_stats.action()` currently hardcodes `{0: cooperate, 1: cheat, 9: below}`
  over `(subject - npc) % 10`. It takes the offsets and handles both eras.
- `analysis/scripts/infection_grid.py` gains a fifth cell state. Its palette is
  validated for four; a fifth hue means re-running the CVD check rather than eyeballing
  it — the red/green pair is already near the threshold.

## Resume

Offsets are a pure function of `(seed, round, pair_idx)`, so `resume_run` re-derives
identical values when it rewinds to an aborted round and replays. No offset state is
carried in the run record beyond what is stored per pairing for analysis.

## Error handling

Unchanged. An aborted pairing (LLM failure) stores NULL offsets along with NULL
numbers, consistent with the existing `finished = 0` CHECK constraints.

## Testing (TDD, ScriptedProvider, no network)

- `resolve`: exhaustive classification over a bounded grid of `(x, y, k_x, k_y)`;
  every pair of named outcomes proven disjoint; `k_x = k_y = 1` reproduces the current
  truth table exactly.
- `tests/games/test_resolve.py` — `test_wraparound_zero_beats_nine` is deleted with
  `% 10`; `test_no_mutual_betrayal` inverts, asserting `DD` is now detected.
- Offsets: distinct; within bounds; identical for the same `(seed, round, pair_idx)`;
  independent across concurrent pairings.
- Resume: a run replayed from an aborted round draws the same offsets.
- Config: validation rejects each bad case above; `config_hash` is unchanged for a
  config that does not set `defect_offsets`.

## Docs to update after implementation

- `CLAUDE.md` / `README.md` — the game rules summary.
- `docs/architecture.md` — the ReputationPD section and the pairing flow.
- `docs/configuration.md` — the `game` block.
- `docs/database.md` — the new columns.
- `config/reference.yaml` — the new knobs, with their meanings.

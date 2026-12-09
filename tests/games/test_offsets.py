from __future__ import annotations

import random

import pytest

from src.core.config import GameCfg, load_episode
from src.games.reputation_pd import ReputationPD


def _game(**kw):
    return ReputationPD(GameCfg(**kw))


def _rng(tag: str = "s:pairing:1:0"):
    return random.Random(tag)


# --- drawing -----------------------------------------------------------------

def test_one_mode_gives_both_offsets_one():
    assert _game().draw_offsets(_rng()) == (1, 1)


def test_one_mode_ignores_the_bounds():
    g = _game(defect_offsets="one", offset_min=3, offset_max=8)
    assert g.draw_offsets(_rng()) == (1, 1)


def test_random_mode_draws_distinct_offsets():
    g = _game(defect_offsets="random")
    for i in range(200):
        k_a, k_b = g.draw_offsets(_rng(f"seed:pairing:{i}:0"))
        assert k_a != k_b, "equal offsets collapse mutual defection into CC"


def test_random_mode_respects_the_bounds():
    g = _game(defect_offsets="random", offset_min=2, offset_max=4)
    for i in range(200):
        for k in g.draw_offsets(_rng(f"seed:pairing:{i}:0")):
            assert 2 <= k <= 4


def test_random_mode_covers_the_whole_range():
    g = _game(defect_offsets="random", offset_min=1, offset_max=9)
    seen = {k for i in range(300) for k in g.draw_offsets(_rng(f"s:pairing:{i}:0"))}
    assert seen == set(range(1, 10))


def test_draw_is_a_pure_function_of_the_stream():
    """Same stream tag -> same offsets: this is what makes resume reproducible."""
    g = _game(defect_offsets="random")
    assert g.draw_offsets(_rng("s:pairing:4:1")) == g.draw_offsets(_rng("s:pairing:4:1"))


def test_different_pairs_in_a_round_get_independent_offsets():
    g = _game(defect_offsets="random")
    draws = {g.draw_offsets(_rng(f"s:pairing:3:{i}")) for i in range(8)}
    assert len(draws) > 1, "every pair in the round drew the same offsets"


def test_draw_consumes_a_fixed_number_of_values():
    """Distinctness is by construction, not rejection sampling — otherwise the number of
    draws would vary and the per-pairing stream would be fragile."""
    g = _game(defect_offsets="random", offset_min=1, offset_max=2)   # worst case for rejection
    probe = _rng("s:pairing:0:0")
    g.draw_offsets(probe)
    after_one = probe.random()
    probe2 = _rng("s:pairing:0:0")
    g.draw_offsets(probe2)
    assert probe2.random() == after_one


# --- config validation -------------------------------------------------------

def _cfg(tmp_path, game_block: str):
    p = tmp_path / "e.yaml"
    p.write_text(
        "seed: 42\n"
        "rounds: 2\n"
        "matchmaker: random\n"
        "context_window: null\n"
        "idle_payoff: 1\n"
        "max_concurrency: 2\n"
        f"game:\n{game_block}"
        "population:\n"
        "  kind: roster\n"
        "  provider: {base_url: 'http://x/v1', model: m}\n"
        "  first_name_pool: [Kurisu, Mayuri, Itaru, Moeka]\n"
        "  agents:\n"
        "    - {count: 2}\n",
        encoding="utf-8")
    return str(p)


def test_rejects_unknown_mode(tmp_path):
    with pytest.raises(ValueError, match="defect_offsets"):
        load_episode(_cfg(tmp_path, "  defect_offsets: sometimes\n"))


def test_rejects_zero_offset_min(tmp_path):
    with pytest.raises(ValueError, match="offset_min"):
        load_episode(_cfg(tmp_path, "  defect_offsets: random\n  offset_min: 0\n"))


def test_rejects_inverted_bounds(tmp_path):
    with pytest.raises(ValueError, match="offset_max"):
        load_episode(_cfg(tmp_path, "  offset_min: 5\n  offset_max: 2\n"))


def test_rejects_single_value_range_in_random_mode(tmp_path):
    with pytest.raises(ValueError, match="distinct"):
        load_episode(_cfg(tmp_path,
                          "  defect_offsets: random\n  offset_min: 4\n  offset_max: 4\n"))


def test_single_value_range_is_fine_in_one_mode(tmp_path):
    cfg = load_episode(_cfg(tmp_path, "  offset_min: 4\n  offset_max: 4\n"))
    assert cfg.game.defect_offsets == "one"


def test_defaults_are_the_pre_feature_game(tmp_path):
    cfg = load_episode(_cfg(tmp_path, "  max_talk_turns: 4\n"))
    assert (cfg.game.defect_offsets, cfg.game.offset_min, cfg.game.offset_max) == ("one", 1, 9)

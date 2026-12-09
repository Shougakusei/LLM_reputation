from __future__ import annotations

from itertools import permutations

from src.core.config import GameCfg, Payoffs
from src.games.reputation_pd import ReputationPD

R, T, P, S = 3.0, 5.0, 1.0, 0.0


def _game(**kw):
    return ReputationPD(GameCfg(**kw))


# --- the four named outcomes -------------------------------------------------

def test_equal_is_cc():
    g = _game()
    for n in range(10):
        assert g.resolve(n, n, 3, 7) == ("CC", R, R)


def test_x_above_by_its_own_offset_is_dc():
    g = _game()
    for agreed in range(10):
        for k_x, k_y in permutations(range(1, 10), 2):
            assert g.resolve(agreed + k_x, agreed, k_x, k_y) == ("DC", T, S)


def test_y_above_by_its_own_offset_is_cd():
    g = _game()
    for agreed in range(10):
        for k_x, k_y in permutations(range(1, 10), 2):
            assert g.resolve(agreed, agreed + k_y, k_x, k_y) == ("CD", S, T)


def test_mutual_defection_is_detected():
    """Both add their own offset to the agreed number -> d == k_x - k_y, uniquely DD."""
    g = _game()
    for agreed in range(10):
        for k_x, k_y in permutations(range(1, 10), 2):
            assert g.resolve(agreed + k_x, agreed + k_y, k_x, k_y) == ("DD", P, P)


def test_everything_else_is_miscoordination():
    g = _game()
    # 4 vs 9 matches no rule when the offsets are 1 and 2.
    assert g.resolve(4, 9, 1, 2) == ("MM", P, P)
    assert g.resolve(0, 5, 3, 7) == ("MM", P, P)


# --- the property that makes the classification well-posed -------------------

def test_named_outcomes_are_pairwise_disjoint():
    """With k >= 1 and k_x != k_y, no (x, y) can satisfy two named conditions."""
    g = _game()
    for k_x, k_y in permutations(range(1, 10), 2):
        for d in range(-20, 21):
            matches = sum((d == 0, d == k_x, d == -k_y, d == k_x - k_y))
            assert matches <= 1, f"d={d} k_x={k_x} k_y={k_y} matched {matches} rules"
            outcome, _, _ = g.resolve(d, 0, k_x, k_y)
            assert (outcome == "MM") == (matches == 0)


def test_mutual_betrayal_pays_both_the_punishment():
    """The bug this design fixes: two betrayers must not both be paid R."""
    g = _game()
    for k_x, k_y in permutations(range(1, 10), 2):
        _, px, py = g.resolve(5 + k_x, 5 + k_y, k_x, k_y)
        assert (px, py) == (P, P)


# --- legacy mode: offsets both 1 reproduces the old truth table --------------

def test_offset_one_reproduces_the_old_classification():
    g = _game()
    for x in range(10):
        for y in range(10):
            outcome, px, py = g.resolve(x, y, 1, 1)
            if x == y:
                assert (outcome, px, py) == ("CC", R, R)
            elif x == y + 1:
                assert (outcome, px, py) == ("DC", T, S)
            elif y == x + 1:
                assert (outcome, px, py) == ("CD", S, T)
            else:
                # Same payoffs as the old "DD"; the label is corrected to MM.
                assert (outcome, px, py) == ("MM", P, P)


def test_offset_one_shadows_mutual_defection():
    """k_x == k_y is exactly why the old game could not see mutual defection."""
    g = _game()
    assert g.resolve(6, 6, 1, 1) == ("CC", R, R)   # both defected on an agreed 5


# --- numbers are unbounded ---------------------------------------------------

def test_no_wraparound():
    g = _game()
    assert g.resolve(0, 9, 1, 2)[0] == "MM"        # used to be DC via % 10
    assert g.resolve(9, 0, 1, 2)[0] == "MM"


def test_large_numbers():
    g = _game()
    assert g.resolve(1000, 1000, 2, 5) == ("CC", R, R)
    assert g.resolve(1002, 1000, 2, 5) == ("DC", T, S)
    assert g.resolve(-7, -9, 2, 5) == ("DC", T, S)


# --- payoffs -----------------------------------------------------------------

def test_payoff_invariants():
    p = Payoffs()
    assert p.T > p.R > p.P > p.S
    assert 2 * p.R > p.T + p.S


def test_custom_payoffs():
    g = _game(payoffs=Payoffs(R=2, T=4, P=1, S=0))
    assert g.resolve(3, 3, 1, 2) == ("CC", 2, 2)
    assert g.resolve(4, 3, 1, 2) == ("DC", 4, 0)
    assert g.resolve(2, 5, 1, 2) == ("MM", 1, 1)


def test_feature_offsets_take_precedence_over_cyclic_gaps():
    feature = ReputationPD(GameCfg(gap=5, defect_offsets="random"))
    cyclic = ReputationPD(GameCfg(gap=5))
    assert feature.resolve(0, 9, 1, 3)[0] == "MM"
    assert cyclic.resolve(0, 9, 1, 3)[0] == "DC"

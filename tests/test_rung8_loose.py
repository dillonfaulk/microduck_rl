"""Rung 8 Stage 2 supervisor pieces (scripts/rung8_loose.py): chase assignment hysteresis, transfers, the
independent oracle, and the proposed support spot."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import rung8_loose as rl  # noqa: E402


def test_assign_hold_flip_override_dwell():
    healthy = [True, True]
    # current chaser is cheapest: hold
    assert rl.assign(0, [0.5, 0.9], healthy, 10.0, 0.0)[2] == "hold"
    # other is cheaper but inside the margin: override (hysteresis keeps the chaser)
    new, raw, kind = rl.assign(0, [0.9, 0.9 - rl.MARGIN_M + 0.01], healthy, 10.0, 0.0)
    assert (new, raw, kind) == (0, 1, "override")
    # cheaper by more than the margin but inside the dwell window: override
    new, raw, kind = rl.assign(0, [1.5, 0.5], healthy, 10.0, 10.0 - rl.DWELL_S + 0.1)
    assert (new, kind) == (0, "override")
    # cheaper by more than the margin, dwell elapsed: flip
    new, raw, kind = rl.assign(0, [1.5, 0.5], healthy, 10.0, 10.0 - rl.DWELL_S)
    assert (new, kind) == (1, "flip")


def test_assign_transfer_and_health_gate():
    # chaser down: immediate transfer, regardless of the dwell window
    assert rl.assign(0, [0.1, 5.0], [False, True], 10.0, 9.99)[::2] == (1, "transfer")
    # a duck that is not healthy never gets the role, however cheap
    assert rl.assign(1, [0.01, 3.0], [False, True], 10.0, 0.0)[0] == 1
    assert rl.assign(1, [0.01, 3.0], [False, False], 10.0, 0.0) == (None, None, "none")


def test_oracle_pivot_detour_and_turn():
    ball = np.array([0.0, 0.0])
    lu = np.array([-0.5, 0.0])
    # facing the line-up point, straight path, already on the kick heading: walk time only
    t0 = rl.oracle_time((-1.5, 0.0, 0.0), lu, 0.0, ball)
    assert abs(t0 - 1.0 / rl.OR_WALK_V) < 1e-6
    # facing away (> 60 deg): adds a pivot at the measured rate
    t1 = rl.oracle_time((-1.5, 0.0, math.pi), lu, 0.0, ball)
    assert abs(t1 - t0 - math.pi / rl.OR_PIVOT_W) < 1e-6
    # line-up point behind the ball from this side: the path detours around the ball, so it is longer
    t2 = rl.oracle_time((1.0, 0.0, math.pi), lu, 0.0, ball)
    assert t2 > 1.5 / rl.OR_WALK_V


def test_oracle_is_not_the_cost():
    """Two ducks the cost ranks one way and the oracle the other: the oracle must be able to disagree."""
    ball = np.array([0.0, 0.0])
    lu = np.array([-0.5, 0.0])
    a = (0.45, 0.0, math.pi)       # close to the ball but on the wrong side of it (needs the detour)
    b = (-1.0, 0.0, 0.0)           # farther, but already behind the ball on the kick line
    assert rl.chase_cost(a, ball) < rl.chase_cost(b, ball)
    assert rl.oracle_time(a, lu, 0.0, ball) > rl.oracle_time(b, lu, 0.0, ball)


def test_support_spot_on_own_bearing_and_hysteresis():
    ball = np.array([0.0, 0.0])
    S = rl.support_spot(np.array([-0.6, 0.0]), ball, np.array([0.0, 2.0]))
    assert np.allclose(S, [0.0, rl.SUPPORT_R])
    # a small change keeps the previous spot; a big one moves it
    S2 = rl.support_spot(np.array([-0.6, 0.0]), ball, np.array([0.1, 2.0]), prev=S)
    assert np.allclose(S2, S)
    S3 = rl.support_spot(np.array([-0.6, 0.0]), ball, np.array([2.0, 0.0]), prev=S)
    assert np.allclose(S3, [rl.SUPPORT_R, 0.0])


def test_support_spot_stays_inside_and_clear_of_chaser():
    ball = np.array([1.2, 0.0])
    S = rl.support_spot(np.array([0.0, 0.0]), ball, np.array([1.9, 0.0]))    # own bearing points out of the field
    assert abs(S[0]) <= rl.INSIDE and abs(S[1]) <= rl.INSIDE
    assert abs(np.linalg.norm(S - ball) - rl.SUPPORT_R) < 1e-9
    ball = np.array([0.0, 0.0])
    chaser = np.array([0.0, 0.9])                                             # standing on the own-bearing spot
    S = rl.support_spot(chaser, ball, np.array([0.0, 2.0]))
    assert np.linalg.norm(S - chaser) > rl.CHASER_KEEP + 0.1

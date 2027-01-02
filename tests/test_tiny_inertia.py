"""A very small but physically valid inertia reaches the robot unchanged.

Until 2026-12-31 the parser zeroed every entry of the spatial inertia of
magnitude 1e-10 or less, in SI units and whatever the size of the link. Every
comparison here is relative to the link's own scale: an absolute tolerance
cannot see a 1 mg link.
"""
import contextlib
import io
import os

import numpy as np
import pytest

from URDFParser import URDFParser

TINY = os.path.join(os.path.dirname(__file__), "fixtures", "tiny_inertial_arm.urdf")


def _inertia(link):
    with contextlib.redirect_stdout(io.StringIO()):
        robot = URDFParser().parse(TINY, floating_base=False)
    return np.asarray(robot.get_link_by_name(link).get_spatial_inertia(), dtype=float)


def _skew(c):
    return np.array([[0, -c[2], c[1]], [c[2], 0, -c[0]], [-c[1], c[0], 0]])


def _spatial(mass, c, tensor):
    cx = _skew(c)
    return np.block([[np.asarray(tensor) + mass * cx @ cx.T, mass * cx], [mass * cx.T, mass * np.eye(3)]])


def _assert_same(S, expected):
    """Equal to 1e-12 of the link's own tensor, first moment scale and mass
    (the first moment never exceeds sqrt(mass * largest tensor entry))."""
    tensor, mass = np.abs(expected[:3, :3]).max(), expected[3, 3]
    np.testing.assert_allclose(S[:3, :3], expected[:3, :3], rtol=0, atol=1e-12 * tensor)
    np.testing.assert_allclose(S[:3, 3:], expected[:3, 3:], rtol=0, atol=1e-12 * np.sqrt(mass * tensor))
    np.testing.assert_allclose(S[3:, :3], S[:3, 3:].T, rtol=0, atol=0)
    np.testing.assert_allclose(S[3:, 3:], expected[3:, 3:], rtol=0, atol=1e-12 * mass)


def test_tiny_moving_link_keeps_the_values_in_the_file():
    c = np.array([5e-5, -2e-5, 3e-5])
    tensor = np.array([[2e-12, 3e-13, -2e-13], [3e-13, 3e-12, 1e-13], [-2e-13, 1e-13, 4e-12]])
    S = _inertia("bead")
    _assert_same(S, _spatial(1e-6, c, tensor))
    # still a possible body: positive principal moments about the centre of
    # mass that satisfy the triangle inequality
    cx = S[:3, 3:] / S[3, 3]
    principal = np.linalg.eigvalsh(S[:3, :3] - S[3, 3] * cx @ cx.T)
    assert principal[0] > 0 and principal[0] + principal[1] >= principal[2]


def test_tiny_link_behind_a_fixed_joint_is_folded_in_full():
    finger = _spatial(1e-4, [0, 0, 0.002], np.diag([1e-9, 1e-9, 5e-10]))
    fingertip = _spatial(1e-6, [0, 0, 0.004], 2e-12 * np.eye(3))
    _assert_same(_inertia("finger"), finger + fingertip)


def test_every_tiny_link_matches_pinocchio():
    pin = pytest.importorskip("pinocchio")
    model = pin.buildModelFromUrdf(TINY)
    for joint, link in (("elbow", "forearm"), ("knuckle", "finger"), ("bead-pivot", "bead")):
        P = model.inertias[model.getJointId(joint)].matrix()      # linear first
        _assert_same(_inertia(link), np.block([[P[3:, 3:], P[3:, :3]], [P[:3, 3:], P[:3, :3]]]))


def test_rounding_noise_of_a_quarter_turn_stays_rounding_noise():
    """What the removed cutoff was there for. The rotated diagonal tensor may
    carry off-diagonal noise, but only at the rounding error of its own scale."""
    S = _inertia("forearm")
    _assert_same(S, _spatial(0.5, [0, 0, 0.1], np.diag([0.001, 0.0025, 0.002])))
    noise = S[:3, :3] - np.diag(np.diag(S[:3, :3]))
    assert np.abs(noise).max() <= 4 * np.finfo(float).eps * np.abs(S[:3, :3]).max()
    assert not np.signbit(S[S == 0]).any()      # zeros print as 0.0, never -0.0

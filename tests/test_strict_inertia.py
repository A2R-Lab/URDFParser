"""strict_inertial refuses an impossible <inertial> and accepts a small one.

Until 2026-12-31 the check also called a tensor "zero" when every entry was
below 1e-8 in SI units, so strict mode refused a valid 1 mg link.
"""
import contextlib
import io
import os
import warnings

import pytest

from URDFParser import URDFParser
from URDFParser.URDFParser import URDFParseError

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")
TINY = os.path.join(FIXTURES, "tiny_inertial_arm.urdf")
ARM = """<?xml version="1.0"?>
<robot name="arm">
  <link name="base"/>
  <link name="link1">
    <inertial>
      <origin xyz="0.01 0.02 0.03" rpy="0 0 0"/>
      <mass value="{mass}"/>
      <inertia ixx="{ixx}" ixy="{ixy}" ixz="0" iyy="{iyy}" iyz="0" izz="{izz}"/>
    </inertial>
  </link>
  <joint name="joint_1" type="revolute">
    <parent link="base"/>
    <child link="link1"/>
    <origin xyz="0 0 0.2" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3" upper="3" effort="100" velocity="10"/>
  </joint>
</robot>
"""
GOOD = dict(mass="1e-6", ixx="2e-12", ixy="3e-13", iyy="3e-12", izz="4e-12")


def _parse(path, **options):
    with contextlib.redirect_stdout(io.StringIO()):
        return URDFParser().parse(path, floating_base=False, **options)


def _arm(folder, **changed):
    path = folder / "arm.urdf"
    path.write_text(ARM.format(**{**GOOD, **changed}))
    return str(path)


def test_the_tiny_fixture_passes_strict_mode_and_is_not_called_degenerate():
    assert _parse(TINY, strict_inertial=True) is not None
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        assert _parse(TINY) is not None
    assert not [w for w in seen if "degenerate" in str(w.message)]


def test_strict_mode_accepts_a_one_milligram_link(tmp_path):
    assert _parse(_arm(tmp_path), strict_inertial=True) is not None


@pytest.mark.parametrize("changed", [
    dict(mass="0"),
    dict(mass="-1e-6"),
    dict(ixx="0", ixy="0", iyy="0", izz="0"),                   # zero tensor
    dict(ixy="0", izz="0"),                                      # singular
    dict(ixy="0", izz="-4e-12"),                                 # indefinite
    dict(ixy="5e-12"),                                           # off-diagonal breaks positive definiteness
    dict(mass="nan"), dict(mass="inf"), dict(ixx="nan"), dict(izz="inf"),
], ids=["zero-mass", "negative-mass", "zero-tensor", "singular", "indefinite", "off-diagonal", "nan-mass", "inf-mass", "nan-tensor", "inf-tensor"])
def test_strict_mode_refuses_an_impossible_inertial(tmp_path, changed):
    path = _arm(tmp_path, **changed)
    with pytest.raises(URDFParseError, match="link1"):
        _parse(path, strict_inertial=True)
    with pytest.warns(UserWarning, match="link1"):               # the default still parses, with a warning
        _parse(path)

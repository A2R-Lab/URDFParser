"""A model that is not one tree of declared links names the element at fault."""
import contextlib
import io
import warnings

import pytest

from URDFParser import URDFParseError, URDFParser

INERTIAL = ('<inertial><mass value="1"/><inertia ixx="1" ixy="0" ixz="0" iyy="1" '
            'iyz="0" izz="1"/></inertial>')


def link(name):
    return f'<link name="{name}">{INERTIAL}</link>'


def joint(name, parent, child, jtype="revolute", axis='<axis xyz="0 0 1"/>'):
    return (f'<joint name="{name}" type="{jtype}"><parent link="{parent}"/>'
            f'<child link="{child}"/>{axis}</joint>')


def parse(tmp_path, *elements, **options):
    path = tmp_path / "m.urdf"
    path.write_text('<robot name="r">' + "".join(elements) + "</robot>")
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return URDFParser().parse(path, **options)


ARM = (link("base"), link("l1"), link("l2"), joint("j1", "base", "l1"))


def refused(tmp_path, message, *elements, **options):
    with pytest.raises(URDFParseError) as error:
        parse(tmp_path, *elements, **options)
    assert "m.urdf" in str(error.value) and message in str(error.value)


def test_the_intact_arm_loads(tmp_path):
    assert parse(tmp_path, *ARM, joint("j2", "l1", "l2")).get_num_vel() == 2


@pytest.mark.parametrize("parent, child, message", [
    ("l_1", "l2", "joint 'j2' names the parent link 'l_1', which the file does not declare"),
    ("l1", "l_2", "joint 'j2' names the child link 'l_2', which the file does not declare"),
])
def test_undefined_link(tmp_path, parent, child, message):
    refused(tmp_path, message, *ARM, joint("j2", parent, child))


@pytest.mark.parametrize("missing", ["parent", "child"])
def test_joint_without_parent_or_child(tmp_path, missing):
    whole = joint("j2", "l1", "l2")
    broken = whole.replace(f'<{missing} link="{"l1" if missing == "parent" else "l2"}"/>', "")
    assert broken != whole
    refused(tmp_path, f"joint 'j2' has no <{missing} link=\"...\"/>", *ARM, broken)


def test_duplicate_link_name(tmp_path):
    refused(tmp_path, "link name 'l2' is declared 2 times",
            *ARM, joint("j2", "l1", "l2"), link("l2"))


def test_link_with_two_parents(tmp_path):
    refused(tmp_path, "link 'l2' is the child of joint 'j2' and of joint 'j3'",
            *ARM, joint("j2", "l1", "l2"), joint("j3", "base", "l2"))


def test_closed_loop(tmp_path):
    refused(tmp_path, "joints 'j1', 'j2' form a closed loop through link 'l1'", link("base"),
            link("l1"), link("l2"), joint("j1", "l2", "l1"), joint("j2", "l1", "l2"))


def test_loop_below_a_link_is_named_without_the_links_that_hang_from_it(tmp_path):
    refused(tmp_path, "joints 'j2', 'j3' form a closed loop through link 'l2'",
            link("base"), link("l1"), link("l2"), link("l3"),
            joint("j1", "l2", "l1"), joint("j2", "l3", "l2"), joint("j3", "l2", "l3"))


def test_joint_from_a_link_to_itself(tmp_path):
    refused(tmp_path, "joints 'j2' form a closed loop through link 'l2'",
            *ARM, joint("j2", "l2", "l2"))


def test_two_roots(tmp_path):
    refused(tmp_path, "no joint has 'base', 'l2' as its child link", *ARM)


def test_long_list_of_roots_is_cut(tmp_path):
    refused(tmp_path, "no joint has 'k0', 'k1', 'k2', 'k3', 'k4', 'k5' and 3 more as its child",
            *(link(f"k{n}") for n in range(9)))


def test_joint_written_inside_a_link_leaves_its_child_as_a_second_root(tmp_path):
    nested = link("l1").replace("</link>", joint("j2", "l1", "l2") + "</link>")
    refused(tmp_path, "no joint has 'base', 'l2' as its child link",
            link("base"), nested, link("l2"), joint("j1", "base", "l1"))


def test_no_links(tmp_path):
    refused(tmp_path, "the robot declares no <link>")


@pytest.mark.parametrize("axis", ["", "<axis/>"])
@pytest.mark.parametrize("jtype", ["revolute", "continuous", "prismatic", "helical", "screw"])
def test_moving_joint_without_an_axis(tmp_path, jtype, axis):
    refused(tmp_path, f"joint 'j2' ({jtype}) has no <axis xyz=\"...\"/>; the URDF default "
            "of 1 0 0 is not applied, write the axis explicitly",
            *ARM, joint("j2", "l1", "l2", jtype, axis))


# A planar joint reads its normal from <axis>, so only a missing one is left to its default (+Z).
@pytest.mark.parametrize("jtype, axis", [("planar", "")] + [
    (jtype, axis) for jtype in ("fixed", "floating", "spherical", "translation") for axis in ("", "<axis/>")])
def test_joint_that_needs_no_axis_loads_without_one(tmp_path, jtype, axis):
    assert parse(tmp_path, *ARM, joint("j2", "l1", "l2", jtype, axis))

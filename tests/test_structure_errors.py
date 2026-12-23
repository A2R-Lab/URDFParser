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

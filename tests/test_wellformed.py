"""A model file that is not well-formed XML is refused, never repaired.

The XML reader behind the parser repairs broken files. Before the check, 227 of
the 791 edits of iiwa14 below that delete one tag, slash or quote or cut the
file gave an arm with 1 to 6 of its 7 joints and no error.
"""
import collections
import contextlib
import io
import re
import warnings
from pathlib import Path

import pytest
from bs4 import BeautifulSoup

from URDFParser import URDFParseError, URDFParser
from URDFParser.wellformed import check_complete, check_well_formed

from .xml_edits import broken_edits, is_well_formed

FIXTURES = Path(__file__).parent / "fixtures"
IIWA14 = (FIXTURES / "iiwa14.urdf").read_text()
PLACE = re.compile(r"m\.urdf' is not well-formed XML: line (\d+), column (\d+): \S")


def _parse(tmp_path, text):
    path = tmp_path / "m.urdf"
    path.write_text(text)
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return URDFParser().parse(path)


def _joints(robot):
    return [joint.get_name() for joint in robot.get_joints_ordered_by_id()]


def _with(extra):
    """iiwa14 with something put in front of its first joint, on line 46."""
    at = IIWA14.index("<joint")
    assert IIWA14[:at].count("\n") == 45
    return IIWA14[:at] + extra + IIWA14[at:]


def test_every_broken_edit_is_refused(tmp_path):
    counts, wrong = collections.Counter(), []
    for kind, position, text in broken_edits(IIWA14):
        counts[kind] += 1
        try:
            robot = _parse(tmp_path, text)
        except URDFParseError as error:
            place = PLACE.search(str(error))
            if not place or int(place[1]) > text.count("\n") + 1:
                wrong.append((kind, position, str(error)))
        else:
            wrong.append((kind, position, _joints(robot)))
    assert wrong == []
    assert counts == {"closing tag deleted": 82, "slash deleted": 158, "quote deleted": 352,
                      "file cut short": 199, "comment end deleted": 40}


@pytest.mark.parametrize("text, line, column, reason", [
    ("", 1, 1, "the file is empty"),
    ("<robot name='a'>\n  <link name='b'/>\n", 3, 1,
     "the file ends too early, inside the <robot> that starts on line 1"),
    ("<robot name='a'>\n  <link name='b'>\n</robot>", 3, 3,
     "mismatched tag, inside the <link> that starts on line 2"),
    ("<robot name='a'>\n  <link name='b' name='c'/></robot>", 2, 18, "duplicate attribute"),
    ("\n\n<?xml version='1.0'?><robot name='a'></link></robot>", 3, 40, "mismatched tag"),
    ("  <?xml version='1.0'?><robot name='a'></link></robot>", 1, 42, "mismatched tag"),
    ("<robot name='\u00e9'></link></robot>", 1, 19, "mismatched tag"),
])
def test_message_gives_place_and_reason(text, line, column, reason):
    with pytest.raises(URDFParseError) as error:
        check_well_formed(text, "dir/m.urdf")
    assert (f"URDF 'dir/m.urdf' is not well-formed XML: line {line}, column {column}: "
            f"{reason}") in str(error.value)
    assert error.value.__cause__ is not None


@pytest.mark.parametrize("text", [
    pytest.param(_with("<gazebo><sensor:camera name='rgb'/></gazebo>"), id="undeclared element prefix"),
    pytest.param(_with("<gazebo tool:convex='true'/>"), id="undeclared attribute prefix"),
    pytest.param("\n \n" + IIWA14, id="blank lines before the declaration"),
    pytest.param("\ufeff\n" + IIWA14, id="byte order mark before the declaration"),
    pytest.param(_with("<!-- a -- b --- c -->"), id="double hyphen in a comment"),
    pytest.param(_with("<!---- a -->"), id="double hyphen at the start of a comment"),
])
def test_accepted_deviations_lose_nothing(tmp_path, text):
    assert _joints(_parse(tmp_path, text)) == [f"iiwa_joint_{k}" for k in range(1, 8)]


def test_fixture_with_double_hyphens_still_loads():
    text = (FIXTURES / "skew_planar_arm.urdf").read_text()
    assert not is_well_formed(text)
    check_well_formed(text, "skew_planar_arm.urdf")


@pytest.mark.parametrize("extra", [
    pytest.param("<!-- shoulder ", id="comment never closed"),
    pytest.param("<!-- shoulder -- >", id="comment closed wrongly"),
    pytest.param("<!-- shoulder --->", id="comment ends in three hyphens"),
])
def test_comment_that_can_hide_elements_is_refused(tmp_path, extra):
    with pytest.raises(URDFParseError, match="the comment that starts on line 46 ends|'--' inside the comment that starts on line 46,"):
        _parse(tmp_path, _with(extra))


def test_well_formed_file_that_the_reader_cuts_is_refused(tmp_path):
    """libxml2 stops at a name of more than 50000 characters: 3 of the 7 joints
    arrived and the arm was accepted."""
    text = _before_the_fifth_joint("<" + "n" * 60000 + "/>")
    assert is_well_formed(text)
    with pytest.raises(URDFParseError, match="was not read as it is written, from the <nnn"):
        _parse(tmp_path, text)


def test_root_written_with_a_declared_prefix_loads(tmp_path):
    text = IIWA14.replace("<robot ", '<u:robot xmlns:u="http://u" ').replace("</robot>", "</u:robot>")
    assert is_well_formed(text)
    assert _joints(_parse(tmp_path, text)) == _joints(_parse(tmp_path, IIWA14))


def _before_the_fifth_joint(extra):
    fifth = [m.start() for m in re.finditer("<joint", IIWA14)][4]
    return IIWA14[:fifth] + extra + IIWA14[fifth:]


@pytest.mark.parametrize("extra", [
    pytest.param("<gazebo " + "a" * 60000 + '="1"/>', id="attribute name"),
    pytest.param("<gazebo " + "a" * 60000 + '="1"><x/></gazebo>', id="attribute name with content"),
    pytest.param("<gazebo note='" + "a" * 11_000_000 + "'/>", id="attribute value"),
    pytest.param("<!--" + "a" * 11_000_000 + "-->", id="comment"),
])
def test_other_places_where_the_reader_loses_the_order_of_the_file(tmp_path, extra):
    """Past a long attribute name every element arrives, but inside that one: 3 joints."""
    text = _before_the_fifth_joint(extra)
    assert is_well_formed(text)
    with pytest.raises(URDFParseError, match="was not read as it is written, from the <"):
        _parse(tmp_path, text)


def test_attribute_replaced_by_one_with_an_undeclared_prefix(tmp_path):
    """The reader drops the prefix and the second value wins: the joint moved to another link."""
    text = IIWA14.replace('<parent link="iiwa_link_5"/>', '<parent link="iiwa_link_5" p:link="iiwa_link_1"/>')
    assert text != IIWA14 and is_well_formed(text)
    with pytest.raises(URDFParseError, match="was not read as it is written, from the <parent> on line"):
        _parse(tmp_path, text)


@pytest.mark.parametrize("opener", ["<gazebo><![CDATA[<!--]]></gazebo>", "<?note <!--?>"])
def test_comment_marks_outside_a_comment_do_not_hide_errors(opener):
    """Not comments, so "--" stays an error between them. The misspelt tag was
    turned into "<link  name" and passed the strict reader."""
    text = _with(opener + '<link- name="x"></link><gazebo>--></gazebo>')
    assert not is_well_formed(text)
    with pytest.raises(URDFParseError, match="not well-formed XML: line 46, .*mismatched tag, inside the <link->"):
        check_well_formed(text, "m.urdf")


def test_double_hyphen_in_a_comment_after_cdata_is_still_accepted(tmp_path):
    text = _with("<gazebo><![CDATA[<!-- a <b> ]]></gazebo><!-- c -- d -->")
    assert len(_joints(_parse(tmp_path, text))) == 7


def test_message_for_a_comment_that_ends_in_three_hyphens():
    with pytest.raises(URDFParseError, match="the comment that starts on line 46 ends in '--->'; write ' -->'"):
        check_well_formed(_with("<!-- shoulder --->"), "m.urdf")


@pytest.mark.parametrize("kept, line", [
    pytest.param('<a><b n="1"><c/></b></a>', 3, id="nested"),
    pytest.param('<a><b n="1"/></a>', 3, id="dropped"),
    pytest.param('<a><b n="1"/><d/></a>', 3, id="renamed"),
    pytest.param('<a><b n="2"/><c/></a>', 2, id="other value"),
    pytest.param("<a><b/><c/></a>", 2, id="attribute dropped"),
    pytest.param('<a><b n="1"/><c/><c/></a>', 3, id="added"),
])
def test_each_kind_of_difference_is_noticed(kept, line):
    written = check_well_formed('<a>\n<b n="1"/>\n<c/></a>', "m.urdf")
    check_complete(written, BeautifulSoup('<a><b n="1"/><c/></a>', "xml"), "m.urdf")
    with pytest.raises(URDFParseError, match=f"on line {line} on"):
        check_complete(written, BeautifulSoup(kept, "xml"), "m.urdf")

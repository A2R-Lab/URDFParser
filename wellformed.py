"""Refuse a model file that is not well-formed XML.

URDFParser reads the model with a parser that repairs broken XML and says
nothing about it. A file that was cut short, or that lacks one tag, slash or
quote, then becomes a smaller robot. check_well_formed reads the text first
with a parser that repairs nothing.
"""
import re
from xml.parsers import expat

from .errors import URDFParseError

_COMMENT = re.compile(r"<!--(.*?)-->", re.DOTALL)
_BLANK_BEFORE_DECLARATION = re.compile(r"\ufeff?[ \t\r\n]+(?=<\?xml\s)")


def check_well_formed(text, filename):
    """Raise URDFParseError with the line and column of the first XML error, or
    return the number of elements inside the first <robot>.

    Three deviations are accepted, because files in use have them and no element
    can be lost through them:

    * a prefix without an xmlns declaration, such as <sensor:camera>. It is
      well-formed XML 1.0; only the separate namespace rules forbid it;
    * blank lines or spaces before the <?xml ...?> declaration;
    * "--" inside a comment. A comment that contains "<!--" is still refused:
      it is what a forgotten "-->" looks like, and it hides the elements up to
      the end of the next comment. So is one that ends in "--->".
    """
    try:
        return _read(text)
    except _Broken:
        pass
    blank = _BLANK_BEFORE_DECLARATION.match(text)
    skipped = blank.group(0) if blank else ""
    body = _COMMENT.sub(_without_double_hyphens, text[len(skipped):])
    try:
        return _read(body)
    except _Broken as broken:
        line, column, reason = broken.line, broken.column, broken.reason
        comment = _comment_at(body, line, column)
        if comment:
            first = 1 + skipped.count("\n") + body.count("\n", 0, comment.start())
            reason = (f"'--' inside the comment that starts on line {first}, which may "
                      "lack its '-->'")
        if line == 1:
            column += len(skipped) - (skipped.rfind("\n") + 1)
        line += skipped.count("\n")
        raise URDFParseError(
            f"URDF '{filename}' is not well-formed XML: line {line}, column "
            f"{column}: {reason}. Repair the file or copy it again; "
            "nothing was loaded from it.") from broken.__cause__


class _Broken(Exception):
    def __init__(self, line, column, reason):
        self.line, self.column, self.reason = line, column, reason


def _without_double_hyphens(comment):
    body = comment.group(1)
    if "<!--" in body or body.endswith("-"):
        return comment.group(0)
    return "<!--" + body.replace("-", " ") + "-->"


def _comment_at(text, line, column):
    """The comment that covers a place in the text, or None."""
    at = sum(len(row) + 1 for row in text.split("\n")[:line - 1]) + column - 1
    return next((c for c in _COMMENT.finditer(text) if c.start() < at < c.end()), None)


def _read(text):
    # A parser made without a namespace separator does not look at prefixes.
    parser = expat.ParserCreate()
    still_open = []  # (tag, line) of every element not closed yet
    robot = None     # depth of the first <robot>
    inside = 0
    finished = False

    def start(tag, _):
        nonlocal robot, inside
        if robot is None and tag == "robot":
            robot = len(still_open)
        elif robot is not None and not finished:
            inside += 1
        still_open.append((tag, parser.CurrentLineNumber))

    def end(_):
        nonlocal finished
        still_open.pop()
        finished = finished or len(still_open) == robot

    parser.StartElementHandler = start
    parser.EndElementHandler = end
    try:
        parser.Parse(text, True)
    except expat.ExpatError as exc:
        reason = expat.ErrorString(exc.code)
        if not text.strip():
            reason = "the file is empty"
        elif reason == expat.errors.XML_ERROR_NO_ELEMENTS:
            reason = "the file ends too early"
        if still_open:
            tag, line = still_open[-1]
            reason += f", inside the <{tag}> that starts on line {line}"
        raise _Broken(exc.lineno, exc.offset + 1, reason) from exc
    return inside

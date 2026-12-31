"""Refuse a model file that is not well-formed XML.

URDFParser reads the model with a parser that repairs broken XML and says
nothing about it. A file that was cut short, or that lacks one tag, slash or
quote, then becomes a smaller robot. check_well_formed reads the text first
with a parser that repairs nothing.
"""
import itertools
import re
from xml.parsers import expat

from .errors import URDFParseError

# CDATA sections and processing instructions come first: "<!--" inside them opens no comment.
_COMMENT = re.compile(r"<!\[CDATA\[.*?\]\]>|<\?.*?\?>|<!--(?P<body>.*?)-->", re.DOTALL)
_BLANK_BEFORE_DECLARATION = re.compile(r"\ufeff?[ \t\r\n]+(?=<\?xml\s)")


def check_well_formed(text, filename):
    """Raise URDFParseError with the line and column of the first XML error, or
    return what check_complete compares: every element with its line.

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
            if "<!--" not in comment["body"] and comment["body"].endswith("-"):
                reason = f"the comment that starts on line {first} ends in '--->'; write ' -->'"
            else:
                reason = (f"'--' inside the comment that starts on line {first}, which may "
                          "lack its '-->'")
        if line == 1:
            column += len(skipped) - (skipped.rfind("\n") + 1)
        line += skipped.count("\n")
        raise URDFParseError(
            f"URDF '{filename}' is not well-formed XML: line {line}, column "
            f"{column}: {reason}. Repair the file or copy it again; "
            "nothing was loaded from it.") from broken.__cause__


def check_complete(elements, document, filename):
    """Raise URDFParseError where the BeautifulSoup document differs from the
    elements that check_well_formed returned.

    libxml2, which reads the document, silently drops, renames or nests what
    follows a name of more than 50000 characters or a value or comment of more
    than 10 MB. It also lets p:link replace link when the prefix p is not
    declared. Compared are the depth, tag and attributes of each element.
    """
    depth = {id(document): -1}
    line = 1
    for written, arrived in itertools.zip_longest(elements, document.find_all(True)):
        if arrived is not None:
            depth[id(arrived)] = depth[id(arrived.parent)] + 1
        if written is not None:
            _, tag, _, line = written
        if written is None or arrived is None or not _same(written, arrived, depth[id(arrived)]):
            raise URDFParseError(
                f"URDF '{filename}' was not read as it is written, from the <{tag[:40]}> on line "
                f"{line} on. Look there for a name, attribute or comment of extreme length, or "
                "for an attribute that is given with and without a prefix.")


def _same(written, arrived, arrived_depth):
    depth, tag, attributes, _ = written
    # The reader keeps no undeclared prefix, and the parser looks at none.
    if depth != arrived_depth or tag.split(":")[-1] != arrived.name.split(":")[-1]:
        return False
    return all(arrived.has_attr(name) and arrived[name].split() == value.split()
               for name, value in attributes.items()
               if ":" not in name and name != "xmlns")


class _Broken(Exception):
    def __init__(self, line, column, reason):
        self.line, self.column, self.reason = line, column, reason


def _without_double_hyphens(comment):
    body = comment["body"]
    if body is None or "<!--" in body or body.endswith("-"):
        return comment.group(0)
    return "<!--" + body.replace("-", " ") + "-->"


def _comment_at(text, line, column):
    """The comment that covers a place in the text, or None."""
    at = sum(len(row) + 1 for row in text.split("\n")[:line - 1]) + column - 1
    return next((c for c in _COMMENT.finditer(text) if c["body"] is not None and c.start() < at < c.end()), None)


def _read(text):
    # A parser made without a namespace separator does not look at prefixes.
    parser = expat.ParserCreate()
    still_open = []  # (tag, line) of every element not closed yet
    elements = []

    def start(tag, attributes):
        elements.append((len(still_open), tag, attributes, parser.CurrentLineNumber))
        still_open.append((tag, parser.CurrentLineNumber))

    parser.StartElementHandler = start
    parser.EndElementHandler = lambda _: still_open.pop()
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
    return elements

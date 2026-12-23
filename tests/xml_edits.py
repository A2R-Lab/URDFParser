"""One hand-editing mistake at a time in a model file, in a fixed order.

Used by test_wellformed.py. Every edit deletes one closing tag, slash, quote or
comment end, or cuts the file short.
"""
import re
from xml.parsers import expat


def is_well_formed(text):
    """The rule of XML 1.0, which says nothing about undeclared prefixes."""
    try:
        expat.ParserCreate().Parse(text, True)
    except expat.ExpatError:
        return False
    return True


def single_edits(text):
    """Yield (kind, position, edited text)."""
    for m in re.finditer(r"</(link|joint|inertial|visual|collision|geometry)>", text):
        yield "closing tag deleted", m.start(), text[:m.start()] + text[m.end():]
    for m in re.finditer(r'"/>', text):
        yield "slash deleted", m.start(), text[:m.start()] + '">' + text[m.end():]
    for m in re.finditer(r'="[^"]*"', text):
        yield "quote deleted", m.start(), text[:m.end() - 1] + text[m.end():]
    for k in range(1, 200):
        cut = len(text) * k // 200
        yield "file cut short", cut, text[:cut]
    for m in re.finditer(r"-->", text):
        yield "comment end deleted", m.start(), text[:m.start()] + text[m.end():]


def broken_edits(text):
    """The edits that leave a file that is not well-formed."""
    for kind, position, edited in single_edits(text):
        if not is_well_formed(edited):
            yield kind, position, edited

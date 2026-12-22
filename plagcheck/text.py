"""Reading files and turning raw text into comparable tokens."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

_WORD = re.compile(r"[a-z0-9]+")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|\n\s*\n")

STOPWORDS = frozenset(
    "a an and are as at be but by for from had has have he her his i if in into is it its "
    "of on or our she so that the their them then there these they this to was we were "
    "what when which who will with would you your".split()
)


def read_text(path: str | Path) -> str:
    """Read a file, trying common encodings in order. Never fails for byte data."""
    raw = Path(path).read_bytes()
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise AssertionError("latin-1 decoding cannot fail")  # pragma: no cover


def fold(text: str) -> str:
    """Lower-case, strip accents and drop apostrophes so "don't" matches "dont"."""
    decomposed = unicodedata.normalize("NFKD", text)
    unaccented = "".join(c for c in decomposed if not unicodedata.combining(c))
    return unaccented.lower().replace("'", "").replace("\u2019", "")


def tokens(text: str, drop_stopwords: bool = False) -> list[str]:
    found = _WORD.findall(fold(text))
    if drop_stopwords:
        found = [t for t in found if t not in STOPWORDS]
    return found


def sentences(text: str) -> list[str]:
    parts = (p.strip() for p in _SENTENCE_BREAK.split(text))
    return [p for p in parts if p]


def load_folder(path: str | Path, extensions: tuple[str, ...] = (".txt", ".md")) -> dict[str, str]:
    """Return {file name: text} for a folder, or for a single file.

    Raises FileNotFoundError if the path is missing, ValueError if nothing matches.
    """
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"no such path: {root}")
    if root.is_file():
        files = [root]
    else:
        files = sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in extensions)
    if not files:
        raise ValueError(f"no {', '.join(extensions)} files found in {root}")
    return {f.name: read_text(f) for f in files}

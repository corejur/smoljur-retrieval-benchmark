"""The question text the embedding models see: whitespace collapsed, trailing answer-protocol boilerplate dropped.

Its own module so services that only embed questions (smoljur-rag) can vendor it without the dataset readers in
`questions.py`.
"""

from __future__ import annotations

import re

__all__ = ["normalize_query_text"]

_TRAILING_BOILERPLATE = re.compile(
    r"(?is)[\s.;:]*(?:"
    r"Caso\s+(?:n[aã]o\s+)?(?:encontre|localize)[^.?!]*?responda[^.?!]*?[.?!]?"
    r"|N[aã]o\s+(?:adicione|acrescente|crie)\s+(?:nada|informa[cç][oõ]es)[^.?!]*?[.?!]?"
    r")\s*\Z"
)
_MINIMUM_RETAINED = 20


def normalize_query_text(text: str) -> str:
    """Collapse whitespace and drop trailing answer-protocol boilerplate.

    Only clearly instructional suffixes are removed, and only when enough of
    the question survives. The v1-v3 cleaner stripped far more aggressively and
    mangled questions whose answer format carried the actual content.
    """
    collapsed = re.sub(r"\s+", " ", text).strip()
    stripped = _TRAILING_BOILERPLATE.sub("", collapsed).strip(" \t.;:")
    if len(stripped) >= _MINIMUM_RETAINED:
        return stripped
    return collapsed

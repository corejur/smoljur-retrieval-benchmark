"""Chunk one source document: HTML -> plain text -> cleaned text -> chunks.

    python chunker.py DOCUMENT_JSON OUTPUT_JSONL

DOCUMENT_JSON is one JSON object shaped like a row of the redator v4 source CSV:
`id` and the document HTML in `data` (other columns are ignored); `-` reads it
from stdin. OUTPUT_JSONL gets one chunk per line.

Chunks are sized in OpenAI o200k_base tokens: at most 1024, aiming for 640,
with 128 tokens of overlap and a 128-token minimum - the profile of the
benchmarked 1024-token generation. Splitting follows document structure: page
separators and event/document markers are hard boundaries, headings start
sections, tables keep their header row, and oversized lines are split at
sentence boundaries before falling back to a token window.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import html
import json
import re
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

__all__ = [
    "DEFAULT_CONFIG",
    "Chunk",
    "ChunkingConfig",
    "chunk_document",
    "chunk_text",
    "clean_text",
    "html_to_text",
    "token_counter",
    "write_chunks",
]

#: Returns the length of a text in the chunking unit (tokens by default).
Counter = Callable[[str], int]

STRATEGY_VERSION = "v4-o200k-2"
ENCODING_NAME = "o200k_base"


@dataclass(frozen=True)
class ChunkingConfig:
    """Chunk sizes, in the unit of the counter (o200k_base tokens by default)."""

    max_tokens: int = 1024
    target_tokens: int = 640
    overlap_tokens: int = 128
    minimum_tokens: int = 128

    def validate(self) -> None:
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        if not 1 <= self.target_tokens <= self.max_tokens:
            raise ValueError("target_tokens must be between 1 and max_tokens")
        if not 0 <= self.overlap_tokens < self.target_tokens:
            raise ValueError("overlap_tokens must be smaller than target_tokens")
        if not 0 <= self.minimum_tokens <= self.target_tokens:
            raise ValueError("minimum_tokens must not exceed target_tokens")


DEFAULT_CONFIG = ChunkingConfig()


@dataclass(frozen=True)
class Chunk:
    """One chunk; offsets index the cleaned document text."""

    chunk_id: str
    document_id: str
    chunk_index: int
    text: str
    token_count: int
    start_offset: int
    end_offset: int
    section: str
    chunk_type: str


@lru_cache(maxsize=1)
def token_counter() -> Counter:
    """The o200k_base token counter, memoized: the splitter re-measures slices often."""
    import tiktoken

    encoding = tiktoken.get_encoding(ENCODING_NAME)

    @lru_cache(maxsize=200_000)
    def count(text: str) -> int:
        return len(encoding.encode(text, disallowed_special=()))

    return count


# --- 1. HTML to plain text ------------------------------------------------------

_BLOCK_TAGS = {
    "address",
    "article",
    "aside",
    "blockquote",
    "br",
    "div",
    "footer",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "header",
    "li",
    "main",
    "nav",
    "ol",
    "p",
    "pre",
    "section",
    "table",
    "td",
    "th",
    "tr",
    "ul",
}


class _TextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _BLOCK_TAGS:
            self.parts.append("\n")

    handle_startendtag = handle_starttag

    def handle_endtag(self, tag: str) -> None:
        if tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def _normalize_lines(text: str) -> str:
    """Collapse runs of spaces/tabs, strip every line and drop blank lines."""
    lines = (re.sub(r"[ \t]+", " ", line).strip(" ") for line in re.split(r"\r\n|\r|\n", text))
    return "\n".join(line for line in lines if line)


def html_to_text(document_html: str) -> str:
    """Plain text with one block element per line."""
    parser = _TextParser()
    parser.feed(document_html)
    parser.close()
    return _normalize_lines("".join(parser.parts))


# --- 2. Cleaning ----------------------------------------------------------------

_PROMPT = re.compile(
    r"\A\s*(?:\*{1,2}|_{1,2})?\s*analise\s+(?:o|os|a|as)\s+documentos?\s+"
    r"e\s+responda\s+(?:a|à|as|às)\s+perguntas?\s*[.:]?\s*"
    r"(?:\*{1,2}|_{1,2})?\s*(?:\r?\n)+",
    re.IGNORECASE,
)
_DATA_IMAGE = re.compile(r"data:image/[\w.+-]+;base64,(?P<payload>[A-Za-z0-9+/]+={0,2})", re.IGNORECASE)
_BASE64 = re.compile(r"^[A-Za-z0-9+/=\s]+$")
_IMAGE_SIGNATURES = (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"GIF87a", b"GIF89a", b"BM", b"II*\x00", b"MM\x00*")
_URL_ADDRESS = r"[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?::\d+)?(?:/[^\s<>\\\"']*)?(?:\?[^\s<>\\\"']*)?"
_SPACED_SCHEME = re.compile(
    rf"\b(?P<scheme>https?)(?:\s+:\s*/\s*/\s*|\s*:\s+/\s*/\s*|\s*:\s*/\s+/\s*)(?P<address>{_URL_ADDRESS})",
    re.IGNORECASE,
)
_SPACED_WWW = re.compile(rf"(?<![\w/@.-])www(?:\s+\.\s*|\s*\.\s+)(?P<address>{_URL_ADDRESS})", re.IGNORECASE)
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")  # newline is structure, so it stays
_INVISIBLE = re.compile(r"[\u00ad\u200b-\u200f\u2028\u2029\u2060\ufeff]")
_UNUSUAL_SPACE = re.compile(r"[\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]")
_PRIVATE_USE = re.compile(r"[\ue000-\uf8ff]")
_PRIVATE_USE_BULLET = "\uf0b7"
#: Only real HTML tag names, so legal placeholders like <nome> survive. Block
#: tags become a line break so the words on either side stay apart.
_BLOCK_TAG = re.compile(
    r"</?(?:p|div|br|hr|pre|blockquote|table|thead|tbody|tfoot|tr|td|th|ul|ol|li|h[1-6])\b[^<>]{0,300}?/?>",
    re.IGNORECASE,
)
_INLINE_TAG = re.compile(r"</?(?:span|b|i|u|em|strong|font|sup|sub|a|img|code)\b[^<>]{0,300}?/?>", re.IGNORECASE)
_HTML_ENTITY = re.compile(r"&(?:[a-zA-Z][a-zA-Z0-9]{1,9}|#\d{2,6}|#[xX][0-9a-fA-F]{2,6});")

#: (start, end, replacement) edits over the current text.
Edit = tuple[int, int, str]


def _is_encoded_image(value: str) -> bool:
    compact = re.sub(r"\s+", "", value)
    # Only the first 128 characters are decoded, so unpadded data is fine; a
    # length of 4n+1 can never be base64.
    if len(compact) < 128 or len(compact) % 4 == 1 or not _BASE64.fullmatch(compact):
        return False
    try:
        prefix = base64.b64decode(compact[:128], validate=True)
    except (binascii.Error, ValueError):
        return False
    return prefix.startswith(_IMAGE_SIGNATURES) or (prefix.startswith(b"RIFF") and b"WEBP" in prefix[:16])


def _replace_all(pattern: re.Pattern[str], replacement: str) -> Callable[[str], list[Edit]]:
    return lambda text: [(m.start(), m.end(), replacement) for m in pattern.finditer(text)]


def _leading_prompt(text: str) -> list[Edit]:
    match = _PROMPT.match(text)
    return [(match.start(), match.end(), "")] if match else []


def _encoded_images(text: str) -> list[Edit]:
    edits = [(m.start(), m.end(), "") for m in _DATA_IMAGE.finditer(text) if _is_encoded_image(m.group("payload"))]
    if edits:
        return edits
    stripped = text.strip()
    return [(0, len(text), "")] if stripped and _is_encoded_image(stripped) else []


def _html_entities(text: str) -> list[Edit]:
    edits = []
    for match in _HTML_ENTITY.finditer(text):
        decoded = html.unescape(match.group(0))
        if decoded != match.group(0):
            edits.append((match.start(), match.end(), decoded))
    return edits


def _private_use(text: str) -> list[Edit]:
    """The Wingdings bullet becomes U+2022; other private-use glyphs are dropped."""
    return [
        (m.start(), m.end(), "•" if m.group(0) == _PRIVATE_USE_BULLET else "") for m in _PRIVATE_USE.finditer(text)
    ]


def _urls(text: str) -> list[Edit]:
    """Rejoin URLs that PDF extraction split with spaces."""
    edits = [
        (m.start(), m.end(), f"{m.group('scheme').lower()}://{m.group('address')}")
        for m in _SPACED_SCHEME.finditer(text)
    ]
    for match in _SPACED_WWW.finditer(text):
        if not any(match.start() < end and start < match.end() for start, end, _ in edits):
            edits.append((match.start(), match.end(), f"https://www.{match.group('address')}"))
    return edits


#: Order matters: entities are decoded before tags are stripped, so a
#: double-escaped "&lt;p&gt;" becomes a tag and is removed.
_CLEANING_RULES: tuple[Callable[[str], list[Edit]], ...] = (
    _leading_prompt,
    _encoded_images,
    _html_entities,
    _replace_all(_BLOCK_TAG, "\n"),
    _replace_all(_INLINE_TAG, ""),
    _replace_all(_CONTROL, ""),
    _replace_all(_INVISIBLE, ""),
    _replace_all(_UNUSUAL_SPACE, " "),
    lambda text: [(i, i + 1, "") for i, character in enumerate(text) if character == "\ufffd"],
    _private_use,
    _urls,
)


def clean_text(text: str) -> str:
    """Apply every cleaning rule in order, then normalize the lines again.

    The final normalization means every line is stripped and single-spaced, so
    a chunk's text is exactly the slice of the cleaned text its offsets name.
    """
    for rule in _CLEANING_RULES:
        edits = sorted(rule(text))
        if not edits:
            continue
        parts, cursor = [], 0
        for start, end, replacement in edits:
            parts += [text[cursor:start], replacement]
            cursor = end
        text = "".join(parts) + text[cursor:]
    return _normalize_lines(text)


# --- 3. Chunking ----------------------------------------------------------------

#: Event and document markers start a new document; PROCESSO and DOCUMENTO
#: only in capitals, so prose and page footers ("Documento assinado...") do not.
_HARD_BOUNDARY = re.compile(
    r"^(?:(?i:PÁGINA DE SEPARAÇÃO|Evento\s+\d+|Tipo documento:)|(?:PROCESSO|DOCUMENTO)(?:\s|$))"
)
#: A separator line holding only the marker is dropped; a longer one keeps its
#: content (PDF extraction can run it together with the next document's lines).
_BARE_SEPARATOR = re.compile(r"PÁGINA DE SEPARAÇÃO\s*(?:\(Gerada automaticamente pelo sistema\.?\))?", re.IGNORECASE)
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?;:])\s+(?=[A-ZÁÉÍÓÚÂÊÔÃÕÇ0-9(\[])")
_TABLE_SEPARATOR = re.compile(r"^\|(?:\s*:?-{3,}:?\s*\|)+$")

_UPPER = "A-ZÁÉÍÓÚÂÊÔÃÕÀÇ"
_LETTER = r"^\W\d_"
_WORD = re.compile(r"[^\W\d_]{3,}")
#: Identifier shapes that are data, never headings.
_IDENTIFIER = re.compile(
    r"^(?:"
    r"\d{1,2}:\d{2}(?::\d{2})?\b"  # 13:59:01
    r"|\d{3}\.\d{3}\.\d{3}-\d{2}\b"  # CPF
    r"|\d{2}\.\d{3}\.\d{3}/\d{4}-\d{2}\b"  # CNPJ
    r"|\d{1,2}/\d{1,2}/\d{2,4}\b"  # 04/04/1976
    r"|\d{7}-\d{2}\.\d{4}\.\d\.\d{2}\.\d{4}\b"  # CNJ process number
    r"|[\d.\-/:]+\s*$"  # bare numeric code
    r")"
)
_NUMBERED = re.compile(rf"^\d{{1,3}}(?:\.\d{{1,3}}){{0,3}}\s*[–—.:)-]\s*(?P<rest>[{_LETTER}].*)$")
_ROMAN = re.compile(rf"^[IVXLCDM]{{1,7}}\s*[–—.:)-]\s*(?P<rest>[{_LETTER}].*)$")
_ARTICLE = re.compile(rf"^(?:DOS?|DAS?)\s+[{_UPPER}].+$")
_UPPERCASE = re.compile(rf"^[{_UPPER}][{_UPPER}\s\d./()_–—:-]{{5,}}$")


def _reads_like_prose(text: str) -> bool:
    """Enough letters, mostly letters, and at least one real word."""
    letters = sum(1 for character in text if character.isalpha())
    dense = sum(1 for character in text if not character.isspace())
    return letters >= 4 and letters / dense >= 0.5 and _WORD.search(text) is not None


def is_heading(text: str) -> bool:
    """True when the line is a section heading rather than data (a CPF, a date, a code)."""
    line = text.strip()
    if not line or len(line) > 180 or _IDENTIFIER.match(line):
        return False
    for pattern in (_NUMBERED, _ROMAN):
        match = pattern.match(line)
        if match:
            return _reads_like_prose(match.group("rest"))
    if _ARTICLE.match(line) or _UPPERCASE.match(line):
        return _reads_like_prose(line)
    return False


@dataclass(frozen=True)
class _Span:
    """A stripped piece of one line; `line_start` says whether it begins its line."""

    text: str
    start: int
    end: int
    kind: str = "prose"
    line_start: bool = True


@dataclass(frozen=True)
class _Draft:
    spans: tuple[_Span, ...]
    section: str
    kind: str
    count: int

    @property
    def text(self) -> str:
        return _join(self.spans)

    @property
    def start(self) -> int:
        return min(span.start for span in self.spans)

    @property
    def end(self) -> int:
        return max(span.end for span in self.spans)


def _join(spans: Sequence[_Span]) -> str:
    """Join pieces with the cleaned text's own separators.

    Adjacent pieces of one line are one space apart in the cleaned text, so
    they join with a space; anything else (a new line, or a repeated table
    header before a row piece) joins with a newline.
    """
    parts: list[str] = []
    for index, span in enumerate(spans):
        if index:
            same_line = not span.line_start and span.start == spans[index - 1].end + 1
            parts.append(" " if same_line else "\n")
        parts.append(span.text)
    return "".join(parts)


def _draft(spans: Sequence[_Span], section: str, kind: str, count: Counter) -> _Draft:
    spans = tuple(spans)
    return _Draft(spans, section, kind, count(_join(spans)))


def _piece(text: str, start: int, end: int, parent: _Span) -> _Span | None:
    """`text[start:end]` of `parent.text`, stripped and positioned; None if blank."""
    piece = text[start:end]
    value = piece.strip()
    if not value:
        return None
    absolute = parent.start + start + len(piece) - len(piece.lstrip())
    return _Span(value, absolute, absolute + len(value), parent.kind, parent.line_start and start == 0)


def _segments(text: str) -> list[tuple[int, str, list[_Span]]]:
    """Group lines into (region, section, lines); a region ends at a hard document boundary."""
    result: list[tuple[int, str, list[_Span]]] = []
    current: list[_Span] = []
    section, region = "", 0

    def flush() -> None:
        nonlocal current
        if current:
            result.append((region, section, current))
            current = []

    # clean_text strips every line and drops blank ones, so each line is a span as is.
    for match in re.finditer(r"[^\n]+", text):
        line = _Span(
            match.group(0), match.start(), match.end(), "table" if match.group(0).startswith("|") else "prose"
        )
        if line.text.upper().startswith("PÁGINA DE SEPARAÇÃO"):
            flush()
            section, region = "", region + 1
            if not _BARE_SEPARATOR.fullmatch(line.text):
                current.append(line)
            continue
        if _HARD_BOUNDARY.match(line.text) and current:
            flush()
            section, region = "", region + 1
        if is_heading(line.text):
            flush()
            section = line.text
        current.append(line)
    flush()
    return result


def _largest_prefix(text: str, start: int, count: Counter, limit: int) -> int:
    """The largest end (backed off to a space or newline) whose slice fits `limit`."""
    low, high, best = start + 1, len(text), start
    while low <= high:
        middle = (low + high) // 2
        if count(text[start:middle]) <= limit:
            best, low = middle, middle + 1
        else:
            high = middle - 1
    if best == start:
        raise ValueError("counter cannot fit even one character within max_tokens")
    if best < len(text):
        boundary = max(text.rfind(" ", start + 1, best + 1), text.rfind("\n", start + 1, best + 1))
        if boundary > start:
            best = boundary
    return best


def _overlap_start(text: str, piece_start: int, piece_end: int, count: Counter, overlap: int) -> int:
    """The earliest start (moved to a word start) whose tail up to `piece_end` fits `overlap`."""
    if overlap == 0:
        return piece_end
    low, high, best = piece_start, piece_end, piece_end
    while low <= high:
        middle = (low + high) // 2
        if count(text[middle:piece_end]) <= overlap:
            best, high = middle, middle - 1
        else:
            low = middle + 1
    if best > piece_start:
        next_space = text.find(" ", best, piece_end)
        if next_space != -1:
            best = next_space + 1
    return best


def _token_windows(span: _Span, count: Counter, limit: int, overlap: int) -> list[_Span]:
    """Last resort for a line with no usable sentence break: overlapping windows of at most `limit` tokens."""
    pieces: list[_Span] = []
    start = 0
    while start < len(span.text):
        end = _largest_prefix(span.text, start, count, limit)
        piece = _piece(span.text, start, end, span)
        if piece:
            pieces.append(piece)
        if end >= len(span.text):
            break
        following = _overlap_start(span.text, start, end, count, overlap)
        start = following if following > start else end
    return pieces


def _split_oversized(span: _Span, count: Counter, limit: int, overlap: int) -> list[_Span]:
    """Split a line over `limit` tokens at sentence boundaries, then by token windows."""
    if count(span.text) <= limit:
        return [span]
    sentences: list[_Span] = []
    cursor = 0
    for match in [*_SENTENCE_BOUNDARY.finditer(span.text), None]:
        end = match.start() if match else len(span.text)
        sentence = _piece(span.text, cursor, end, span)
        if sentence:
            sentences.append(sentence)
        if match:
            cursor = match.end()
    if len(sentences) <= 1:
        return _token_windows(span, count, limit, overlap)
    pieces: list[_Span] = []
    for sentence in sentences:
        if count(sentence.text) <= limit:
            pieces.append(sentence)
        else:
            pieces.extend(_token_windows(sentence, count, limit, overlap))
    return pieces


def _trailing_overlap(spans: Sequence[_Span], count: Counter, config: ChunkingConfig) -> list[_Span]:
    """The trailing pieces of a chunk that fit the overlap, repeated at the start of the next."""
    selected: list[_Span] = []
    if config.overlap_tokens == 0:
        return selected
    for span in reversed(spans):
        candidate = [span, *selected]
        if count(_join(candidate)) > config.overlap_tokens:
            break
        selected = candidate
    return selected


def _pack_prose(spans: Sequence[_Span], section: str, count: Counter, config: ChunkingConfig) -> list[_Draft]:
    units = [
        piece for span in spans for piece in _split_oversized(span, count, config.max_tokens, config.overlap_tokens)
    ]
    drafts: list[_Draft] = []
    current: list[_Span] = []
    for unit in units:
        if current and count(_join([*current, unit])) > config.target_tokens:
            drafts.append(_draft(current, section, "prose", count))
            current = _trailing_overlap(current, count, config)
            if current and count(_join([*current, unit])) > config.max_tokens:
                current = []
        current.append(unit)
    if current:
        drafts.append(_draft(current, section, "prose", count))
    return drafts


def _pack_table(spans: Sequence[_Span], section: str, count: Counter, config: ChunkingConfig) -> list[_Draft]:
    """Pack table rows, repeating the header (and its |---| line) in every chunk.

    A row too long to sit beside the header is split to fit; only when the
    header alone leaves no usable room does a piece go out without it.
    """
    split = 2 if len(spans) >= 2 and _TABLE_SEPARATOR.fullmatch(spans[1].text) else 1
    header, rows = list(spans[:split]), list(spans[split:])
    if not rows:  # a header with no rows is packed like rows
        header, rows = [], header
    # Room left for a row piece next to the header; the newline joining them may cost a token.
    room = config.max_tokens - (count(_join(header)) + 1 if header else 0)
    fits_header = room >= max(config.minimum_tokens, 1)
    limit = room if fits_header else config.max_tokens
    overlap = min(config.overlap_tokens, limit // 4)

    drafts: list[_Draft] = []
    current: list[_Span] = []
    for row in rows:
        for piece in _split_oversized(row, count, limit, overlap):
            candidate = [*header, *current, piece]
            if current and count(_join(candidate)) > config.target_tokens:
                drafts.append(_draft([*header, *current], section, "table", count))
                current, candidate = [], [*header, piece]
            if count(_join(candidate)) <= config.max_tokens:
                current.append(piece)
            else:  # the header leaves no room for this piece
                drafts.append(_draft([piece], section, "table", count))
    if current:
        drafts.append(_draft([*header, *current], section, "table", count))
    return drafts


def _chunk_section(spans: Sequence[_Span], section: str, count: Counter, config: ChunkingConfig) -> list[_Draft]:
    """Pack consecutive prose lines and table lines separately."""
    drafts: list[_Draft] = []
    run: list[_Span] = []
    for span in [*spans, None]:
        if run and (span is None or span.kind != run[0].kind):
            pack = _pack_table if run[0].kind == "table" else _pack_prose
            drafts.extend(pack(run, section, count, config))
            run = []
        if span is not None:
            run.append(span)
    return drafts


def _coalesce_sections(
    drafts: list[_Draft], incoming: list[_Draft], count: Counter, config: ChunkingConfig
) -> list[_Draft]:
    """Join the last chunk of one prose section with the first of the next when both fit the target."""
    if not drafts or not incoming or drafts[-1].kind != "prose" or incoming[0].kind != "prose":
        return [*drafts, *incoming]
    previous, following = drafts[-1], incoming[0]
    spans = (*previous.spans, *following.spans)
    total = count(_join(spans))
    if total > config.target_tokens:
        return [*drafts, *incoming]
    section = " | ".join(dict.fromkeys(value for value in (previous.section, following.section) if value))
    return [*drafts[:-1], _Draft(spans, section, "prose", total), *incoming[1:]]


def _after(spans: Sequence[_Span], end: int) -> list[_Span]:
    """The parts of `spans` past offset `end`: drops what a previous chunk already holds."""
    kept: list[_Span] = []
    for span in spans:
        if span.start >= end:
            kept.append(span)
        elif span.end > end:
            cut = end - span.start
            piece = _piece(span.text, cut, len(span.text), span)
            if piece:
                kept.append(piece)
    return kept


def _merge_undersized(
    drafts: Sequence[_Draft], regions: Sequence[int], count: Counter, config: ChunkingConfig
) -> list[_Draft]:
    """Merge any chunk under the minimum into the previous one in the same region, when it fits."""
    merged: list[_Draft] = []
    merged_regions: list[int] = []
    for draft, region in zip(drafts, regions, strict=True):
        if merged and region == merged_regions[-1] and draft.end > merged[-1].end:
            previous = merged[-1]
            if previous.count < config.minimum_tokens or draft.count < config.minimum_tokens:
                # Chunks overlap and table chunks repeat their header: keep only the new part.
                spans = (*previous.spans, *_after(draft.spans, previous.end))
                total = count(_join(spans))
                if total <= config.max_tokens:
                    kind = previous.kind if previous.kind == draft.kind else "mixed"
                    merged[-1] = _Draft(spans, previous.section or draft.section, kind, total)
                    continue
        merged.append(draft)
        merged_regions.append(region)
    return merged


def chunk_text(
    document_id: str, text: str, *, config: ChunkingConfig = DEFAULT_CONFIG, count: Counter | None = None
) -> list[Chunk]:
    """Chunk text produced by `clean_text`; offsets index that same text."""
    config.validate()
    count = count or token_counter()
    if not text.strip():
        return []
    drafts: list[_Draft] = []
    regions: list[int] = []
    previous_region: int | None = None
    for region, section, spans in _segments(text):
        incoming = _chunk_section(spans, section, count, config)
        if region == previous_region and drafts and incoming:
            before = len(drafts)
            drafts = _coalesce_sections(drafts, incoming, count, config)
            regions.extend([region] * (len(drafts) - before))
        else:
            drafts.extend(incoming)
            regions.extend([region] * len(incoming))
        previous_region = region
    drafts = _merge_undersized(drafts, regions, count, config)
    return [
        Chunk(
            chunk_id=f"{document_id}:{STRATEGY_VERSION}:{index:04d}:{draft.start}-{draft.end}",
            document_id=document_id,
            chunk_index=index,
            text=draft.text,
            token_count=draft.count,
            start_offset=draft.start,
            end_offset=draft.end,
            section=draft.section,
            chunk_type=draft.kind,
        )
        for index, draft in enumerate(drafts)
    ]


def chunk_document(
    document: Mapping[str, Any], *, config: ChunkingConfig = DEFAULT_CONFIG, count: Counter | None = None
) -> list[Chunk]:
    """Convert, clean and chunk one `{"id", "data"}` document (a source CSV row).

    Raises:
        ValueError: The document has no `id`.
    """
    raw_id = document.get("id")
    document_id = "" if raw_id is None else str(raw_id).strip()
    if not document_id:
        raise ValueError("document has no 'id'")
    text = clean_text(html_to_text(str(document.get("data") or "")))
    return chunk_text(document_id, text, config=config, count=count)


def write_chunks(chunks: Iterable[Chunk], path: str | Path) -> int:
    """Write chunks as JSON lines; returns how many were written."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with output.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
            written += 1
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("document", help="JSON document with `id` and `data`, or - for stdin")
    parser.add_argument("output", type=Path, help="JSONL file to write the chunks to")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_CONFIG.max_tokens)
    parser.add_argument("--target-tokens", type=int, default=DEFAULT_CONFIG.target_tokens)
    parser.add_argument("--overlap-tokens", type=int, default=DEFAULT_CONFIG.overlap_tokens)
    parser.add_argument("--minimum-tokens", type=int, default=DEFAULT_CONFIG.minimum_tokens)
    args = parser.parse_args(argv)

    raw = sys.stdin.read() if args.document == "-" else Path(args.document).read_text(encoding="utf-8")
    document = json.loads(raw)
    if not isinstance(document, dict):
        parser.error("the document must be a JSON object")
    config = ChunkingConfig(args.max_tokens, args.target_tokens, args.overlap_tokens, args.minimum_tokens)
    chunks = chunk_document(document, config=config)
    if not chunks:
        print("error: the document has no text after cleaning", file=sys.stderr)
        return 1
    print(f"{write_chunks(chunks, args.output)} chunks -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

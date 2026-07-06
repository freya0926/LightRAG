"""Defensive judgments for smart heading discovery (spec §2.2.5 / §2.3.4).

Pure-function layer: consumed by ``title_block`` / ``heading_flow`` /
``extract``, depends only on :mod:`.nlp` and :mod:`.style_key` — never the
reverse. Every rule here votes AGAINST heading-ness (do-no-harm: ties break
toward "not a heading").

Env-tunable knobs follow the live-read pattern of the CHUNK_P_REFERENCES_*
constants: DEFAULT_* lives in ``lightrag.constants``; the matching env var
(same name minus DEFAULT_) is read at call time.
"""

from __future__ import annotations

import os
import re

from lightrag.constants import (
    DEFAULT_DOCX_SMART_CAPTION_PREFIXES,
    DEFAULT_DOCX_SMART_ENNUM_BLACKLIST,
    DEFAULT_DOCX_SMART_HEADING_MAX_CHARS,
)

from . import nlp
from .style_key import EN_NUM, MULTI_LEVEL_NUM, NumberingClassification

# Sentence-terminal characters (P4): CJK terminators plus both semicolons.
# An English period is NOT here — it may mark an abbreviation and goes
# through the spaCy re-segmentation check instead.
SENTENCE_END_CHARS = frozenset("。？！…；;")
# Closing wrappers to step over before the terminal check (P4): a sentence
# may legitimately end inside quotes/brackets — 他说："明天见。"
_CLOSING_WRAPPERS = frozenset("\"'”’」』〉》】）)]}")


def _env_items(env_name: str, default: str) -> tuple[str, ...]:
    raw = os.getenv(env_name) or default
    return tuple(
        item.strip() for item in re.split(r"[|,，]", raw) if item and item.strip()
    )


def _env_int(env_name: str, default: int) -> int:
    try:
        return int(os.getenv(env_name, "") or default)
    except ValueError:
        return default


def weighted_char_length(text: str) -> int:
    """English-equivalent length: 1 CJK char counts as 3 (spec §2.2.4)."""
    total = 0
    for ch in text:
        total += 3 if "一" <= ch <= "鿿" else 1
    return total


# ---------------------------------------------------------------------------
# Strong-body features (spec §2.2.5 step 1; hard demotion evidence)
# ---------------------------------------------------------------------------


def strong_body_reason(text: str) -> str | None:
    """Return the rule id when ``text`` carries a strong body feature.

    Rules (any one suffices):
      - ``strong_body_length``: weighted length > 180 en-equivalent chars;
      - ``strong_body_multi_sentence``: spaCy sees ≥2 sentences;
      - ``strong_body_sentence_end``: ends with a sentence terminator
        (stepping over closing quotes/brackets); a trailing English period
        counts only when spaCy segmentation says it closes a sentence.

    Returns None when no rule fires (the paragraph MAY be a heading).
    """
    stripped = text.strip()
    if not stripped:
        return None
    max_chars = _env_int(
        "DOCX_SMART_HEADING_MAX_CHARS", DEFAULT_DOCX_SMART_HEADING_MAX_CHARS
    )
    if weighted_char_length(stripped) > max_chars:
        return "strong_body_length"

    tail = stripped
    while tail and tail[-1] in _CLOSING_WRAPPERS:
        tail = tail[:-1].rstrip()
    if tail and tail[-1] in SENTENCE_END_CHARS:
        return "strong_body_sentence_end"
    if tail.endswith(".") and nlp.ends_with_sentence_period(tail):
        return "strong_body_sentence_end"

    if nlp.sentence_count(stripped) >= 2:
        return "strong_body_multi_sentence"
    return None


# ---------------------------------------------------------------------------
# Numbering homophone vetoes (NER + P1) — revoke NUMBERING identity only;
# the paragraph's size/bold/outline paths stay open.
# ---------------------------------------------------------------------------

_VERSION_SHAPE_RE = re.compile(r"^\s*\d+(?:\.\d+)+\s*版")


def numbering_homophone_reason(
    classification: NumberingClassification, text: str
) -> str | None:
    """Why this "numbering" is actually a date/amount/version/unit phrase.

    - NER veto: the paragraph opens with a DATE/TIME/MONEY/PERCENT/QUANTITY
      entity (2026年3月5日…, $100…) — spec §2.2.5;
    - version-token veto: the token after a leading number is 版;
    - P1 blacklist (NER blind-spot backstop): an EnNum digit run directly
      followed by a blacklisted CJK unit/measure word (2026年 / 1个 / 1条);
      MultiLevelNum version shapes (3.14 版).

    Only digit-led styleKeys are exposed to this veto — 一、/（一）forms
    with their mandatory separators are already unambiguous.
    """
    if classification.style_key not in (EN_NUM, MULTI_LEVEL_NUM):
        return None

    if classification.style_key == MULTI_LEVEL_NUM:
        if _VERSION_SHAPE_RE.match(text):
            return "homophone_version_shape"
    else:
        remainder = text[len(text) - len(text.lstrip()) :]
        m = re.match(r"^\d+", remainder.lstrip())
        if m:
            after = remainder.lstrip()[m.end() : m.end() + 1]
            blacklist = _env_items(
                "DOCX_SMART_ENNUM_BLACKLIST", DEFAULT_DOCX_SMART_ENNUM_BLACKLIST
            )
            if after and after in blacklist:
                return "homophone_unit_blacklist"

    label = nlp.leading_entity_label(text)
    if label in nlp.HOMOPHONE_ENTITY_LABELS:
        return "homophone_ner_entity"
    token_after = nlp.token_following_leading_number(text)
    if token_after == "版":
        return "homophone_version_token"
    return None


# ---------------------------------------------------------------------------
# P3 caption-prefix blacklist
# ---------------------------------------------------------------------------


def caption_prefix_reason(text: str) -> str | None:
    """Figure/table/equation captions are never headings (P3).

    Requires prefix + a numbering shape (图1 / 表 2-1 / Figure 3 / Fig. 4(a))
    so a heading that merely starts with the word (图书管理系统) survives.
    """
    stripped = text.lstrip()
    for prefix in _env_items(
        "DOCX_SMART_CAPTION_PREFIXES", DEFAULT_DOCX_SMART_CAPTION_PREFIXES
    ):
        if not stripped.startswith(prefix):
            continue
        after = stripped[len(prefix) :].lstrip()
        if re.match(r"^[0-9０-９一二三四五六七八九十]+([-.–][0-9]+)*", after):
            return "caption_prefix"
    return None

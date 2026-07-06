"""Heading candidacy, font-size leveling, and numbering alignment (§2.2.5).

This module hosts the per-sub-document pipeline steps:

  step 1  candidate gate — outline / font-size tiers / numbering / bold /
          centered-companion channels, strong-body demotion, homophone and
          caption vetoes, CB5 low-confidence tier gating, CB1 density
          re-estimation;
  step 2  pure font-size leveling (size bands → consecutive levels; intra-
          band order: centered-unnumbered < numbered (priority / unit
          sub-order / MultiLevelNum raw level on an independent track) <
          uncentered-unnumbered);
  step 3  top-level backfill (CnChapter/EnChapter/EnNum absorbed as
          MultiLevelNum raw level 1 on ordinal-linkage evidence);
  step 4  same-series numbering level alignment (open-interval series,
          level mode with shallow tie-break, subtree shift).

Anchoring (two-round outline locking, §2.2.6), merge/demote (§2.2.7) and
skeleton correction (§2.2.8) build on these decisions in later steps.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from lightrag.constants import (
    DEFAULT_DOCX_SMART_CONFIDENCE_RATIO,
    DEFAULT_DOCX_SMART_DENSITY_MAX,
    DEFAULT_DOCX_SMART_HEADING_MAX_CHARS,
)
from lightrag.utils import logger

from . import guardrails
from .style_key import (
    CN_CHAPTER,
    EN_CHAPTER,
    EN_NUM,
    MULTI_LEVEL_NUM,
    FsBase,
    NumberingClassification,
    classify_numbering,
    compute_fs_base,
    reclassify_single_char_romans,
    unit_rank,
)

_CENTER_RUN_MAX = 4  # anti-poetry: longer centered runs lose the channel


def _env_float(env_name: str, default: float) -> float:
    try:
        return float(os.getenv(env_name, "") or default)
    except ValueError:
        return default


# ---------------------------------------------------------------------------
# decisions
# ---------------------------------------------------------------------------


@dataclass
class HeadingDecision:
    """Mutable per-record heading verdict threaded through the pipeline."""

    record_index: int
    text: str
    is_heading: bool = False
    level: int | None = None
    font_size_pt: float | None = None
    outline_level: int | None = None  # 0-based physical outline
    numbering: NumberingClassification | None = None
    centered: bool = False
    all_bold: bool = False
    anchored: bool = False  # outline-locked (set by §2.2.6)
    pre_anchor_level: int | None = None  # level before round-1 anchoring
    is_title_block: bool = False
    title_parts: tuple[str, ...] = ()
    member_indices: tuple[int, ...] = ()
    use_raw_text: bool = False
    rule_trail: list[str] = field(default_factory=list)

    def note(self, rule: str) -> None:
        self.rule_trail.append(rule)

    @property
    def anchor_delta(self) -> int:
        """Round-1 level shift (post - pre); 0 when not anchored."""
        if not self.anchored or self.pre_anchor_level is None or self.level is None:
            return 0
        return self.level - self.pre_anchor_level


# ---------------------------------------------------------------------------
# FS_base statistics over records
# ---------------------------------------------------------------------------


def _record_weight(rec: Any) -> int:
    return len((rec.text or "").strip())


def _stat_paragraphs(records: Sequence[Any], indices: Sequence[int]) -> list[int]:
    """Record indices that participate in FS_base statistics (§2.2.2):
    paragraphs only — tables/cells, empty paragraphs and TOC lines are out."""
    out = []
    for i in indices:
        rec = records[i]
        if rec.kind != "para" or rec.is_toc_field or rec.is_toc_link:
            continue
        if _record_weight(rec) <= 0:
            continue
        out.append(i)
    return out


def document_fs_base(
    records: Sequence[Any],
    indices: Sequence[int],
    *,
    confidence_ratio: float | None = None,
) -> FsBase:
    ratio = (
        confidence_ratio
        if confidence_ratio is not None
        else _env_float(
            "DOCX_SMART_CONFIDENCE_RATIO", DEFAULT_DOCX_SMART_CONFIDENCE_RATIO
        )
    )
    pairs = [
        (records[i].font_size_pt, _record_weight(records[i]))
        for i in _stat_paragraphs(records, indices)
        if records[i].font_size_pt is not None
    ]
    return compute_fs_base(pairs, confidence_ratio=ratio)


def weighted_mean_size(records: Sequence[Any], indices: Sequence[int]) -> float | None:
    """Char-weighted mean font size (the title-block gate baseline)."""
    total_w = 0
    total = 0.0
    for i in _stat_paragraphs(records, indices):
        rec = records[i]
        if rec.font_size_pt is None:
            continue
        w = _record_weight(rec)
        total_w += w
        total += rec.font_size_pt * w
    return (total / total_w) if total_w else None


# ---------------------------------------------------------------------------
# step 1 — candidate gate
# ---------------------------------------------------------------------------

#: styleKeys whose strong-body check runs at recognition time; the rest
#: defer to the post-merge sweep (§2.2.5 note / §2.2.7).
EARLY_STRONG_BODY_KEYS = frozenset({CN_CHAPTER, EN_CHAPTER, "CnClause", "EnClause"})


@dataclass
class GateResult:
    decisions: list[HeadingDecision]  # admitted candidates, document order
    fs_base: FsBase
    density: float  # candidates / non-empty paragraphs
    cb1_reestimated: bool = False
    cb1_tripped: bool = False  # still too dense after one re-estimation


def _effective_size(rec: Any) -> float | None:
    """Candidate size: a soft-break-split heading line re-stats its first
    line; everything else uses the paragraph dominant size."""
    if rec.demoted_body_text is not None and rec.first_line_font_size_pt is not None:
        return rec.first_line_font_size_pt
    return rec.font_size_pt


def gate_candidates(
    records: Sequence[Any],
    indices: Sequence[int],
    *,
    fs_base: FsBase,
    strong_body: Callable[[str], str | None] | None = None,
    numbering_veto: Callable[[Any, str], str | None] | None = None,
    caption_veto: Callable[[str], str | None] | None = None,
    warnings: dict | None = None,
    force_low_confidence: bool = False,
) -> GateResult:
    """§2.2.5 step 1 over one sub-document (``indices`` into ``records``)."""
    strong_body = strong_body or guardrails.strong_body_reason
    numbering_veto = numbering_veto or guardrails.numbering_homophone_reason
    caption_veto = caption_veto or guardrails.caption_prefix_reason

    high_conf = fs_base.confidence_high and not force_low_confidence
    fs = fs_base.size_pt

    para_indices = [
        i
        for i in indices
        if records[i].kind == "para"
        and not records[i].is_toc_field
        and not records[i].is_toc_link
    ]

    # Pre-classify numbering (with homophone veto) for every paragraph.
    numbering: dict[int, NumberingClassification | None] = {}
    veto_notes: dict[int, str] = {}
    for i in para_indices:
        cls = classify_numbering(records[i].text)
        if cls is not None:
            veto = numbering_veto(cls, records[i].text)
            if veto is not None:
                veto_notes[i] = veto
                cls = None
        numbering[i] = cls
    # Deferred single-char roman reclassification (needs the whole list).
    reclassified = reclassify_single_char_romans([numbering[i] for i in para_indices])
    for i, cls in zip(para_indices, reclassified):
        numbering[i] = cls

    # Series population per key (含自身): the "成套编号" gate.
    series_count: dict[tuple, int] = {}
    for i in para_indices:
        cls = numbering[i]
        if cls is not None:
            series_count[cls.series_key()] = series_count.get(cls.series_key(), 0) + 1

    def _in_series(i: int) -> bool:
        cls = numbering[i]
        return cls is not None and series_count.get(cls.series_key(), 0) >= 2

    strong_cache: dict[int, str | None] = {}

    def _strong(i: int) -> str | None:
        if i not in strong_cache:
            strong_cache[i] = strong_body(records[i].text)
        return strong_cache[i]

    def _short(i: int) -> bool:
        # Candidate shortness reuses the strong-body length cap.
        try:
            cap = int(
                os.getenv("DOCX_SMART_HEADING_MAX_CHARS", "")
                or DEFAULT_DOCX_SMART_HEADING_MAX_CHARS
            )
        except ValueError:
            cap = DEFAULT_DOCX_SMART_HEADING_MAX_CHARS
        return guardrails.weighted_char_length(records[i].text.strip()) <= cap

    def _title_short(i: int) -> bool:
        from .title_block import TITLE_LINE_MAX_WEIGHTED_CHARS

        return (
            guardrails.weighted_char_length(records[i].text.strip())
            <= TITLE_LINE_MAX_WEIGHTED_CHARS
        )

    # Centered-companion channel: base-shape lines grouped into runs
    # (consecutive without an intervening body paragraph); runs longer than
    # _CENTER_RUN_MAX lose the channel; companions must come from a
    # DIFFERENT run (adjacent centered lines are never companions).
    centered_shape: dict[int, bool] = {}
    for i in para_indices:
        rec = records[i]
        centered_shape[i] = (
            rec.alignment == "center"
            and _title_short(i)
            and _strong(i) is None
            and numbering[i] is None
            and caption_veto(records[i].text) is None
        )
    runs: list[list[int]] = []
    current_run: list[int] = []
    for i in para_indices:
        if centered_shape[i]:
            current_run.append(i)
        elif records[i].kind == "para" and _record_weight(records[i]) > 0:
            if current_run:
                runs.append(current_run)
                current_run = []
    if current_run:
        runs.append(current_run)
    run_of: dict[int, int] = {}
    for ridx, run in enumerate(runs):
        for i in run:
            run_of[i] = ridx

    def _centered_channel(i: int) -> bool:
        if not centered_shape.get(i):
            return False
        my_run = run_of.get(i)
        if my_run is None or len(runs[my_run]) > _CENTER_RUN_MAX:
            return False
        my_size = _effective_size(records[i])
        for ridx, run in enumerate(runs):
            if ridx == my_run or len(run) > _CENTER_RUN_MAX:
                continue
            for j in run:
                if _effective_size(records[j]) == my_size:
                    return True
        return False

    # Weak-signal companions (P2): count of same-size weak-tier paragraphs.
    weak_size_count: dict[float, int] = {}
    if fs is not None:
        for i in para_indices:
            size = _effective_size(records[i])
            if size is not None and size == fs + 0.5:
                weak_size_count[size] = weak_size_count.get(size, 0) + 1

    decisions: list[HeadingDecision] = []
    admitted: set[int] = set()

    for i in para_indices:
        rec = records[i]
        text = rec.text
        size = _effective_size(rec)
        cls = numbering[i]
        rule: str | None = None

        caption = caption_veto(text)
        if caption is not None:
            continue  # P3: never a heading

        if rec.outline_level is not None:
            rule = "outline"
        elif fs is None or size is None:
            rule = None
        elif high_conf:
            if size >= fs + 1.0:
                rule = "size_strong"
            elif size == fs + 0.5:
                if _in_series(i):
                    rule = "weak_plus_series"
                elif rec.all_bold and _short(i):
                    rule = "weak_plus_bold"
                elif _centered_channel(i):
                    rule = "weak_plus_center"
                elif weak_size_count.get(size, 0) >= 2:
                    rule = "weak_pair"  # P2 companions
            elif size == fs:
                if _in_series(i):
                    rule = "base_series"
                elif rec.all_bold and _short(i):
                    rule = "base_bold"
                elif _centered_channel(i):
                    rule = "base_center"
            # size < fs without outline: never a heading (§2.2.2 necessary
            # condition under high confidence)
        else:
            # Low confidence (CB5 / CB1): no size tier stands alone; require
            # size >= fs AND a composite signal.
            if size >= fs:
                if _in_series(i):
                    rule = "lowconf_series"
                elif rec.all_bold and _short(i):
                    rule = "lowconf_bold"
                elif _centered_channel(i):
                    rule = "lowconf_center"

        if rule is None:
            continue

        # Strong-body demotion at recognition time: unnumbered candidates
        # and chapter/clause-class numbered ones; other numbered styleKeys
        # defer to the post-merge sweep (§2.2.7).
        check_now = cls is None or cls.style_key in EARLY_STRONG_BODY_KEYS
        if check_now:
            reason = _strong(i)
            if reason is not None:
                if warnings is not None:
                    warnings["smart_strong_body_demotions"] = (
                        warnings.get("smart_strong_body_demotions", 0) + 1
                    )
                continue

        decision = HeadingDecision(
            record_index=i,
            text=text,
            is_heading=True,
            font_size_pt=size,
            outline_level=rec.outline_level,
            numbering=cls,
            centered=rec.alignment == "center",
            all_bold=rec.all_bold,
        )
        decision.note(rule)
        if i in veto_notes:
            decision.note(veto_notes[i])
        decisions.append(decision)
        admitted.add(i)

    non_empty = len(para_indices)
    density = (len(decisions) / non_empty) if non_empty else 0.0
    return GateResult(decisions=decisions, fs_base=fs_base, density=density)


def gate_with_cb1(
    records: Sequence[Any],
    indices: Sequence[int],
    *,
    fs_base: FsBase,
    baseline_density: float = 0.0,
    warnings: dict | None = None,
    **gate_kwargs: Any,
) -> GateResult:
    """Run the gate; on CB1 density overflow, re-estimate FS_base once by
    folding the candidates' dominant size into the body and re-gate with
    weak paths disabled. Still over → mark the breaker tripped (§2.3.3)."""
    density_max = _env_float("DOCX_SMART_DENSITY_MAX", DEFAULT_DOCX_SMART_DENSITY_MAX)
    result = gate_candidates(
        records, indices, fs_base=fs_base, warnings=warnings, **gate_kwargs
    )
    if result.density <= density_max:
        return result

    # CB1: the dominant "heading" size is body in disguise. Fold it in:
    # the new FS_base is the candidates' char-weighted dominant size when
    # larger than the current one.
    cand_pairs = [
        (d.font_size_pt, _record_weight(records[d.record_index]))
        for d in result.decisions
        if d.font_size_pt is not None
    ]
    cand_mode = compute_fs_base(cand_pairs).size_pt
    new_size = fs_base.size_pt
    if cand_mode is not None and (new_size is None or cand_mode > new_size):
        new_size = cand_mode
    reestimated = FsBase(
        size_pt=new_size,
        dominant_ratio=fs_base.dominant_ratio,
        confidence_high=fs_base.confidence_high,
    )
    if warnings is not None:
        warnings["smart_cb1_reestimated"] = warnings.get("smart_cb1_reestimated", 0) + 1
    logger.warning(
        "[smart_heading] CB1 heading-density %.0f%% exceeded %.0f%%; "
        "re-estimated FS_base to %s and disabled weak signal paths",
        result.density * 100,
        density_max * 100,
        new_size,
    )
    second = gate_candidates(
        records,
        indices,
        fs_base=reestimated,
        warnings=warnings,
        force_low_confidence=True,
        **gate_kwargs,
    )
    second.cb1_reestimated = True
    threshold = max(density_max, baseline_density)
    if second.density > threshold:
        second.cb1_tripped = True
        if warnings is not None:
            warnings["smart_cb1_tripped"] = warnings.get("smart_cb1_tripped", 0) + 1
    return second


# ---------------------------------------------------------------------------
# step 2 — pure font-size leveling
# ---------------------------------------------------------------------------


def assign_levels_by_size(decisions: list[HeadingDecision]) -> None:
    """Assign levels from size bands (§2.2.5 step 2), in place.

    Bands are the distinct effective sizes, descending; each band expands
    into consecutive levels: centered-unnumbered first (shallowest), then
    the numbering classes — non-MultiLevelNum keys ordered by (priority,
    unit sub-order) on one track while MultiLevelNum raw levels advance an
    independent track anchored at the numbering base (collisions between
    the two tracks are legal) — and uncentered-unnumbered last (deepest).
    The next band starts one below the previous band's deepest level.
    """
    if not decisions:
        return
    sized = [d for d in decisions if d.font_size_pt is not None]
    unsized = [d for d in decisions if d.font_size_pt is None]
    bands = sorted({d.font_size_pt for d in sized}, reverse=True)

    next_level = 1
    band_levels: dict[float, dict[str, Any]] = {}
    for band in bands:
        members = [d for d in sized if d.font_size_pt == band]
        has_centered_plain = any(d.centered and d.numbering is None for d in members)
        has_uncentered_plain = any(
            (not d.centered) and d.numbering is None for d in members
        )
        numbered = [d for d in members if d.numbering is not None]

        level_map: dict[str, Any] = {}
        cursor = next_level
        if has_centered_plain:
            level_map["centered_plain"] = cursor
            cursor += 1

        # Numbering classes present in this band, ordered by
        # (priority, unit sub-order); MultiLevelNum occupies ONE slot on
        # this track while its raw levels advance independently.
        class_keys: list[tuple] = []
        seen_keys: set[tuple] = set()
        for d in numbered:
            cls = d.numbering
            if cls.style_key == MULTI_LEVEL_NUM:
                key = (MULTI_LEVEL_NUM,)
            else:
                key = (cls.style_key, cls.unit)
            if key not in seen_keys:
                seen_keys.add(key)
                class_keys.append(key)

        def _class_sort(key: tuple):
            from .style_key import STYLE_KEY_PRIORITY

            style = key[0]
            rank = unit_rank(style, key[1]) if len(key) > 1 else None
            return (STYLE_KEY_PRIORITY[style], rank if rank is not None else 99)

        class_keys.sort(key=_class_sort)

        numbering_base = cursor
        class_level: dict[tuple, int] = {}
        for offset, key in enumerate(class_keys):
            class_level[key] = numbering_base + offset
        cursor = numbering_base + len(class_keys) if class_keys else cursor

        mln_raws = sorted(
            {
                d.numbering.raw_level
                for d in numbered
                if d.numbering.style_key == MULTI_LEVEL_NUM
                and d.numbering.raw_level is not None
            }
        )
        mln_base_level = class_level.get((MULTI_LEVEL_NUM,))
        mln_raw_level: dict[int, int] = {}
        if mln_base_level is not None and mln_raws:
            min_raw = mln_raws[0]
            for raw in mln_raws:
                mln_raw_level[raw] = mln_base_level + (raw - min_raw)
            cursor = max(cursor, max(mln_raw_level.values()) + 1)

        if has_uncentered_plain:
            level_map["uncentered_plain"] = cursor
            cursor += 1

        band_levels[band] = {
            "map": level_map,
            "classes": class_level,
            "mln": mln_raw_level,
        }
        next_level = cursor

    for d in sized:
        info = band_levels[d.font_size_pt]
        cls = d.numbering
        if cls is None:
            key = "centered_plain" if d.centered else "uncentered_plain"
            d.level = info["map"][key]
        elif cls.style_key == MULTI_LEVEL_NUM and cls.raw_level in info["mln"]:
            d.level = info["mln"][cls.raw_level]
        elif cls.style_key == MULTI_LEVEL_NUM:
            d.level = info["classes"][(MULTI_LEVEL_NUM,)]
        else:
            d.level = info["classes"][(cls.style_key, cls.unit)]
    # Size-traceless candidates park at the deepest assigned level.
    if unsized:
        deepest = max((d.level or 1) for d in sized) if sized else 1
        for d in unsized:
            d.level = deepest


# ---------------------------------------------------------------------------
# step 3 — top-level backfill
# ---------------------------------------------------------------------------

_BACKFILL_KEYS = (EN_NUM, CN_CHAPTER, EN_CHAPTER)


def backfill_top_level(
    decisions: list[HeadingDecision], *, warnings: dict | None = None
) -> None:
    """Absorb a parent numbering class as MultiLevelNum raw level 1 (§2.2.5
    step 3), in place. Runs per main-title scope (callers pass decisions of
    one scope). No-op without multi-level numbering."""
    mln = [
        d
        for d in decisions
        if d.numbering is not None and d.numbering.style_key == MULTI_LEVEL_NUM
    ]
    if not mln:
        return
    min_raw = min(
        (d.numbering.raw_level for d in mln if d.numbering.raw_level is not None),
        default=None,
    )
    if min_raw is None:
        return
    shallowest = [d for d in mln if d.numbering.raw_level == min_raw]
    # Size threshold: the mode of the shallowest-raw sizes; ties toward the
    # SMALLER size (spec: 以字号众数最小者为准).
    size_weights: dict[float, int] = {}
    for d in shallowest:
        if d.font_size_pt is not None:
            size_weights[d.font_size_pt] = size_weights.get(d.font_size_pt, 0) + 1
    if not size_weights:
        return
    threshold = min(
        (s for s, w in size_weights.items() if w == max(size_weights.values())),
    )
    shallow_level = min(
        (d.level for d in shallowest if d.level is not None), default=None
    )

    # Group ALL parent-class headings; the size threshold is one of two
    # admission channels below (ordinal linkage can waive it — parents typed
    # smaller than their children are a real-world anomaly, §2.2.5 step 3).
    groups: dict[tuple, list[HeadingDecision]] = {}
    for d in decisions:
        cls = d.numbering
        if cls is not None and cls.style_key in _BACKFILL_KEYS:
            groups.setdefault(cls.series_key(), []).append(d)
    if not groups:
        return

    def _ordinal_linkage(members: list[HeadingDecision]) -> int:
        """Count parent ordinals whose scope holds top-value-matching
        MultiLevelNum members; 0 on any counter-example."""
        ordered = sorted(members, key=lambda d: d.record_index)
        linked = set()
        for pos, parent in enumerate(ordered):
            n = parent.numbering.ordinal
            if n is None:
                continue
            scope_start = parent.record_index
            scope_end = (
                ordered[pos + 1].record_index
                if pos + 1 < len(ordered)
                else float("inf")
            )
            tops = {
                d.numbering.top_ordinal
                for d in mln
                if scope_start < d.record_index < scope_end
                and d.numbering.top_ordinal is not None
            }
            if not tops:
                continue
            if tops == {n}:
                linked.add(n)
            else:
                return 0  # counter-example: foreign top value in scope
        return len(linked)

    from .style_key import STYLE_KEY_PRIORITY

    # Two admission channels per class: size threshold OR ≥2 ordinal-linkage
    # pairs (waives the size gate). Exactly one linked pair never waives —
    # too weak, surfaced as a warning.
    eligible: list[tuple[tuple, list[HeadingDecision], int]] = []
    for key, members in groups.items():
        sizes = [d.font_size_pt for d in members if d.font_size_pt is not None]
        size_ok = bool(sizes) and max(sizes) >= threshold
        linked = _ordinal_linkage(members)
        if size_ok or linked >= 2:
            eligible.append((key, members, linked))
        elif linked == 1:
            if warnings is not None:
                warnings["smart_backfill_single_linkage"] = (
                    warnings.get("smart_backfill_single_linkage", 0) + 1
                )
            logger.warning(
                "[smart_heading] top-level backfill: only one ordinal "
                "linkage pair for %s — size threshold not waived",
                key,
            )
    if not eligible:
        return

    def _preference(item):
        key, members, linked = item
        max_size = max((d.font_size_pt or 0.0) for d in members)
        return (
            0 if (linked >= 2 and key[0] == EN_NUM) else 1,
            0 if linked >= 2 else 1,
            STYLE_KEY_PRIORITY[key[0]],
            -max_size,
        )

    eligible.sort(key=_preference)
    _key, members, _linked = eligible[0]

    from dataclasses import replace as _replace

    for d in members:
        d.numbering = _replace(
            d.numbering,
            style_key=MULTI_LEVEL_NUM,
            raw_level=1,
            top_ordinal=d.numbering.ordinal,
        )
        d.note("backfill_top_level")
        if shallow_level is not None and d.level is not None:
            if d.level >= shallow_level:
                new_level = max(1, shallow_level - 1)
                if shallow_level - 1 < 1 and warnings is not None:
                    warnings["smart_backfill_cannot_raise"] = (
                        warnings.get("smart_backfill_cannot_raise", 0) + 1
                    )
                if new_level != d.level:
                    d.level = new_level


# ---------------------------------------------------------------------------
# step 4 — same-series level alignment
# ---------------------------------------------------------------------------


def _collect_series_group(
    decisions: list[HeadingDecision], start_pos: int
) -> list[int]:
    """Open-interval members of the series starting at ``start_pos``.

    Walk forward from the series head: same-key headings join; any heading
    STRICTLY shallower than every current member closes the interval
    (level returned to an ancestor scope); title blocks (level 0) are hard
    boundaries. Deeper/equal headings of other kinds are allowed inside.
    """
    head = decisions[start_pos]
    key = head.numbering.series_key()
    group = [start_pos]
    min_level = head.level if head.level is not None else 1
    for pos in range(start_pos + 1, len(decisions)):
        d = decisions[pos]
        if d.is_title_block or d.level == 0:
            break
        if d.numbering is not None and d.numbering.series_key() == key:
            group.append(pos)
            if d.level is not None:
                min_level = min(min_level, d.level)
            continue
        if d.level is not None and d.level < min_level:
            break
    return group


def _shift_subtree(
    decisions: list[HeadingDecision], pos: int, old_level: int, delta: int
) -> None:
    """Shift the heading at ``pos`` by ``delta`` and its subtree with it."""
    decisions[pos].level = decisions[pos].level + delta
    for k in range(pos + 1, len(decisions)):
        d = decisions[k]
        if d.level is None or d.level <= old_level or d.is_title_block:
            break
        d.level += delta


def align_numbering_series(
    decisions: list[HeadingDecision], *, skip_anchored: bool = False
) -> None:
    """§2.2.5 step 4: align every same-series numbering group to its level
    mode (ties toward the SHALLOWER level), shifting subtrees along, in
    place. Scanning is head-to-tail; each group aligns once.

    ``skip_anchored=True`` keeps outline-locked members fixed (used by the
    §2.2.8 smoothing pass: unanchored members align to the anchored mode).
    """
    aligned: set[int] = set()
    pos = 0
    while pos < len(decisions):
        d = decisions[pos]
        if d.numbering is None or pos in aligned or d.level is None or d.is_title_block:
            pos += 1
            continue
        group = _collect_series_group(decisions, pos)
        aligned.update(group)
        anchored_levels = [decisions[g].level for g in group if decisions[g].anchored]
        pool = (
            anchored_levels
            if (skip_anchored and anchored_levels)
            else [decisions[g].level for g in group]
        )
        weights: dict[int, int] = {}
        for lv in pool:
            weights[lv] = weights.get(lv, 0) + 1
        top = max(weights.values())
        mode = min(lv for lv, w in weights.items() if w == top)
        # Align members (deepest first so subtree walks see pre-shift levels
        # of later members consistently; document order within same depth).
        for g in group:
            member = decisions[g]
            if member.level == mode:
                continue
            if skip_anchored and member.anchored:
                continue
            old = member.level
            _shift_subtree(decisions, g, old, mode - old)
            member.note("series_align")
        pos += 1


# ---------------------------------------------------------------------------
# §2.2.6 — two-round physical-outline anchoring
# ---------------------------------------------------------------------------


def _all_series_groups(decisions: list[HeadingDecision]) -> list[list[int]]:
    """All same-series open-interval groups, in first-member order."""
    seen: set[int] = set()
    groups: list[list[int]] = []
    for pos, d in enumerate(decisions):
        if d.numbering is None or pos in seen or d.is_title_block:
            continue
        group = _collect_series_group(decisions, pos)
        seen.update(group)
        groups.append(group)
    return groups


def anchor_outline_levels(
    decisions: list[HeadingDecision], *, warnings: dict | None = None
) -> bool:
    """§2.2.6: re-anchor size-derived levels onto the physical outline.

    Round 1 — non-numbered outlined headings snap to ``outlineLvl + 1``;
    a numbered series with ≥1 outlined member snaps the WHOLE series to the
    mode of its members' outline levels (ties toward the shallower level;
    CB3 warns when fewer than half the members carry an outline but still
    propagates). Anchored headings record their pre-anchor level.

    Round 2 — every maximal run of unanchored headings between anchors is
    adjusted: the leading anchor's shift is followed by its immediate
    subtree (stopping at the first heading not deeper than the anchor's
    new level); when the trailing anchor moved SHALLOWER (R2 < R1), the
    remaining sub-window shifts with it — as a whole when it still holds
    levels ≥ R1, else just enough (max(0, L0 - R2 + 1)) to close the gap.
    A trailing anchor that moved deeper adjusts nothing. Levels floor at 1
    (a floored shift records a compression warning). Every heading ends
    the pass outline-locked.

    Returns False (and changes nothing) when no heading carries an outline.
    """
    if not any(d.outline_level is not None and not d.is_title_block for d in decisions):
        return False

    # --- round 1 -----------------------------------------------------------
    for d in decisions:
        if d.is_title_block or d.numbering is not None:
            continue
        if d.outline_level is not None:
            d.pre_anchor_level = d.level
            d.level = d.outline_level + 1
            d.anchored = True
            d.note("anchor_outline_direct")

    for group in _all_series_groups(decisions):
        members = [decisions[p] for p in group]
        outlined = [m for m in members if m.outline_level is not None]
        if not outlined:
            continue
        weights: dict[int, int] = {}
        for m in outlined:
            lv = m.outline_level + 1
            weights[lv] = weights.get(lv, 0) + 1
        top = max(weights.values())
        mode = min(lv for lv, w in weights.items() if w == top)
        if len(outlined) * 2 < len(members):
            if warnings is not None:
                warnings["smart_cb3_low_outline_ratio"] = (
                    warnings.get("smart_cb3_low_outline_ratio", 0) + 1
                )
            logger.warning(
                "[smart_heading] CB3: only %d/%d members of a numbering "
                "series carry a physical outline; propagating level %d anyway",
                len(outlined),
                len(members),
                mode,
            )
        for m in members:
            m.pre_anchor_level = m.level
            m.level = mode
            m.anchored = True
            m.note("anchor_outline_series")

    # --- round 2 -----------------------------------------------------------
    def _floor_shift(d: HeadingDecision, delta: int) -> None:
        new_level = d.level + delta
        if new_level < 1:
            new_level = 1
            if warnings is not None:
                warnings["smart_anchor_floor_compressions"] = (
                    warnings.get("smart_anchor_floor_compressions", 0) + 1
                )
        d.level = new_level

    seq = [d for d in decisions if not d.is_title_block and d.level is not None]
    pos = 0
    n = len(seq)
    while pos < n:
        if seq[pos].anchored:
            pos += 1
            continue
        window_start = pos
        window_end = pos
        while window_end < n and not seq[window_end].anchored:
            window_end += 1
        window = seq[window_start:window_end]
        front = seq[window_start - 1] if window_start > 0 else None
        back = seq[window_end] if window_end < n else None

        cut = 0  # boundary between follow-zone and the trailing sub-window
        if front is not None and front.anchor_delta != 0:
            delta = front.anchor_delta
            for k, d in enumerate(window):
                if d.level <= front.level:
                    break
                _floor_shift(d, delta)
                d.note("anchor_follow_front")
                cut = k + 1

        sub = window[cut:]
        if back is not None and sub:
            r1 = (
                back.pre_anchor_level
                if back.pre_anchor_level is not None
                else back.level
            )
            r2 = back.level
            if r2 < r1:  # trailing anchor moved shallower
                if any(d.level >= r1 for d in sub):
                    delta = r2 - r1
                else:
                    deepest = max(d.level for d in sub)
                    delta = -max(0, deepest - r2 + 1)
                if delta:
                    for d in sub:
                        _floor_shift(d, delta)
                        d.note("anchor_follow_back")

        for d in window:
            d.anchored = True
        pos = window_end
    return True

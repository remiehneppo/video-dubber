from __future__ import annotations

import math
import re
import textwrap
from dataclasses import dataclass
from typing import Any

from dubber.core.models import SubtitleConfig

_DANGLING_EN_ENDINGS = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "of",
        "to",
        "for",
        "with",
        "by",
        "as",
        "in",
        "on",
        "at",
        "from",
        "is",
        "are",
        "was",
        "were",
        "that",
        "which",
        "who",
        "where",
        "when",
    }
)

_EN_CONJUNCTIONS = frozenset(
    {"and", "but", "or", "so", "because", "while", "which", "where", "when", "if", "although", "though"}
)

_VI_CONJUNCTIONS = frozenset(
    {"và", "nhưng", "hoặc", "vì", "nên", "thì", "mà", "để", "rằng", "tuy", "nếu", "khi", "còn"}
)

_DANGLING_VI_ENDINGS = frozenset(
    {
        "và",
        "hoặc",
        "là",
        "của",
        "cho",
        "với",
        "trong",
        "ở",
        "về",
        "các",
        "những",
        "một",
        "như",
        "từ",
        "đến",
        "bằng",
        "trên",
        "dưới",
        "theo",
        "hay",
        "bị",
        "được",
        "đã",
        "đang",
        "sẽ",
        "không",
        "rất",
        "hơi",
        "quá",
        "thật",
        "mỗi",
        "mọi",
    }
)

_ALL_DANGLING_ENDINGS = _DANGLING_EN_ENDINGS | _DANGLING_VI_ENDINGS


@dataclass(frozen=True)
class SubtitleCue:
    start_ms: int
    end_ms: int
    source_text: str
    translation_text: str


def build_spoken_subtitle_cues(
    spoken: dict[str, Any],
    words: list[dict[str, Any]] | None = None,
    config: SubtitleConfig | None = None,
) -> list[SubtitleCue]:
    """Build balanced subtitle cues from TTS-accepted cues and optional word timestamps."""
    cfg = config or SubtitleConfig()
    valid_words = _valid_words(words)
    raw_items = [item for item in spoken.get("cues", []) if isinstance(item, dict)]
    cues: list[SubtitleCue] = []
    source_chars_budget = max(24, int(cfg.max_chars_per_line * 2.2))
    translation_chars_budget = max(24, int(cfg.max_chars_per_line * 2.0))

    for index, item in enumerate(raw_items):
        start_ms = int(item.get("original_start_ms", item.get("target_start_ms", 0)))
        orig_end_ms = int(item.get("original_end_ms", item.get("target_end_ms", start_ms)))
        target_end_ms = int(item.get("target_end_ms", orig_end_ms))
        end_ms = max(start_ms + 1, orig_end_ms, target_end_ms)
        if index + 1 < len(raw_items):
            next_start_ms = int(
                raw_items[index + 1].get("original_start_ms", raw_items[index + 1].get("target_start_ms", end_ms))
            )
            if next_start_ms > start_ms:
                end_ms = min(end_ms, next_start_ms)

        source_raw = _clean_hyphen_spacing(str(item.get("source_text", "")))
        display_raw = re.sub(r"\s+", " ", str(item.get("display_text") or item.get("final_text") or "")).strip()
        if not source_raw and not display_raw:
            continue

        cue_words = [
            w for w in valid_words if start_ms <= (int(w["start_ms"]) + int(w["end_ms"])) / 2.0 <= orig_end_ms
        ]
        duration_ms = end_ms - start_ms
        needs_split = (
            duration_ms > cfg.max_cue_duration_ms
            or len(source_raw) > source_chars_budget
            or len(display_raw) > translation_chars_budget
        )

        if cue_words and needs_split:
            word_groups = _split_words_optimal(
                cue_words,
                min_dur_ms=cfg.min_cue_duration_ms,
                max_dur_ms=cfg.max_cue_duration_ms,
                source_chars_budget=source_chars_budget,
                translation_chars_len=len(display_raw),
                translation_chars_budget=translation_chars_budget,
            )
            tr_parts = _split_translation_for_groups(display_raw, word_groups)
            for g_idx, (group, tr_part) in enumerate(zip(word_groups, tr_parts)):
                g_start = int(group[0]["start_ms"])
                g_end = int(group[-1]["end_ms"])
                if g_idx == 0:
                    g_start = min(g_start, start_ms)
                if g_idx == len(word_groups) - 1:
                    g_end = max(g_end, end_ms)
                else:
                    next_g_start = int(word_groups[g_idx + 1][0]["start_ms"])
                    g_end = min(max(g_start + 1, g_end), max(g_start + 1, next_g_start))
                src_part = _clean_hyphen_spacing(" ".join(str(w["text"]) for w in group))
                cues.append(
                    SubtitleCue(
                        start_ms=g_start,
                        end_ms=max(g_start + 1, g_end),
                        source_text=src_part,
                        translation_text=tr_part,
                    )
                )
        elif needs_split:
            cues.extend(
                _split_text_without_words(
                    start_ms=start_ms,
                    end_ms=end_ms,
                    source_text=source_raw,
                    translation_text=display_raw,
                    config=cfg,
                )
            )
        else:
            cues.append(
                SubtitleCue(
                    start_ms=start_ms,
                    end_ms=max(start_ms + 1, end_ms),
                    source_text=source_raw,
                    translation_text=display_raw,
                )
            )
    return cues


def build_subtitle_cues(
    transcript: dict[str, Any],
    translated: dict[str, Any],
    config: SubtitleConfig,
) -> list[SubtitleCue]:
    translations_by_id = {
        str(segment.get("segment_id")): str(segment.get("display_text") or segment.get("vi_text") or "").strip()
        for segment in translated.get("segments", [])
        if isinstance(segment, dict)
    }
    segments = [s for s in transcript.get("segments", []) if isinstance(s, dict)]
    cues: list[SubtitleCue] = []
    for idx, segment in enumerate(segments):
        segment_id = str(segment.get("segment_id", ""))
        source_text = _clean_hyphen_spacing(str(segment.get("source_text", "")))
        translation_text = translations_by_id.get(segment_id, "")
        if not source_text and not translation_text:
            continue
        segment_cues = _split_segment_cues(
            segment,
            source_text=source_text,
            translation_text=translation_text,
            config=config,
        )
        if idx + 1 < len(segments) and segment_cues:
            next_start = int(segments[idx + 1].get("start_ms", segment_cues[-1].end_ms))
            last = segment_cues[-1]
            if last.end_ms > next_start > last.start_ms:
                segment_cues[-1] = SubtitleCue(
                    start_ms=last.start_ms,
                    end_ms=next_start,
                    source_text=last.source_text,
                    translation_text=last.translation_text,
                )
        cues.extend(segment_cues)
    return cues


def render_ass(
    cues: list[SubtitleCue],
    config: SubtitleConfig,
    *,
    video_width: int,
    video_height: int,
) -> str:
    play_res_x = max(1, int(video_width))
    play_res_y = max(1, int(video_height))
    font_size = max(10, int(play_res_y * config.font_size_ratio))
    src_font_size = max(9, int(round(font_size * 0.84)))
    margin_v = max(4, int(play_res_y * config.bottom_margin_ratio))
    max_subtitle_height = max(1, int(play_res_y * config.max_height_ratio))

    back_colour = _ass_alpha_black(config.background_opacity)
    has_box = config.background_opacity > 0.0
    border_style = 3 if has_box else 1
    box_padding = max(1, int(round(font_size * 0.18)))
    outline_val = box_padding if has_box else max(1, int(round(font_size * 0.10)))
    shadow_val = 0 if has_box else max(0, int(round(font_size * 0.08)))
    outline_colour = back_colour if has_box else "&H80000000"
    margin_h = max(12, int(round(play_res_x * 0.02)))

    # Clamp max chars per line against horizontal screen bounds to prevent edge clipping
    safe_screen_width = max(40.0, play_res_x * 0.86)
    char_width_est = max(1.0, font_size * 0.50)
    screen_char_cap = max(12, int(safe_screen_width / char_width_est))
    effective_max_chars = min(max(8, int(config.max_chars_per_line)), screen_char_cap)
    src_screen_char_cap = max(12, int(safe_screen_width / max(1.0, src_font_size * 0.50)))

    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {play_res_x}",
        f"PlayResY: {play_res_y}",
        "ScaledBorderAndShadow: yes",
        "WrapStyle: 0",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Bilingual,{config.font_family},{font_size},&H00FFFFFF,&H00FFFFFF,{outline_colour},{back_colour},0,0,0,0,100,100,0,0,{border_style},{outline_val},{shadow_val},2,{margin_h},{margin_h},{margin_v},1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    for cue in cues:
        src_clean = _clean_hyphen_spacing(cue.source_text) if config.source_enabled else ""
        tr_clean = re.sub(r"\s+", " ", cue.translation_text).strip() if config.translation_enabled else ""
        if not src_clean and not tr_clean:
            continue

        bilingual = bool(src_clean and tr_clean)
        src_chars_limit = (
            min(src_screen_char_cap, max(8, int(round(effective_max_chars / 0.84))))
            if bilingual
            else effective_max_chars
        )
        tr_chars_limit = effective_max_chars

        src_lines = _balanced_wrap(src_clean, src_chars_limit) if src_clean else []
        tr_lines = _balanced_wrap(tr_clean, tr_chars_limit) if tr_clean else []

        active_src_fs = src_font_size if bilingual else font_size
        est_height = (len(src_lines) * active_src_fs + len(tr_lines) * font_size) * 1.05 + (outline_val * 2)

        cur_font_size = font_size
        cur_src_font_size = active_src_fs
        if est_height > max_subtitle_height:
            scale = max_subtitle_height / max(1.0, est_height)
            cur_font_size = max(8, int(font_size * scale))
            cur_src_font_size = max(7, int(active_src_fs * scale))

        text_elements: list[str] = []
        if src_lines:
            src_escaped = r"\N".join(_escape_ass_text(line) for line in src_lines)
            if bilingual:
                text_elements.append(f"{{\\c&H0080E6FF&\\fs{cur_src_font_size}}}{src_escaped}")
            else:
                text_elements.append(f"{{\\c&H00FFFFFF&\\fs{cur_font_size}}}{src_escaped}")

        if tr_lines:
            tr_escaped = r"\N".join(_escape_ass_text(line) for line in tr_lines)
            if bilingual:
                text_elements.append(f"{{\\c&H00FFFFFF&\\fs{cur_font_size}\\b1}}{tr_escaped}")
            else:
                text_elements.append(f"{{\\c&H00FFFFFF&\\fs{cur_font_size}}}{tr_escaped}")

        text = r"\N".join(text_elements)
        lines.append(
            "Dialogue: 0,"
            f"{_format_ass_time(cue.start_ms)},{_format_ass_time(cue.end_ms)},"
            f"Bilingual,,0,0,0,,{{\\an2\\q2\\pos({play_res_x // 2},{play_res_y - margin_v})\\pbo0}}{text}"
        )
    lines.append("")
    lines.append(f"; MaxSubtitleHeight: {max_subtitle_height}")
    return "\n".join(lines)


def _split_segment_cues(
    segment: dict[str, Any],
    *,
    source_text: str,
    translation_text: str,
    config: SubtitleConfig,
) -> list[SubtitleCue]:
    start_ms = int(segment.get("start_ms", 0))
    end_ms = max(start_ms + config.min_cue_duration_ms, int(segment.get("end_ms", start_ms)))
    words = _valid_words(segment.get("words"))
    source_chars_budget = max(24, int(config.max_chars_per_line * 2.2))
    translation_chars_budget = max(24, int(config.max_chars_per_line * 2.0))
    needs_split = (
        end_ms - start_ms > config.max_cue_duration_ms
        or len(source_text) > source_chars_budget
        or len(translation_text) > translation_chars_budget
    )
    if not words or not needs_split:
        return [
            SubtitleCue(
                start_ms=start_ms,
                end_ms=end_ms,
                source_text=source_text,
                translation_text=translation_text,
            )
        ]

    word_groups = _split_words_optimal(
        words,
        min_dur_ms=config.min_cue_duration_ms,
        max_dur_ms=config.max_cue_duration_ms,
        source_chars_budget=source_chars_budget,
        translation_chars_len=len(translation_text),
        translation_chars_budget=translation_chars_budget,
    )
    translation_parts = _split_translation_for_groups(translation_text, word_groups)
    cues: list[SubtitleCue] = []
    for index, group in enumerate(word_groups):
        cue_start = int(group[0]["start_ms"])
        cue_end = max(cue_start + config.min_cue_duration_ms, int(group[-1]["end_ms"]))
        cue_end = min(cue_end, end_ms, cue_start + config.max_cue_duration_ms)
        if index + 1 < len(word_groups):
            next_start = int(word_groups[index + 1][0]["start_ms"])
            if next_start > cue_start:
                cue_end = min(cue_end, next_start)
        cues.append(
            SubtitleCue(
                start_ms=cue_start,
                end_ms=max(cue_start + 1, cue_end),
                source_text=_clean_hyphen_spacing(" ".join(str(word["text"]).strip() for word in group)),
                translation_text=translation_parts[index] if index < len(translation_parts) else "",
            )
        )
    return cues


def _split_text_without_words(
    *,
    start_ms: int,
    end_ms: int,
    source_text: str,
    translation_text: str,
    config: SubtitleConfig,
) -> list[SubtitleCue]:
    total_dur = max(1, end_ms - start_ms)
    budget_chars = max(24, int(config.max_chars_per_line * 2.0))
    primary_text = translation_text or source_text
    k_dur = math.ceil(total_dur / max(1, config.max_cue_duration_ms))
    k_chars = math.ceil(len(primary_text) / budget_chars)
    max_possible = max(1, total_dur // max(1, config.min_cue_duration_ms))
    k_count = min(max_possible, max(k_dur, k_chars))
    if k_count <= 1:
        return [SubtitleCue(start_ms=start_ms, end_ms=end_ms, source_text=source_text, translation_text=translation_text)]

    src_parts = _split_text_evenly_by_clauses(source_text, k_count) if source_text else [""] * k_count
    tr_parts = _split_text_evenly_by_clauses(translation_text, k_count) if translation_text else [""] * k_count
    weights = [max(1, len(tr_parts[i] or src_parts[i])) for i in range(k_count)]
    total_weight = sum(weights)

    cues: list[SubtitleCue] = []
    cur_start = start_ms
    for i in range(k_count):
        if i == k_count - 1:
            cur_end = end_ms
        else:
            share = weights[i] / total_weight
            cur_end = min(end_ms - (k_count - 1 - i), cur_start + max(config.min_cue_duration_ms, round(total_dur * share)))
        if src_parts[i] or tr_parts[i]:
            cues.append(
                SubtitleCue(
                    start_ms=cur_start,
                    end_ms=max(cur_start + 1, cur_end),
                    source_text=src_parts[i],
                    translation_text=tr_parts[i],
                )
            )
        cur_start = cur_end
    return cues or [SubtitleCue(start_ms=start_ms, end_ms=end_ms, source_text=source_text, translation_text=translation_text)]


def _split_text_evenly_by_clauses(text: str, k_count: int) -> list[str]:
    text = text.strip()
    if k_count <= 1 or not text:
        return [text] * k_count
    sentences = _split_sentences(text)
    if len(sentences) == k_count:
        return sentences
    tokens = text.split()
    if len(tokens) <= k_count:
        return [text] + [""] * (k_count - 1)
    weights = [1.0 / k_count] * k_count
    return _snap_tokens_to_weights(tokens, weights)


def _valid_words(value: object) -> list[dict[str, object]]:
    if not isinstance(value, list):
        return []
    words: list[dict[str, object]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or item.get("word") or "").strip()
        if not text:
            continue
        try:
            start_ms = int(item["start_ms"])
            end_ms = int(item["end_ms"])
        except (KeyError, TypeError, ValueError):
            continue
        if end_ms <= start_ms:
            continue
        words.append({"text": text, "start_ms": start_ms, "end_ms": end_ms})
    return words


def _split_words_optimal(
    words: list[dict[str, object]],
    min_dur_ms: int,
    max_dur_ms: int,
    *,
    target_dur_ms: int | None = None,
    source_chars_budget: int = 132,
    translation_chars_len: int = 0,
    translation_chars_budget: int = 128,
) -> list[list[dict[str, object]]]:
    if not words:
        return []
    total_dur = int(words[-1]["end_ms"]) - int(words[0]["start_ms"])
    src_len = max(0, sum(len(str(w["text"]).strip()) + 1 for w in words) - 1)
    if (
        total_dur <= max_dur_ms
        and src_len <= source_chars_budget
        and translation_chars_len <= translation_chars_budget
    ):
        return [words]

    target_ms = target_dur_ms if target_dur_ms is not None else min(3600, max(min_dur_ms, int(max_dur_ms * 0.8)))
    k_dur = max(1, round(total_dur / max(1, target_ms)))
    if total_dur > max_dur_ms:
        k_dur = max(k_dur, math.ceil(total_dur / max(1, max_dur_ms)))
    k_src = math.ceil(src_len / max(1, source_chars_budget))
    k_tr = math.ceil(translation_chars_len / max(1, translation_chars_budget)) if translation_chars_len > 0 else 1
    max_possible_k = max(1, total_dur // max(1, min_dur_ms)) if min_dur_ms > 0 else len(words)

    k_desired = max(k_dur, k_src, k_tr)
    if k_desired <= 1 and (total_dur > max_dur_ms or src_len > source_chars_budget or translation_chars_len > translation_chars_budget):
        k_desired = 2
    k_target = min(len(words), max(1, min(k_desired, max(k_dur, max_possible_k))))
    if k_target <= 1:
        return [words]

    candidates = [k_target]
    if k_target + 1 <= len(words):
        candidates.append(k_target + 1)
    if k_target - 1 >= 2:
        candidates.append(k_target - 1)

    for k_try in candidates:
        groups = _dp_partition_words(words, k_try, min_dur_ms=min_dur_ms, max_dur_ms=max_dur_ms, target_ms=target_ms)
        if groups is not None:
            return groups

    # Greedy fallback if strict bounds have no feasible partition
    groups = []
    current: list[dict[str, object]] = []
    for word in words:
        if not current:
            current = [word]
            continue
        cand_dur = int(word["end_ms"]) - int(current[0]["start_ms"])
        cur_dur = int(current[-1]["end_ms"]) - int(current[0]["start_ms"])
        if cand_dur > max_dur_ms and cur_dur >= min_dur_ms:
            groups.append(current)
            current = [word]
        else:
            current.append(word)
    if current:
        if groups and (int(current[-1]["end_ms"]) - int(current[0]["start_ms"]) < min_dur_ms):
            merged_dur = int(current[-1]["end_ms"]) - int(groups[-1][0]["start_ms"])
            if merged_dur <= max_dur_ms * 1.25:
                groups[-1].extend(current)
            else:
                groups.append(current)
        else:
            groups.append(current)
    return groups


def _dp_partition_words(
    words: list[dict[str, object]],
    k_count: int,
    *,
    min_dur_ms: int,
    max_dur_ms: int,
    target_ms: int,
) -> list[list[dict[str, object]]] | None:
    n = len(words)
    if n < k_count or k_count <= 0:
        return None

    dp: dict[tuple[int, int], float] = {(0, 0): 0.0}
    prev: dict[tuple[int, int], int] = {}

    for k in range(1, k_count + 1):
        for i in range(k, n - (k_count - k) + 1):
            best_cost = math.inf
            best_p = -1
            for p_idx in range(k - 1, i):
                if (p_idx, k - 1) not in dp:
                    continue
                dur = int(words[i - 1]["end_ms"]) - int(words[p_idx]["start_ms"])
                if dur < min_dur_ms * 0.55 or dur > max_dur_ms * 1.25:
                    continue

                cost = ((dur - target_ms) / 1000.0) ** 2
                if dur < min_dur_ms:
                    cost += ((min_dur_ms - dur) / 200.0) ** 2 * 10.0
                if dur > max_dur_ms:
                    cost += ((dur - max_dur_ms) / 200.0) ** 2 * 12.0

                if i < n:
                    last_w = str(words[i - 1]["text"]).strip()
                    next_w = str(words[i]["text"]).strip()
                    gap = int(words[i]["start_ms"]) - int(words[i - 1]["end_ms"])
                    if last_w.endswith((".", "?", "!", ";")):
                        cost -= 8.0
                    elif last_w.endswith((",", ":", "—", "-")):
                        cost -= 5.0
                    elif gap >= 180:
                        cost -= 3.0
                    elif next_w.lower() in _EN_CONJUNCTIONS:
                        cost -= 2.0

                    if last_w.lower().rstrip(".,?!;:-") in _DANGLING_EN_ENDINGS:
                        cost += 6.0
                    if next_w.startswith("-") or last_w.endswith("-"):
                        cost += 12.0

                cand = dp[(p_idx, k - 1)] + cost
                if cand < best_cost:
                    best_cost = cand
                    best_p = p_idx

            if best_cost < math.inf:
                dp[(i, k)] = best_cost
                prev[(i, k)] = best_p

    if (n, k_count) not in dp:
        return None

    cuts: list[tuple[int, int]] = []
    curr_i, curr_k = n, k_count
    while curr_k > 0:
        p_idx = prev[(curr_i, curr_k)]
        cuts.append((p_idx, curr_i))
        curr_i = p_idx
        curr_k -= 1
    cuts.reverse()
    return [words[start:end] for start, end in cuts]


def _split_translation_for_groups(text: str, word_groups: list[list[dict[str, object]]]) -> list[str]:
    k_count = len(word_groups)
    if k_count == 0:
        return []
    text = text.strip()
    if not text:
        return [""] * k_count
    sentences = _split_sentences(text)
    if len(sentences) == k_count:
        return sentences
    tr_words = text.split()
    if k_count == 1 or len(tr_words) <= 1:
        return [text] + [""] * (k_count - 1)
    if len(tr_words) < k_count:
        return tr_words + [""] * (k_count - len(tr_words))

    group_char_counts = [
        max(1, sum(len(str(w["text"]).strip()) + 1 for w in g)) for g in word_groups
    ]
    total_chars = sum(group_char_counts)
    weights = [count / total_chars for count in group_char_counts]
    return _snap_tokens_to_weights(tr_words, weights)


def _snap_tokens_to_weights(tokens: list[str], weights: list[float]) -> list[str]:
    k_count = len(weights)
    n = len(tokens)
    if k_count <= 1 or n <= 1:
        return [" ".join(tokens)] + [""] * (k_count - 1)

    cum_shares: list[float] = []
    accum = 0.0
    for w in weights[:-1]:
        accum += w
        cum_shares.append(accum)

    split_indices: list[int] = []
    start_pos = 0
    for k, share in enumerate(cum_shares):
        remaining_groups = k_count - 1 - k
        target_idx = max(start_pos + 1, min(n - remaining_groups, round(n * share)))
        window = max(2, int(n / (k_count * 2)))
        search_min = max(start_pos + 1, target_idx - window)
        search_max = min(n - remaining_groups, target_idx + window + 1)

        best_idx = target_idx
        best_score = (99, 999)
        for cand in range(search_min, search_max):
            prev_tok = tokens[cand - 1]
            curr_tok = tokens[cand] if cand < n else ""
            dist = abs(cand - target_idx)
            prio = 10
            if prev_tok.endswith((".", "?", "!", ";")):
                prio = 1
            elif prev_tok.endswith((",", ":", "—", "-")):
                prio = 2
            elif curr_tok.lower() in (_VI_CONJUNCTIONS | _EN_CONJUNCTIONS):
                prio = 3
            elif prev_tok.lower().rstrip(".,?!;:-") in _ALL_DANGLING_ENDINGS:
                prio = 20

            score = (prio, dist)
            if score < best_score:
                best_score = score
                best_idx = cand

        split_indices.append(best_idx)
        start_pos = best_idx

    parts: list[str] = []
    last = 0
    for idx in split_indices:
        parts.append(" ".join(tokens[last:idx]).strip())
        last = idx
    parts.append(" ".join(tokens[last:]).strip())
    return parts


def _split_sentences(text: str) -> list[str]:
    parts = [part.strip() for part in re.split(r"(?<=[.!?。！？])\s+", text.strip()) if part.strip()]
    return parts if parts else [text.strip()]


def _balanced_wrap(text: str, max_chars_per_line: int) -> list[str]:
    text = text.strip()
    max_chars = max(8, int(max_chars_per_line))
    if not text or len(text) <= max_chars:
        return [text] if text else []

    words = text.split()
    if len(words) <= 1:
        return [text]

    greedy_lines = textwrap.wrap(
        text,
        width=max_chars,
        break_long_words=False,
        break_on_hyphens=False,
    )
    target_lines = len(greedy_lines)
    if target_lines <= 1:
        return [text]

    n = len(words)
    if target_lines >= n:
        return greedy_lines

    ideal_len = len(text) / float(target_lines)
    word_lens = [len(w) for w in words]
    prefix = [0] * (n + 1)
    for idx, wl in enumerate(word_lens):
        prefix[idx + 1] = prefix[idx] + wl

    def line_len(i: int, j: int) -> int:
        return (prefix[j] - prefix[i]) + (j - i - 1)

    dp: dict[tuple[int, int], float] = {(0, 0): 0.0}
    prev: dict[tuple[int, int], int] = {}

    for line_idx in range(1, target_lines + 1):
        for j in range(line_idx, n - (target_lines - line_idx) + 1):
            best_cost = math.inf
            best_i = -1
            for i in range(line_idx - 1, j):
                if (i, line_idx - 1) not in dp:
                    continue
                ll = line_len(i, j)
                if ll > max_chars and j - i > 1:
                    continue
                cost = (ll - ideal_len) ** 2
                if j < n:
                    last_tok = words[j - 1]
                    if last_tok.endswith((",", ";", ":", ".", "!", "?", "—", "-")):
                        cost -= 30.0
                    elif last_tok.lower().rstrip(".,?!;:-") in _ALL_DANGLING_ENDINGS:
                        cost += 25.0
                if j - i == 1 and target_lines > 1:
                    cost += 200.0
                cand = dp[(i, line_idx - 1)] + cost
                if cand < best_cost:
                    best_cost = cand
                    best_i = i
            if best_cost < math.inf:
                dp[(j, line_idx)] = best_cost
                prev[(j, line_idx)] = best_i

    if (n, target_lines) not in dp:
        return greedy_lines or [text]

    splits: list[str] = []
    cur_j, cur_line = n, target_lines
    while cur_line > 0:
        cur_i = prev[(cur_j, cur_line)]
        splits.append(" ".join(words[cur_i:cur_j]))
        cur_j = cur_i
        cur_line -= 1
    splits.reverse()
    return splits


def _clean_hyphen_spacing(text: str) -> str:
    text = re.sub(r"(\w)\s+-([a-zA-Z0-9])", r"\1-\2", text)
    text = re.sub(r"([a-zA-Z0-9])- (\w)", r"\1-\2", text)
    text = re.sub(r"(\d)\s+\.(\d)", r"\1.\2", text)
    return re.sub(r"\s+", " ", text).strip()


def _escape_ass_text(text: str) -> str:
    return (
        text.replace("\\", r"\\")
        .replace("{", "(")
        .replace("}", ")")
        .replace("\n", " ")
        .strip()
    )


def _format_ass_time(ms: int) -> str:
    centiseconds = max(0, int(ms)) // 10
    hours, remainder = divmod(centiseconds, 360_000)
    minutes, remainder = divmod(remainder, 6_000)
    seconds, centiseconds = divmod(remainder, 100)
    return f"{hours}:{minutes:02d}:{seconds:02d}.{centiseconds:02d}"


def _ass_alpha_black(opacity: float) -> str:
    alpha = int(round((1.0 - min(1.0, max(0.0, opacity))) * 255))
    return f"&H{alpha:02X}000000"

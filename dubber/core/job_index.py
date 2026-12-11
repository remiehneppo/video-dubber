from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dubber.core.io import read_json, write_json_atomic
from dubber.core.job_metadata import (
    normalize_search_text,
    sanitize_job_title,
    sanitize_keywords,
    sanitize_notes,
    sanitize_tags,
    tokenize_search_query,
)

logger = logging.getLogger(__name__)

INDEX_FILENAME = "search_index.v1.json"
_MAX_CACHE_ENTRIES = 512

_INDEX_CACHE_LOCK = threading.Lock()
_INDEX_CACHE: dict[str, tuple[dict[str, str], str, dict[str, Any]]] = {}

_INDEXED_SOURCE_FILES = (
    "job_state.json",
    "config.resolved.json",
    "video_title.txt",
    "input/input_metadata.v1.json",
    "artifacts/transcript.v1.json",
    "artifacts/glossary.locked.json",
    "artifacts/glossary.draft.json",
    "artifacts/dubbing_cues.v3.json",
    "artifacts/dubbing_cues.v2.json",
    "artifacts/translated.v3.json",
    "artifacts/translated.v2.json",
)


@dataclass(frozen=True)
class SearchMatch:
    score: int
    match_source: str
    match_snippet: str


def _source_fingerprint(job_dir: Path) -> dict[str, str]:
    fingerprint: dict[str, str] = {}
    for rel in _INDEXED_SOURCE_FILES:
        candidate = job_dir / rel
        try:
            if candidate.is_file() and not candidate.is_symlink():
                st = candidate.stat()
                fingerprint[rel] = f"{st.st_mtime_ns}:{st.st_size}"
        except OSError as exc:
            logger.debug("stat failed for %s: %s", candidate, exc)
    return fingerprint


def _safe_read_json(path: Path) -> Any:
    if not path.is_file() or path.is_symlink():
        return None
    try:
        return read_json(path)
    except (OSError, ValueError) as exc:
        logger.debug("failed reading JSON %s: %s", path, exc)
        return None


def _safe_read_text(path: Path) -> str | None:
    if not path.is_file() or path.is_symlink():
        return None
    try:
        return sanitize_job_title(path.read_text(encoding="utf-8"))
    except OSError as exc:
        logger.debug("failed reading text %s: %s", path, exc)
        return None


def _extract_glossary(job_dir: Path) -> list[dict[str, str]]:
    for rel in ("artifacts/glossary.locked.json", "artifacts/glossary.draft.json"):
        payload = _safe_read_json(job_dir / rel)
        if not isinstance(payload, dict):
            continue
        raw_terms = payload.get("terms")
        if not isinstance(raw_terms, list):
            continue
        terms: list[dict[str, str]] = []
        for item in raw_terms:
            if not isinstance(item, dict):
                continue
            original = str(item.get("original") or "").strip()
            vietnamese = str(item.get("vietnamese") or "").strip()
            if original or vietnamese:
                terms.append({"original": original, "vietnamese": vietnamese})
        return terms
    return []


def _extract_transcript_segments(job_dir: Path) -> list[dict[str, Any]]:
    transcript = _safe_read_json(job_dir / "artifacts" / "transcript.v1.json")
    if not isinstance(transcript, dict):
        return []
    raw_segments = transcript.get("segments")
    if not isinstance(raw_segments, list):
        return []
    cues: list[dict[str, Any]] = []
    for seg in raw_segments:
        if not isinstance(seg, dict):
            continue
        text = str(seg.get("text") or seg.get("source_text") or "").strip()
        if not text:
            continue
        start_ms = seg.get("start_ms")
        cues.append({
            "start_ms": int(start_ms) if isinstance(start_ms, (int, float)) else 0,
            "source_text": text,
            "vi_text": "",
        })
    return cues


def _extract_cues(job_dir: Path) -> list[dict[str, Any]]:
    cues: list[dict[str, Any]] = []
    for rel in (
        "artifacts/dubbing_cues.v3.json",
        "artifacts/dubbing_cues.v2.json",
        "artifacts/translated.v3.json",
        "artifacts/translated.v2.json",
    ):
        payload = _safe_read_json(job_dir / rel)
        if not isinstance(payload, dict):
            continue
        items = payload.get("cues")
        if not isinstance(items, list):
            items = payload.get("semantic_units")
        if not isinstance(items, list):
            items = payload.get("segments")
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            source_text = str(
                item.get("source_text")
                or item.get("source_text_normalized")
                or item.get("source_text_raw")
                or ""
            ).strip()
            vi_text = str(
                item.get("display_text")
                or item.get("vi_text")
                or item.get("spoken_text")
                or ""
            ).strip()
            if not source_text and not vi_text:
                continue
            start_ms = item.get("start_ms")
            cues.append({
                "start_ms": int(start_ms) if isinstance(start_ms, (int, float)) else 0,
                "source_text": source_text,
                "vi_text": vi_text,
            })
        if cues:
            break

    transcript_cues = _extract_transcript_segments(job_dir)
    if not cues:
        return transcript_cues
    if transcript_cues and not any(cue.get("source_text") for cue in cues):
        cues.extend(transcript_cues)
    return cues


def _build_heuristic_summary(cues: list[dict[str, Any]]) -> str | None:
    vi_snippets = [str(cue.get("vi_text") or "").strip() for cue in cues if str(cue.get("vi_text") or "").strip()]
    snippets = vi_snippets if vi_snippets else [
        str(cue.get("source_text") or "").strip() for cue in cues if str(cue.get("source_text") or "").strip()
    ]
    if not snippets:
        return None
    combined = " ".join(snippets[:3]).strip()
    if not combined:
        return None
    if len(combined) > 220:
        cut = combined[:217].rsplit(" ", 1)[0] or combined[:217]
        return f"{cut}..."
    return combined


def _build_heuristic_keywords(glossary: list[dict[str, str]], domain: str) -> list[str]:
    candidates: list[object] = []
    for entry in glossary[:6]:
        if entry.get("vietnamese"):
            candidates.append(entry["vietnamese"])
        if entry.get("original"):
            candidates.append(entry["original"])
    if domain and domain.casefold() != "generic":
        candidates.append(domain)
    return list(sanitize_keywords(candidates))


def build_job_search_index(
    job_dir: Path,
    *,
    video_name: str | None = None,
    state: dict[str, Any] | None = None,
    fingerprint: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build an in-memory/on-disk searchable index payload for a job directory."""
    fp = fingerprint if fingerprint is not None else _source_fingerprint(job_dir)
    job_state = state if isinstance(state, dict) else _safe_read_json(job_dir / "job_state.json")
    if not isinstance(job_state, dict):
        job_state = {}
    resolved = _safe_read_json(job_dir / "config.resolved.json")
    if not isinstance(resolved, dict):
        resolved = {}
    input_meta = _safe_read_json(job_dir / "input" / "input_metadata.v1.json")
    if not isinstance(input_meta, dict):
        input_meta = {}

    resolved_video_name = sanitize_job_title(
        video_name
        or job_state.get("video_title")
        or _safe_read_text(job_dir / "video_title.txt")
        or input_meta.get("video_title")
        or Path(str(job_state.get("input_file") or "")).name
    ) or str(job_state.get("job_id") or job_dir.name)

    domain = str(resolved.get("domain") or "").strip()
    domain_profile = str(resolved.get("domain_profile") or "").strip()
    glossary = _extract_glossary(job_dir)
    cues = _extract_cues(job_dir)

    tags = list(sanitize_tags(job_state.get("tags")))
    raw_keywords = job_state.get("keywords")
    keywords = list(sanitize_keywords(raw_keywords if isinstance(raw_keywords, list) else None))
    heuristic_keywords = _build_heuristic_keywords(glossary, domain)
    content_summary = sanitize_notes(job_state.get("content_summary"))
    heuristic_summary = _build_heuristic_summary(cues)

    return {
        "schema_version": "1.0",
        "fingerprint": fp,
        "job_id": str(job_state.get("job_id") or job_dir.name),
        "video_name": resolved_video_name,
        "auto_title_vi": sanitize_job_title(job_state.get("auto_title_vi")) or "",
        "content_summary": content_summary or "",
        "heuristic_summary": heuristic_summary or "",
        "source_type": str(job_state.get("source_type") or input_meta.get("source_type") or "").strip(),
        "source_channel": sanitize_job_title(
            job_state.get("source_channel") or input_meta.get("source_channel")
        ) or "",
        "source_url": str(job_state.get("source_url") or input_meta.get("source_url") or "").strip(),
        "youtube_id": str(job_state.get("youtube_id") or input_meta.get("youtube_id") or "").strip(),
        "domain": domain,
        "domain_profile": domain_profile,
        "tags": tags,
        "keywords": keywords,
        "heuristic_keywords": heuristic_keywords,
        "notes": sanitize_notes(job_state.get("notes")) or "",
        "glossary": glossary,
        "cues": cues,
    }


def load_or_refresh_search_index(
    job_dir: Path,
    *,
    video_name: str | None = None,
    state: dict[str, Any] | None = None,
    write_disk: bool = True,
) -> dict[str, Any]:
    """Load the job's search index from memory/disk cache, rebuilding if stale."""
    fp = _source_fingerprint(job_dir)
    expected_name = sanitize_job_title(video_name) or ""
    cache_key = str(job_dir.resolve())

    with _INDEX_CACHE_LOCK:
        cached = _INDEX_CACHE.get(cache_key)
        if cached is not None:
            cached_fp, cached_name, cached_doc = cached
            if cached_fp == fp and (not expected_name or cached_name == expected_name):
                return cached_doc

    index_path = job_dir / "artifacts" / INDEX_FILENAME
    disk_doc = _safe_read_json(index_path)
    if (
        isinstance(disk_doc, dict)
        and disk_doc.get("schema_version") == "1.0"
        and disk_doc.get("fingerprint") == fp
        and (not expected_name or disk_doc.get("video_name") == expected_name)
    ):
        with _INDEX_CACHE_LOCK:
            _put_cache(cache_key, fp, str(disk_doc.get("video_name") or ""), disk_doc)
        return disk_doc

    doc = build_job_search_index(job_dir, video_name=video_name, state=state, fingerprint=fp)
    if write_disk and (job_dir / "artifacts").is_dir():
        try:
            write_json_atomic(index_path, doc)
        except OSError as exc:
            logger.debug("failed writing search index %s: %s", index_path, exc)
    with _INDEX_CACHE_LOCK:
        _put_cache(cache_key, fp, str(doc.get("video_name") or ""), doc)
    return doc


def _put_cache(key: str, fp: dict[str, str], name: str, doc: dict[str, Any]) -> None:
    if len(_INDEX_CACHE) >= _MAX_CACHE_ENTRIES and key not in _INDEX_CACHE:
        oldest_key = next(iter(_INDEX_CACHE))
        _INDEX_CACHE.pop(oldest_key, None)
    _INDEX_CACHE[key] = (fp, name, doc)


def _format_timestamp_ms(start_ms: int) -> str:
    total_sec = max(0, int(start_ms) // 1000)
    hours, rem = divmod(total_sec, 3600)
    minutes, seconds = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def _extract_snippet(text: str, tokens: list[str], max_len: int = 120) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_len:
        return cleaned
    lowered = cleaned.casefold()
    pos = -1
    for token in tokens:
        idx = lowered.find(token)
        if idx >= 0:
            pos = idx
            break
    if pos < 0:
        norm_text = normalize_search_text(cleaned)
        for token in tokens:
            idx = norm_text.find(token)
            if idx >= 0:
                pos = min(len(cleaned) - 1, int(idx * (len(cleaned) / max(1, len(norm_text)))))
                break
    if pos < 0:
        return cleaned[: max_len - 3].rstrip() + "..."
    half = max_len // 2
    start = max(0, pos - half)
    end = min(len(cleaned), start + max_len)
    if end == len(cleaned):
        start = max(0, end - max_len)
    snippet = cleaned[start:end].strip()
    if start > 0:
        snippet = "..." + snippet
    if end < len(cleaned):
        snippet = snippet + "..."
    return snippet


def _token_matches(token: str, norm_text: str, words: set[str]) -> bool:
    if len(token) <= 2:
        return token in words
    return token in norm_text


def match_job_index(index_doc: dict[str, Any], query: str) -> SearchMatch | None:
    """Match a multi-token query against all indexed job fields and return ranked match."""
    tokens = tokenize_search_query(query)
    if not tokens:
        return None

    candidates: list[tuple[int, str, str, str]] = []

    def add_field(weight: int, label: str, raw: str) -> None:
        raw_clean = raw.strip()
        if not raw_clean:
            return
        norm = normalize_search_text(raw_clean)
        if norm:
            candidates.append((weight, label, raw_clean, norm))

    add_field(100, "Tiêu đề", str(index_doc.get("video_name") or ""))
    add_field(95, "Tiêu đề VI", str(index_doc.get("auto_title_vi") or ""))
    add_field(75, "Kênh", str(index_doc.get("source_channel") or ""))
    add_field(75, "Thẻ", ", ".join(index_doc.get("tags") or []))
    add_field(70, "Lĩnh vực", " ".join(
        p for p in (str(index_doc.get("domain") or ""), str(index_doc.get("domain_profile") or "")) if p
    ))
    add_field(70, "Mã job", " ".join(
        p for p in (
            str(index_doc.get("job_id") or ""),
            str(index_doc.get("youtube_id") or ""),
            str(index_doc.get("source_url") or ""),
        ) if p
    ))
    add_field(65, "Từ khóa", ", ".join(index_doc.get("keywords") or []))
    add_field(55, "Tóm tắt", str(index_doc.get("content_summary") or ""))
    add_field(55, "Ghi chú", str(index_doc.get("notes") or ""))

    for term in index_doc.get("glossary") or []:
        if not isinstance(term, dict):
            continue
        orig = str(term.get("original") or "").strip()
        vi = str(term.get("vietnamese") or "").strip()
        display = f"{orig} → {vi}" if orig and vi else (orig or vi)
        add_field(50, "Thuật ngữ", display)

    for cue in index_doc.get("cues") or []:
        if not isinstance(cue, dict):
            continue
        ts = _format_timestamp_ms(int(cue.get("start_ms") or 0))
        vi_text = str(cue.get("vi_text") or "").strip()
        if vi_text:
            add_field(30, f"Bản dịch {ts}", vi_text)
        source_text = str(cue.get("source_text") or "").strip()
        if source_text:
            add_field(20, f"Transcript {ts}", source_text)

    if not candidates:
        return None

    combined_norm = " ".join(norm for _, _, _, norm in candidates)
    combined_words = set(combined_norm.split())
    if not all(_token_matches(token, combined_norm, combined_words) for token in tokens):
        return None

    best_rank: tuple[int, int, int] = (-1, -1, -1)
    best_weight = 0
    best_is_full = 0
    best_label = ""
    best_raw = ""
    matched_fields = 0
    for weight, label, raw, norm in candidates:
        field_words = set(norm.split())
        token_hits = sum(1 for token in tokens if _token_matches(token, norm, field_words))
        if token_hits == 0:
            continue
        matched_fields += 1
        is_full = 1 if token_hits == len(tokens) else 0
        rank = (is_full, weight, token_hits)
        if rank > best_rank:
            best_rank = rank
            best_weight = weight
            best_is_full = is_full
            best_label = label
            best_raw = raw

    total_score = best_weight + (25 if best_is_full else 0) + min(20, max(0, matched_fields - 1) * 4)
    return SearchMatch(
        score=total_score,
        match_source=best_label,
        match_snippet=_extract_snippet(best_raw, tokens),
    )

from __future__ import annotations

import logging
import re
import unicodedata
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dubber.core.enums import JobSourceType, JobTitleSource

logger = logging.getLogger(__name__)

_VIDEO_EXTENSION_RE = re.compile(r"\.(?:mp4|mov|mkv|webm|avi|m4v)$", re.IGNORECASE)
_CONTROL_CHAR_RE = re.compile(r"[\r\n\t\x00-\x1f\x7f]+")
_NOTES_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]+")
_SEPARATOR_PUNCT_RE = re.compile(r"[,.;:!?()\[\]{}\"'`~|/\\—–_-]+")
_WHITESPACE_RE = re.compile(r"\s+")
_ASCII_SLUG_PART_RE = re.compile(r"[a-z0-9]+")


def _build_latin_fold_table() -> dict[int, str]:
    table: dict[int, str] = {}
    for cp in (*range(0x00C0, 0x0250), *range(0x1E00, 0x1F00)):
        folded = chr(cp).casefold().replace("đ", "d")
        decomposed = unicodedata.normalize("NFD", folded)
        stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
        if stripped.isascii():
            table[cp] = stripped
    return table


_LATIN_FOLD_TABLE = _build_latin_fold_table()
_GENERIC_NAME_RE = re.compile(
    r"^(?:"
    r"youtube_[A-Za-z0-9_-]{11}"
    r"|(?:img|vid|video|clip|movie|recording|screen[\s_-]?recording|untitled|download)[_\s-]*\d*"
    r")(?:\.[A-Za-z0-9]+)?$",
    re.IGNORECASE,
)

_VALID_TITLE_SOURCES = frozenset(item.value for item in JobTitleSource)
_VALID_SOURCE_TYPES = frozenset(item.value for item in JobSourceType)


def normalize_search_text(text: object) -> str:
    """Normalize text for diacritic-insensitive, case-folded, multi-token search."""
    if text is None:
        return ""
    raw = str(text).strip()
    if not raw:
        return ""
    lowered = raw.casefold()
    if not lowered.isascii():
        translated = lowered.translate(_LATIN_FOLD_TABLE)
        if translated.isascii():
            lowered = translated
        else:
            decomposed = unicodedata.normalize("NFD", lowered.replace("đ", "d"))
            lowered = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    separated = _SEPARATOR_PUNCT_RE.sub(" ", lowered)
    return _WHITESPACE_RE.sub(" ", separated).strip()


def tokenize_search_query(query: object) -> list[str]:
    """Split a search query into deduplicated normalized tokens."""
    normalized = normalize_search_text(query)
    if not normalized:
        return []
    seen: set[str] = set()
    tokens: list[str] = []
    for token in normalized.split():
        if token and token not in seen:
            seen.add(token)
            tokens.append(token)
    return tokens


def sanitize_job_title(value: object) -> str | None:
    """Clean a job display title by stripping control chars and bounding length."""
    if value is None:
        return None
    cleaned = _CONTROL_CHAR_RE.sub(" ", str(value)).strip()
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned[:500] if cleaned else None


def _sanitize_unique_strings(
    values: Iterable[object] | str | None,
    *,
    max_items: int,
    max_len: int,
    split_str: bool = False,
) -> tuple[str, ...]:
    if values is None:
        return ()
    if isinstance(values, str):
        raw_items: Iterable[object] = re.split(r"[,;\n]+", values) if split_str else (values,)
    else:
        raw_items = values
    seen: set[str] = set()
    result: list[str] = []
    for item in raw_items:
        if item is None:
            continue
        cleaned = _CONTROL_CHAR_RE.sub(" ", str(item)).strip()
        cleaned = re.sub(r"\s{2,}", " ", cleaned)[:max_len].strip()
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key in seen:
            continue
        seen.add(key)
        result.append(cleaned)
        if len(result) >= max_items:
            break
    return tuple(result)


def sanitize_tags(values: Iterable[object] | str | None) -> tuple[str, ...]:
    """Normalize tags from a comma/semicolon string or iterable of items."""
    return _sanitize_unique_strings(values, max_items=20, max_len=40, split_str=True)


def sanitize_keywords(values: Iterable[object] | None) -> tuple[str, ...]:
    """Clean extracted search keywords up to 12 unique items."""
    return _sanitize_unique_strings(values, max_items=12, max_len=60, split_str=False)


def sanitize_notes(value: object) -> str | None:
    """Clean freeform job notes while preserving single newlines."""
    if value is None:
        return None
    text = str(value).replace("\r\n", "\n").replace("\r", "\n")
    text = _NOTES_CONTROL_RE.sub("", text).strip()
    return text[:1000] if text else None


def sanitize_title_source(value: object) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip().lower()
    if cleaned in _VALID_TITLE_SOURCES:
        return cleaned
    return cleaned or None


def sanitize_source_type(value: object) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip().lower()
    if cleaned in _VALID_SOURCE_TYPES:
        return cleaned
    return cleaned or None


def slugify_job_name(name: str, max_len: int = 36) -> str:
    """Build a bounded ASCII slug suitable for readable job IDs."""
    base = _VIDEO_EXTENSION_RE.sub("", str(name or "").strip())
    normalized = normalize_search_text(base)
    if not normalized:
        return ""
    parts = _ASCII_SLUG_PART_RE.findall(normalized)
    if not parts:
        return ""
    slug = "-".join(parts)
    if len(slug) > max_len:
        cut = slug[:max_len]
        if "-" in cut:
            boundary = cut.rsplit("-", 1)[0]
            if boundary:
                cut = boundary
        slug = cut
    return slug.strip("-")


def generate_job_id(label: str | None = None, *, now: datetime | None = None) -> str:
    """Generate a readable `job_YYYYMMDD_<slug>_<hex6>` ID, with hex fallback."""
    slug = slugify_job_name(label or "", max_len=36) if label else ""
    if slug:
        stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%d")
        return f"job_{stamp}_{slug}_{uuid.uuid4().hex[:6]}"
    return f"job_{uuid.uuid4().hex[:12]}"


def is_generic_video_name(name: str | None) -> bool:
    """Return True when a video filename/title carries no meaningful topic info."""
    if not name or not str(name).strip():
        return True
    return bool(_GENERIC_NAME_RE.match(str(name).strip()))


def sync_job_title_file(job_dir: Path, title: str | None) -> None:
    """Persist or remove `<job_dir>/video_title.txt` to mirror job metadata."""
    cleaned = sanitize_job_title(title)
    title_file = job_dir / "video_title.txt"
    try:
        if cleaned:
            title_file.write_text(cleaned, encoding="utf-8")
        else:
            title_file.unlink(missing_ok=True)
    except OSError as exc:
        logger.debug("failed syncing video_title.txt in %s: %s", job_dir, exc)


@dataclass(frozen=True)
class JobMetadata:
    """Bundled naming, source provenance, and search summary metadata for a job."""

    video_title: str | None = None
    title_source: str | None = None
    source_type: str | None = None
    source_url: str | None = None
    source_channel: str | None = None
    youtube_id: str | None = None
    auto_title_vi: str | None = None
    content_summary: str | None = None
    keywords: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    notes: str | None = None

    @classmethod
    def clean(
        cls,
        *,
        video_title: object = None,
        title_source: object = None,
        source_type: object = None,
        source_url: object = None,
        source_channel: object = None,
        youtube_id: object = None,
        auto_title_vi: object = None,
        content_summary: object = None,
        keywords: Iterable[object] | None = None,
        tags: Iterable[object] | str | None = None,
        notes: object = None,
    ) -> JobMetadata:
        return cls(
            video_title=sanitize_job_title(video_title),
            title_source=sanitize_title_source(title_source),
            source_type=sanitize_source_type(source_type),
            source_url=str(source_url).strip() or None if source_url else None,
            source_channel=sanitize_job_title(source_channel),
            youtube_id=str(youtube_id).strip() or None if youtube_id else None,
            auto_title_vi=sanitize_job_title(auto_title_vi),
            content_summary=sanitize_notes(content_summary),
            keywords=sanitize_keywords(keywords),
            tags=sanitize_tags(tags),
            notes=sanitize_notes(notes),
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> JobMetadata:
        raw_keywords = data.get("keywords")
        raw_tags = data.get("tags")
        return cls.clean(
            video_title=data.get("video_title"),
            title_source=data.get("title_source"),
            source_type=data.get("source_type"),
            source_url=data.get("source_url"),
            source_channel=data.get("source_channel"),
            youtube_id=data.get("youtube_id"),
            auto_title_vi=data.get("auto_title_vi"),
            content_summary=data.get("content_summary"),
            keywords=raw_keywords if isinstance(raw_keywords, list) else None,
            tags=raw_tags if isinstance(raw_tags, (list, str)) else None,
            notes=data.get("notes"),
        )

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {}
        for key in (
            "video_title",
            "title_source",
            "source_type",
            "source_url",
            "source_channel",
            "youtube_id",
            "auto_title_vi",
            "content_summary",
            "notes",
        ):
            value = getattr(self, key)
            if value:
                payload[key] = value
        if self.keywords:
            payload["keywords"] = list(self.keywords)
        if self.tags:
            payload["tags"] = list(self.tags)
        return payload

    def merge_over(self, existing: JobMetadata, *, respect_user_edits: bool = False) -> JobMetadata:
        """Merge self over existing metadata, optionally preserving user-edited fields."""
        if respect_user_edits and existing.title_source == JobTitleSource.USER.value and existing.video_title:
            video_title = existing.video_title
            title_source: str | None = JobTitleSource.USER.value
        else:
            video_title = self.video_title or existing.video_title
            title_source = self.title_source or existing.title_source

        tags = self.tags if (self.tags and not (respect_user_edits and existing.tags)) else (existing.tags or self.tags)
        notes = self.notes if (self.notes and not (respect_user_edits and existing.notes)) else (existing.notes or self.notes)

        return JobMetadata(
            video_title=video_title,
            title_source=title_source,
            source_type=self.source_type or existing.source_type,
            source_url=self.source_url or existing.source_url,
            source_channel=self.source_channel or existing.source_channel,
            youtube_id=self.youtube_id or existing.youtube_id,
            auto_title_vi=self.auto_title_vi or existing.auto_title_vi,
            content_summary=self.content_summary or existing.content_summary,
            keywords=self.keywords or existing.keywords,
            tags=tags,
            notes=notes,
        )

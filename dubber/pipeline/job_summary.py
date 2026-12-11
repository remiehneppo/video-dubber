from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Coroutine
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeVar

from dubber.core.job_index import build_job_search_index
from dubber.core.job_metadata import (
    sanitize_job_title,
    sanitize_keywords,
    sanitize_notes,
)
from dubber.llm.request_executor import LLMRequestExecutor

_T = TypeVar("_T")


def job_summary_response_schema() -> dict[str, Any]:
    """Return an OpenAI strict-mode JSON schema for job title/summary generation."""
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "suggested_title_vi": {"type": "string", "maxLength": 120},
            "content_summary": {"type": "string", "maxLength": 320},
            "keywords": {
                "type": "array",
                "maxItems": 8,
                "items": {"type": "string", "maxLength": 60},
            },
        },
        "required": ["suggested_title_vi", "content_summary", "keywords"],
    }


def generate_heuristic_summary(job_dir: Path) -> dict[str, Any]:
    """Generate deterministic Vietnamese title hint, summary, and keywords with zero LLM calls."""
    index_doc = build_job_search_index(job_dir)
    cues = index_doc.get("cues") or []
    vi_texts = [str(cue.get("vi_text") or "").strip() for cue in cues if str(cue.get("vi_text") or "").strip()]
    auto_title_vi: str | None = None
    if vi_texts:
        first_sentence = re.split(r"(?<=[.!?])\s+", vi_texts[0], maxsplit=1)[0].strip()
        if len(first_sentence) > 80:
            first_sentence = (first_sentence[:77].rsplit(" ", 1)[0] or first_sentence[:77]).rstrip(" ,;:-") + "..."
        auto_title_vi = sanitize_job_title(first_sentence)

    content_summary = sanitize_notes(index_doc.get("heuristic_summary"))
    keywords = list(sanitize_keywords(index_doc.get("heuristic_keywords") or []))
    return {
        "auto_title_vi": auto_title_vi,
        "content_summary": content_summary,
        "keywords": keywords,
    }


def _collect_bounded_sample(job_dir: Path, *, max_words: int = 350, max_terms: int = 15) -> tuple[list[str], list[str]]:
    index_doc = build_job_search_index(job_dir)
    cues = index_doc.get("cues") or []
    raw_lines: list[str] = []
    for cue in cues:
        if not isinstance(cue, dict):
            continue
        vi = str(cue.get("vi_text") or "").strip()
        src = str(cue.get("source_text") or "").strip()
        line = vi or src
        if line:
            raw_lines.append(line)

    if len(raw_lines) <= 12:
        sampled = raw_lines
    else:
        head = raw_lines[:5]
        mid_start = max(5, len(raw_lines) // 2 - 2)
        middle = raw_lines[mid_start : mid_start + 4]
        tail = raw_lines[-3:]
        sampled = [*head, *middle, *tail]

    bounded_lines: list[str] = []
    word_count = 0
    for line in sampled:
        words = line.split()
        if word_count + len(words) > max_words and bounded_lines:
            remaining = max(0, max_words - word_count)
            if remaining > 5:
                bounded_lines.append(" ".join(words[:remaining]) + "...")
            break
        bounded_lines.append(line)
        word_count += len(words)

    glossary_lines: list[str] = []
    for term in (index_doc.get("glossary") or [])[:max_terms]:
        if not isinstance(term, dict):
            continue
        orig = str(term.get("original") or "").strip()
        vi = str(term.get("vietnamese") or "").strip()
        if orig and vi:
            glossary_lines.append(f"{orig} -> {vi}")
        elif orig or vi:
            glossary_lines.append(orig or vi)

    return bounded_lines, glossary_lines


def _run_coro(coro: Coroutine[Any, Any, _T]) -> _T:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def generate_llm_job_summary(
    job_dir: Path,
    executor: LLMRequestExecutor,
    *,
    domain: str = "generic",
    video_title: str | None = None,
) -> dict[str, Any]:
    """Generate a concise Vietnamese title, 1-2 sentence summary, and search keywords using the LLM."""
    sample_lines, glossary_lines = _collect_bounded_sample(job_dir)
    if not sample_lines:
        raise ValueError("Job has no transcript or cue text to summarize")

    system_prompt = (
        "Bạn là trợ lý đặt tên và lập chỉ mục tìm kiếm cho video học thuật/công nghệ lồng tiếng Việt.\n"
        "Từ tiêu đề gốc (nếu có), thuật ngữ và các đoạn trích nội dung, hãy trả về:\n"
        "- suggested_title_vi: tiêu đề tiếng Việt ngắn gọn, rõ chủ đề (<= 80 ký tự).\n"
        "- content_summary: tóm tắt nội dung chính bằng tiếng Việt trong 1-2 câu (<= 240 ký tự).\n"
        "- keywords: 3-6 từ khóa tìm kiếm quan trọng (gồm cả tiếng Việt và thuật ngữ gốc nếu cần)."
    )
    user_payload = {
        "domain": domain,
        "original_title": video_title or "",
        "glossary": glossary_lines,
        "excerpt": sample_lines,
    }
    raw = _run_coro(
        executor.execute(
            flow="glossary",
            system_prompt=system_prompt,
            user_prompt=json.dumps(user_payload, ensure_ascii=False),
            schema=job_summary_response_schema(),
            response_name="job_summary",
            response_description="Vietnamese title, summary, and search keywords for the video job.",
        )
    )
    suggested_title = sanitize_job_title(raw.get("suggested_title_vi"))
    if suggested_title and len(suggested_title) > 120:
        suggested_title = suggested_title[:120].strip()
    summary = sanitize_notes(raw.get("content_summary"))
    if summary and len(summary) > 320:
        summary = summary[:320].strip()
    keywords = list(sanitize_keywords(raw.get("keywords")))
    return {
        "auto_title_vi": suggested_title,
        "content_summary": summary,
        "keywords": keywords,
    }

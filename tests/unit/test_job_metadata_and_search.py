from __future__ import annotations

import asyncio
import time
from datetime import datetime, timezone
from pathlib import Path

from dubber.core.enums import JobStatus, JobTitleSource
from dubber.core.io import write_json_atomic
from dubber.core.job_index import (
    INDEX_FILENAME,
    load_or_refresh_search_index,
    match_job_index,
)
from dubber.core.job_metadata import (
    JobMetadata,
    generate_job_id,
    is_generic_video_name,
    normalize_search_text,
    sanitize_job_title,
    sanitize_notes,
    sanitize_tags,
    slugify_job_name,
    tokenize_search_query,
)
from dubber.core.models import JobState, LLMOptimizationConfig
from dubber.core.paths import WorkspacePaths
from dubber.llm.request_executor import LLMRequestExecutor
from dubber.orchestrator.checkpoint_store import CheckpointStore
from dubber.pipeline.job_summary import (
    generate_heuristic_summary,
    generate_llm_job_summary,
    job_summary_response_schema,
)


def test_normalize_and_tokenize_vietnamese_search_text() -> None:
    assert normalize_search_text("Giải tích & Đại số tuyến tính — Đạo hàm") == "giai tich & dai so tuyen tinh dao ham"
    assert normalize_search_text("Định lý Stokes") == "dinh ly stokes"
    assert tokenize_search_query("  đạo   hàm,  Đạo hàm riêng! ") == ["dao", "ham", "rieng"]


def test_slugify_and_generate_job_id() -> None:
    assert slugify_job_name("Giải tích 1: Đạo hàm riêng.mp4") == "giai-tich-1-dao-ham-rieng"
    assert slugify_job_name("Very Long Title With Many Words That Exceeds Thirty Six Characters", max_len=24) == "very-long-title-with"
    assert slugify_job_name("...") == ""

    fixed = datetime(2026, 12, 11, 10, 0, tzinfo=timezone.utc)
    slugged = generate_job_id("Gilbert Strang: Linear Algebra.mp4", now=fixed)
    assert slugged.startswith("job_20261211_gilbert-strang-linear-algebra_")
    assert len(slugged.rsplit("_", 1)[1]) == 6

    fallback = generate_job_id("...")
    assert fallback.startswith("job_")
    assert len(fallback) == 16


def test_sanitize_tags_notes_and_generic_names() -> None:
    assert sanitize_tags("toán, Toán, giải tích; chương 1, ") == ("toán", "giải tích", "chương 1")
    assert sanitize_notes("  line 1\r\nline 2 \x00 ") == "line 1\nline 2"
    assert sanitize_job_title("  Hello\t\nWorld  ") == "Hello World"
    assert is_generic_video_name("youtube_BaW_jenozKc.mp4") is True
    assert is_generic_video_name("IMG_1234.MOV") is True
    assert is_generic_video_name("Gilbert Strang Lecture 1.mp4") is False


def test_job_metadata_merge_respects_user_edits() -> None:
    existing = JobMetadata.clean(
        video_title="Tên user tự đặt",
        title_source=JobTitleSource.USER.value,
        tags=("toán",),
        notes="Ghi chú của user",
    )
    incoming = JobMetadata.clean(
        video_title="YouTube Title",
        title_source=JobTitleSource.YOUTUBE.value,
        source_type="youtube",
        source_channel="3Blue1Brown",
        youtube_id="BaW_jenozKc",
        tags=("new",),
        notes="New note",
    )
    merged = incoming.merge_over(existing, respect_user_edits=True)
    assert merged.video_title == "Tên user tự đặt"
    assert merged.title_source == JobTitleSource.USER.value
    assert merged.source_channel == "3Blue1Brown"
    assert merged.youtube_id == "BaW_jenozKc"
    assert merged.tags == ("toán",)
    assert merged.notes == "Ghi chú của user"


def test_job_state_backward_compatibility_and_update_metadata(tmp_path: Path) -> None:
    legacy_payload = {
        "schema_version": "1.0",
        "job_id": "job_legacy",
        "status": "completed",
        "current_stage": "mixing",
        "input_file": "input/video.mp4",
        "stages": {"job_init": {"status": "completed"}},
        "last_error": None,
        "created_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:00:00+00:00",
    }
    loaded = JobState.from_dict(legacy_payload)
    assert loaded.video_title is None
    assert loaded.tags == ()
    assert loaded.keywords == ()

    state_file = tmp_path / "job_state.json"
    write_json_atomic(state_file, legacy_payload)
    store = CheckpointStore.load(state_file)
    store.update_metadata(
        video_title="Bài giảng Giải tích",
        title_source="user",
        source_type="youtube",
        source_channel="3Blue1Brown",
        youtube_id="BaW_jenozKc",
        tags=["giải tích", "toán"],
        notes="Chương 1",
    )
    store.save()

    reloaded = CheckpointStore.load(state_file).state
    assert reloaded.video_title == "Bài giảng Giải tích"
    assert reloaded.title_source == "user"
    assert reloaded.source_channel == "3Blue1Brown"
    assert reloaded.tags == ("giải tích", "toán")
    assert reloaded.notes == "Chương 1"
    assert reloaded.status == JobStatus.COMPLETED


def test_search_index_builds_invalidates_and_ranks_matches(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    paths = WorkspacePaths.create(workspace, "job_idx")
    store = CheckpointStore.create(
        paths.job_state_file,
        job_id="job_idx",
        input_file=Path("input/youtube_BaW_jenozKc.mp4"),
        video_title="Linear Algebra Lecture 1",
        source_type="youtube",
        source_channel="MIT OpenCourseWare",
        youtube_id="BaW_jenozKc",
        tags=("đại số", "mit"),
    )
    store.mark_job(JobStatus.COMPLETED)
    store.save()

    write_json_atomic(paths.artifact_path("glossary.locked.json"), {
        "schema_version": "1.0",
        "domain": "math",
        "status": "locked",
        "terms": [{"term_id": "t1", "original": "eigenvector", "vietnamese": "vectơ riêng"}],
    })
    write_json_atomic(paths.artifact_path("dubbing_cues.v3.json"), {
        "schema_version": "3.0",
        "cues": [
            {
                "cue_id": "cue_1",
                "start_ms": 65_000,
                "end_ms": 70_000,
                "source_text": "Every linear transformation has a determinant.",
                "display_text": "Mọi phép biến đổi tuyến tính đều có định thức.",
                "spoken_text": "Mọi phép biến đổi tuyến tính đều có định thức.",
            }
        ],
    })

    doc = load_or_refresh_search_index(paths.root, write_disk=True)
    assert (paths.artifact_path(INDEX_FILENAME)).is_file()

    title_match = match_job_index(doc, "linear algebra")
    channel_match = match_job_index(doc, "opencourseware")
    glossary_match = match_job_index(doc, "vecto rieng")
    translation_match = match_job_index(doc, "dinh thuc")
    transcript_match = match_job_index(doc, "transformation")
    cross_field_match = match_job_index(doc, "mit dinh thuc")

    assert title_match and channel_match and glossary_match and translation_match and transcript_match
    assert cross_field_match is not None
    assert title_match.score > channel_match.score > glossary_match.score > translation_match.score > transcript_match.score
    assert translation_match.match_source == "Bản dịch 01:05"
    assert "định thức" in translation_match.match_snippet
    assert transcript_match.match_source == "Transcript 01:05"
    assert glossary_match.match_source == "Thuật ngữ"
    assert match_job_index(doc, "nonexistent keyword") is None

    time.sleep(0.01)
    write_json_atomic(paths.artifact_path("dubbing_cues.v3.json"), {
        "schema_version": "3.0",
        "cues": [
            {
                "cue_id": "cue_1",
                "start_ms": 125_000,
                "end_ms": 130_000,
                "source_text": "Updated source phrase",
                "display_text": "Nội dung tích phân mới cập nhật.",
                "spoken_text": "Nội dung tích phân mới cập nhật.",
            }
        ],
    })
    refreshed = load_or_refresh_search_index(paths.root, write_disk=True)
    updated_match = match_job_index(refreshed, "tich phan")
    assert updated_match is not None
    assert updated_match.match_source == "Bản dịch 02:05"


def test_job_summary_heuristic_and_strict_llm_schema_including_running_loop(tmp_path: Path) -> None:
    schema = job_summary_response_schema()
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(schema["properties"].keys())

    paths = WorkspacePaths.create(tmp_path / "workspace", "job_sum")
    CheckpointStore.create(paths.job_state_file, job_id="job_sum", input_file=Path("input/v.mp4")).save()
    write_json_atomic(paths.artifact_path("dubbing_cues.v3.json"), {
        "schema_version": "3.0",
        "cues": [{
            "cue_id": "cue_1",
            "start_ms": 0,
            "end_ms": 3000,
            "source_text": "We compute derivatives using the chain rule.",
            "display_text": "Chúng ta tính đạo hàm bằng quy tắc dây chuyền.",
            "spoken_text": "Chúng ta tính đạo hàm bằng quy tắc dây chuyền.",
        }],
    })
    heuristic = generate_heuristic_summary(paths.root)
    assert heuristic["auto_title_vi"] == "Chúng ta tính đạo hàm bằng quy tắc dây chuyền."
    assert "quy tắc dây chuyền" in (heuristic["content_summary"] or "")

    class FakeLLM:
        model = "gpt-test"

        async def complete_json(self, system_prompt: str, user_prompt: str, schema: dict) -> dict:
            assert schema["additionalProperties"] is False
            return {
                "suggested_title_vi": "Tính đạo hàm bằng quy tắc dây chuyền",
                "content_summary": "Video giải thích cách áp dụng quy tắc dây chuyền để tính đạo hàm.",
                "keywords": ["đạo hàm", "quy tắc dây chuyền", "chain rule"],
            }

    executor = LLMRequestExecutor(FakeLLM(), LLMOptimizationConfig(enabled=False))
    llm_summary = generate_llm_job_summary(
        paths.root,
        executor,
        domain="calculus",
        video_title="Chain Rule",
    )
    assert llm_summary["auto_title_vi"] == "Tính đạo hàm bằng quy tắc dây chuyền"
    assert llm_summary["keywords"] == ["đạo hàm", "quy tắc dây chuyền", "chain rule"]

    async def invoke_from_running_loop() -> dict:
        return generate_llm_job_summary(
            paths.root,
            executor,
            domain="calculus",
            video_title="Chain Rule",
        )

    loop_summary = asyncio.run(invoke_from_running_loop())
    assert loop_summary["auto_title_vi"] == "Tính đạo hàm bằng quy tắc dây chuyền"


def test_short_tokens_match_exact_words_and_full_field_wins(tmp_path: Path) -> None:
    paths = WorkspacePaths.create(tmp_path / "workspace", "job_short_token")
    CheckpointStore.create(
        paths.job_state_file,
        job_id="job_short_token",
        input_file=Path("input/attention.mp4"),
        video_title="Attention Is All You Need",
    ).save()
    write_json_atomic(paths.artifact_path("glossary.locked.json"), {
        "schema_version": "1.0",
        "domain": "ai",
        "status": "locked",
        "terms": [{"term_id": "t1", "original": "self-attention", "vietnamese": "tự chú ý"}],
    })
    doc = load_or_refresh_search_index(paths.root, write_disk=True)
    matched = match_job_index(doc, "tu chu y")
    assert matched is not None
    assert matched.match_source == "Thuật ngữ"
    assert "tự chú ý" in matched.match_snippet

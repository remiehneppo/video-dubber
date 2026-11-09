from __future__ import annotations

import json
from pathlib import Path

import pytest

import dubber.pipeline.stages as pipeline_stages

from dubber.core.enums import StageName, StageStatus
from dubber.core.models import DubberConfig, DubbingCueConfig, ProjectConfig, TranslationConfig, TTSServiceConfig
from dubber.core.paths import WorkspacePaths
from dubber.domain.profiles import load_domain_profile
from dubber.orchestrator.artifact_manifest import ArtifactManifest
from dubber.orchestrator.checkpoint_store import CheckpointStore
from dubber.orchestrator.segment_checkpoint_store import SegmentCheckpointStore
from dubber.pipeline.stage_context import StageContext
from dubber.pipeline.stages import (
    _apply_review_locked,
    _boundary_response_schema,
    _glossary_instruction,
    _glossary_response_schema,
    _glossary_system_prompt,
    _cue_set_checksum,
    _fallback_glossary_terms_from_text,
    _review_cue_set_checksum,
    _normalize_glossary_term,
    _review_required_items,
    _semantic_gate_batch_response_schema,
    _source_normalization_suggestion_schema,
    _translation_input_checksum,
    _translation_instruction,
    _translation_response_schema,
    _translation_system_prompt,
    _tts_input_checksum,
    run_glossary,
    run_translation,
)
from dubber.providers.factory import ProviderBundle
from dubber.transcript.cues import build_dubbing_cues


class FakeLLMProvider:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    async def complete_json(self, system_prompt: str, user_prompt: str, schema: dict) -> dict:
        payload = json.loads(user_prompt)
        assert payload["domain"] == "seo"
        if system_prompt.startswith("You extract"):
            segment_ids = [segment["segment_id"] for segment in payload["segments"]]
            record = {
                "system_prompt": system_prompt,
                "domain": payload["domain"],
                "segment_count": len(payload["segments"]),
                "segment_ids": segment_ids,
            }
            self.calls.append(record)
            return {
                "terms": [
                    {
                        "term_id": "term_ai",
                        "original": "AI",
                        "vietnamese": "trí tuệ nhân tạo",
                        "category": "topic",
                        "confidence": 0.98,
                        "source_segments": segment_ids,
                        "notes": "",
                    }
                ]
            }
        target_ids = [segment["segment_id"] for segment in payload["target_segments"]]
        segments_schema = schema["properties"]["segments"]
        assert segments_schema["minItems"] == len(target_ids)
        assert segments_schema["maxItems"] == len(target_ids)
        assert segments_schema["items"]["properties"]["segment_id"]["enum"] == target_ids
        context_ids = [segment["segment_id"] for segment in payload["context_before"] + payload["context_after"]]
        assert "Translate only target_segments" in system_prompt
        assert "Never output, quote, summarize, or merge text from context_before or context_after" in system_prompt
        assert "mid-sentence" in system_prompt
        assert "Translate the intended idea, not individual words or English syntax" in system_prompt
        assert "Preserve the complete meaning" in system_prompt
        record = {
            "system_prompt": system_prompt,
            "domain": payload["domain"],
            "segment_count": len(payload["target_segments"]),
            "segment_ids": target_ids,
            "context_ids": context_ids,
        }
        self.calls.append(record)
        context_echo = [
            {
                "segment_id": context_ids[0],
                "vi_text": "context-only",
                "spoken_text": "context-only",
                "used_terms": [],
                "length_ratio": 1.0,
                "translation_warnings": [],
            }
        ] if context_ids else []
        return {
            "segments": context_echo + [
                {
                    "segment_id": segment["segment_id"],
                    "vi_text": f"seo::{segment['segment_id']}",
                    "spoken_text": f"seo::{segment['segment_id']}",
                    "used_terms": ["AI"],
                    "length_ratio": 1.0,
                    "translation_warnings": [],
                }
                for segment in payload["target_segments"]
            ]
        }


def test_fallback_glossary_terms_from_prose_bullets() -> None:
    terms = _fallback_glossary_terms_from_text(
        """
        Here is the glossary:
        * **Large Language Model (LLM)**: A model trained on text.
        * **Parameters (Weights)**: Learned numeric values.
        """,
        block_index=1,
        block_segment_ids=["seg_000001"],
        glossary_review=False,
    )

    assert [term["original"] for term in terms] == ["Large Language Model (LLM)", "Parameters (Weights)"]
    assert terms[0]["source_segments"] == ["seg_000001"]
    assert terms[0]["locked"] is True


def test_stage_input_checksums_include_semantic_config(tmp_path: Path) -> None:
    paths = WorkspacePaths.create(tmp_path, "job_checksums")
    store = CheckpointStore.create(paths.job_state_file, job_id="job_checksums", input_file=Path("input/video.mp4"))
    manifest = ArtifactManifest.create("job_checksums", paths.manifest_file)
    units = [{"semantic_unit_id": "semantic_1", "word_range": {"start": 0, "end_exclusive": 2}, "start_ms": 0, "end_ms": 1000, "source_text": "hello world", "boundary_type": "sentence_terminal"}]
    cues = [{"cue_id": "cue_1", "start_ms": 0, "end_ms": 1000, "source_text": "hello world", "display_text": "xin chào", "spoken_text": "xin chào"}]
    base = StageContext(paths=paths, store=store, manifest=manifest, ffmpeg=None, config=DubberConfig())
    changed_tts = StageContext(
        paths=paths,
        store=store,
        manifest=manifest,
        ffmpeg=None,
        config=DubberConfig(tts_service=TTSServiceConfig(max_speedup_ratio=1.1)),
    )

    assert _translation_input_checksum(units, [], base, domain_profile="generic@1") != _translation_input_checksum(
        units,
        [{"original": "hello", "vietnamese": "xin chào"}],
        base,
        domain_profile="generic@1",
    )
    assert _tts_input_checksum(cues, base) != _tts_input_checksum(cues, changed_tts)


def test_normalize_glossary_term_accepts_string_items() -> None:
    term = _normalize_glossary_term(
        "Large language models",
        block_index=1,
        term_index=2,
        block_segment_ids=["seg_000001", "seg_000002"],
        glossary_review=False,
    )

    assert term is not None
    assert term["term_id"] == "term_01_0002"
    assert term["original"] == "Large language models"
    assert term["source_segments"] == ["seg_000001", "seg_000002"]
    assert term["locked"] is True


def test_other_structured_flows_encode_response_constraints_in_schema() -> None:
    glossary_prompt = _glossary_system_prompt("AI")
    glossary_instruction = _glossary_instruction()
    glossary = _glossary_response_schema(source_segment_ids=["seg_1", "seg_2"])
    glossary_item = glossary["properties"]["terms"]["items"]
    assert "raw JSON" not in glossary_prompt
    assert "JSON object" not in glossary_instruction
    assert glossary_item["properties"]["source_segments"]["items"]["enum"] == ["seg_1", "seg_2"]
    assert glossary_item["properties"]["confidence"]["minimum"] == 0
    assert glossary_item["properties"]["confidence"]["maximum"] == 1

    boundary = _boundary_response_schema(allowed_word_indices=[2, 5])
    assert boundary["properties"]["word_indices"]["items"]["enum"] == [2, 5]
    assert boundary["properties"]["word_indices"]["uniqueItems"] is True

    gate = _semantic_gate_batch_response_schema(semantic_unit_ids=["semantic_1", "semantic_2"])
    decisions = gate["properties"]["decisions"]
    assert decisions["minItems"] == 2
    assert decisions["maxItems"] == 2
    assert decisions["items"]["properties"]["semantic_unit_id"]["enum"] == ["semantic_1", "semantic_2"]

    suggestions = _source_normalization_suggestion_schema(
        candidate_ids=["candidate_1"],
        segment_ids=["seg_1"],
    )
    suggestion = suggestions["properties"]["suggestions"]["items"]
    assert suggestion["properties"]["candidate_id"]["enum"] == ["candidate_1"]
    assert suggestion["properties"]["segment_id"]["enum"] == ["seg_1"]


def test_translation_prompt_and_schema_require_spoken_text_when_enabled() -> None:
    instruction = _translation_instruction(generate_spoken_text=True)
    prompt = _translation_system_prompt(
        "AI",
        profile=load_domain_profile("ai_programming"),
        generate_spoken_text=True,
    )
    target_ids = ["semantic_000001", "semantic_000002"]
    schema = _translation_response_schema(
        target_segment_ids=target_ids,
        generate_spoken_text=True,
    )
    segments_schema = schema["properties"]["segments"]
    segment_schema = segments_schema["items"]

    assert "display_text" in instruction
    assert "spoken_text" in instruction
    assert "TTS-ready" in prompt
    assert "Do not split English words or code identifiers into individual letters" in prompt
    assert "Do not transliterate English technical terms into Vietnamese phonetic spellings" in prompt
    assert "env.reset, action_space, Gymnasium, and PyTorch" in prompt
    assert "only when protected_spans provides a non-empty spoken value" in prompt
    assert "do not invent pronunciation rules for other tokens" in prompt
    assert "protected_spans (binding display/spoken values) > locked glossary > domain profile" in prompt
    assert "OUTPUT CONTRACT" not in prompt
    assert "raw JSON" not in prompt
    assert "Return exactly one segment object" not in prompt
    assert "schema-defined JSON object" not in instruction
    assert "Never output, quote, summarize, or merge text from context_before or context_after" in prompt
    assert "canonical display_text" in instruction
    assert "display_text" in segment_schema["required"]
    assert "spoken_text" in segment_schema["required"]
    assert "spoken_text" in segment_schema["properties"]
    assert segments_schema["minItems"] == len(target_ids)
    assert segments_schema["maxItems"] == len(target_ids)
    assert segments_schema["uniqueItems"] is True
    assert segment_schema["properties"]["segment_id"]["enum"] == target_ids


def test_translation_prompt_and_schema_keep_legacy_mode_when_disabled() -> None:
    instruction = _translation_instruction(generate_spoken_text=False)
    prompt = _translation_system_prompt("AI", generate_spoken_text=False)
    schema = _translation_response_schema(generate_spoken_text=False)
    segment_schema = schema["properties"]["segments"]["items"]

    assert "do not return spoken_text" not in instruction
    assert "pipeline derives spoken_text deterministically" in prompt
    assert "spoken_text" not in segment_schema["required"]
    assert "spoken_text" not in segment_schema["properties"]


def test_translation_uses_blocks_and_domain_context(tmp_path: Path) -> None:
    paths = WorkspacePaths.create(tmp_path, "job_domain")
    segments = [
        {"segment_id": f"seg_{index:06d}", "start_ms": (index - 1) * 1000, "end_ms": index * 1000}
        for index in range(1, 10)
    ]
    _write_segments(paths, segments)
    _write_transcript(paths, segments)
    store = CheckpointStore.create(paths.job_state_file, job_id="job_domain", input_file=Path("input/video.mp4"))
    manifest = ArtifactManifest.create("job_domain", paths.manifest_file)
    llm = FakeLLMProvider()
    ctx = StageContext(
        paths=paths,
        store=store,
        manifest=manifest,
        ffmpeg=None,
        provider_mode="openai_compatible",
        provider_bundle=ProviderBundle(asr=object(), llm=llm, tts=object()),
        config=DubberConfig(project=ProjectConfig(domain="seo")),
    )

    assert run_glossary(ctx, glossary_review=False) is False
    run_translation(ctx)

    glossary = json.loads((paths.artifact_path("glossary.locked.json")).read_text(encoding="utf-8"))
    translated = json.loads((paths.artifact_path("translated.v2.json")).read_text(encoding="utf-8"))

    assert [call["segment_count"] for call in llm.calls[:2]] == [9, 9]
    assert sorted(call["segment_count"] for call in llm.calls[2:]) == [3, 6]
    assert all(call["domain"] == "seo" for call in llm.calls)
    assert glossary["domain"] == "seo"
    assert len(glossary["terms"]) == 1
    assert len(translated["segments"]) == 9
    cues = json.loads(paths.artifact_path("dubbing_cues.v2.json").read_text(encoding="utf-8"))["cues"]
    assert all(
        cue["display_text"] == " ".join(f"seo::{unit_id}" for unit_id in cue["semantic_unit_ids"])
        for cue in cues
    )
    assert translated["segments"][0]["display_text"].startswith("seo::semantic_")


class SpokenTranslationLLMProvider:
    def __init__(self, *, include_spoken: bool = True, spoken_text: str = "Đọc d y thật rõ.") -> None:
        self.include_spoken = include_spoken
        self.spoken_text = spoken_text
        self.calls: list[dict[str, object]] = []

    async def complete_json(self, system_prompt: str, user_prompt: str, schema: dict) -> dict:
        payload = json.loads(user_prompt)
        self.calls.append({"system_prompt": system_prompt, "user_prompt": user_prompt, "schema": schema})
        segments = []
        for segment in payload["target_segments"]:
            item = {
                "segment_id": segment["segment_id"],
                "vi_text": "Đọc dy thật rõ.",
                "display_text": "Đọc dy thật rõ.",
                "used_terms": [],
                "length_ratio": 1.0,
                "translation_warnings": [],
            }
            if self.include_spoken:
                item["spoken_text"] = self.spoken_text
            segments.append(item)
        return {"segments": segments}


def _translation_ctx_for_single_segment(tmp_path: Path, llm: object, *, config: DubberConfig | None = None) -> tuple[WorkspacePaths, StageContext]:
    paths = WorkspacePaths.create(tmp_path, "job_spoken_translation")
    segments = [{"segment_id": "seg_000001", "start_ms": 0, "end_ms": 4000}]
    _write_segments(paths, segments)
    paths.artifact_path("transcript.v1.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "segments": [
                    {
                        "segment_id": "seg_000001",
                        "start_ms": 0,
                        "end_ms": 4000,
                        "duration_ms": 4000,
                        "source_text": "Read dy clearly.",
                        "words": [
                            {"text": "Read", "start_ms": 0, "end_ms": 800},
                            {"text": "dy", "start_ms": 900, "end_ms": 1800},
                            {"text": "clearly.", "start_ms": 1900, "end_ms": 3000},
                        ],
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    paths.artifact_path("glossary.locked.json").write_text(
        json.dumps({"schema_version": "1.0", "domain": "mathematics", "status": "locked", "terms": []}),
        encoding="utf-8",
    )
    ctx = StageContext(
        paths=paths,
        store=CheckpointStore.create(paths.job_state_file, job_id="job_spoken_translation", input_file=Path("input/video.mp4")),
        manifest=ArtifactManifest.create("job_spoken_translation", paths.manifest_file),
        ffmpeg=None,
        provider_mode="openai_compatible",
        provider_bundle=ProviderBundle(asr=object(), llm=llm, tts=object()),
        config=config or DubberConfig(project=ProjectConfig(domain="mathematics", domain_profile="calculus")),
    )
    return paths, ctx


def test_translation_persists_llm_generated_spoken_text(tmp_path: Path) -> None:
    llm = SpokenTranslationLLMProvider(spoken_text="Đọc d y thật rõ.")
    paths, ctx = _translation_ctx_for_single_segment(tmp_path, llm)

    assert run_translation(ctx) is False

    cues = json.loads(paths.artifact_path("dubbing_cues.v2.json").read_text(encoding="utf-8"))["cues"]
    assert cues[0]["display_text"] == "Đọc dy thật rõ."
    assert cues[0]["spoken_text"] == "Đọc d y thật rõ."


def test_translation_resume_reuses_persisted_source_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths, ctx = _translation_ctx_for_single_segment(tmp_path, SpokenTranslationLLMProvider())
    original_planner = pipeline_stages.build_source_sentences
    planner_calls = 0

    def counting_planner(*args, **kwargs):
        nonlocal planner_calls
        planner_calls += 1
        return original_planner(*args, **kwargs)

    monkeypatch.setattr(pipeline_stages, "build_source_sentences", counting_planner)

    assert run_translation(ctx) is False
    first_plan = json.loads(paths.artifact_path("source_sentences.v2.json").read_text(encoding="utf-8"))
    assert run_translation(ctx) is False
    second_plan = json.loads(paths.artifact_path("source_sentences.v2.json").read_text(encoding="utf-8"))

    assert planner_calls == 1
    assert second_plan["semantic_units"] == first_plan["semantic_units"]


def test_translation_requires_review_when_llm_spoken_text_is_missing(tmp_path: Path) -> None:
    paths, ctx = _translation_ctx_for_single_segment(tmp_path, SpokenTranslationLLMProvider(include_spoken=False))

    assert run_translation(ctx) is True

    required = json.loads(paths.artifact_path("review.required.json").read_text(encoding="utf-8"))
    assert required["status"] == "required"
    assert required["cues"][0]["reason"] == "translation_spoken_text_review_required"
    assert required["cues"][0]["display_text"] == "Đọc dy thật rõ."
    assert required["cues"][0]["spoken_text"] == ""
    assert "translation_spoken_text_invalid" in required["cues"][0]["risk_flags"]


def test_translation_can_disable_llm_spoken_text_and_use_deterministic_normalization(tmp_path: Path) -> None:
    config = DubberConfig(
        project=ProjectConfig(domain="mathematics", domain_profile="calculus"),
        translation=TranslationConfig(generate_spoken_text=False),
    )
    paths, ctx = _translation_ctx_for_single_segment(tmp_path, SpokenTranslationLLMProvider(include_spoken=False), config=config)

    assert run_translation(ctx) is False

    cues = json.loads(paths.artifact_path("dubbing_cues.v2.json").read_text(encoding="utf-8"))["cues"]
    assert cues[0]["display_text"] == "Đọc dy thật rõ."
    assert cues[0]["spoken_text"] == "Đọc d y thật rõ."



def test_translation_builds_source_sentences_and_cues_from_word_chunked_transcript(tmp_path: Path) -> None:
    paths = WorkspacePaths.create(tmp_path, "job_word_chunk_translation")
    _write_segments(paths, [{"segment_id": "seg_000001", "start_ms": 0, "end_ms": 4000}])
    paths.artifact_path("transcript.v1.json").write_text(
        json.dumps({
            "schema_version": "1.0",
            "segments": [
                {
                    "segment_id": "seg_000001",
                    "source_chunk_id": "wchunk_000001",
                    "start_ms": 0,
                    "end_ms": 1800,
                    "duration_ms": 1800,
                    "source_text_raw": "First sentence.",
                    "source_text": "First sentence.",
                    "timestamp_source": "word",
                    "risk_flags": [],
                    "words": [
                        {"text": "First", "start_ms": 0, "end_ms": 500},
                        {"text": "sentence.", "start_ms": 700, "end_ms": 1800},
                    ],
                },
                {
                    "segment_id": "seg_000002",
                    "source_chunk_id": "wchunk_000002",
                    "start_ms": 2100,
                    "end_ms": 3800,
                    "duration_ms": 1700,
                    "source_text_raw": "Second sentence.",
                    "source_text": "Second sentence.",
                    "timestamp_source": "word",
                    "risk_flags": [],
                    "words": [
                        {"text": "Second", "start_ms": 2100, "end_ms": 2600},
                        {"text": "sentence.", "start_ms": 2800, "end_ms": 3800},
                    ],
                },
            ],
        }),
        encoding="utf-8",
    )
    paths.artifact_path("glossary.locked.json").write_text(
        json.dumps({"schema_version": "1.0", "domain": "seo", "status": "locked", "terms": []}),
        encoding="utf-8",
    )
    store = CheckpointStore.create(
        paths.job_state_file, job_id="job_word_chunk_translation", input_file=Path("input/video.mp4")
    )
    manifest = ArtifactManifest.create("job_word_chunk_translation", paths.manifest_file)
    ctx = StageContext(
        paths=paths,
        store=store,
        manifest=manifest,
        ffmpeg=None,
        provider_mode="openai_compatible",
        provider_bundle=ProviderBundle(asr=object(), llm=FakeLLMProvider(), tts=object()),
        config=DubberConfig(project=ProjectConfig(domain="seo"), dubbing_cues=DubbingCueConfig(4000, 1000, 6000)),
    )

    assert run_translation(ctx) is False

    source_sentences = json.loads(paths.artifact_path("source_sentences.v1.json").read_text(encoding="utf-8"))["sentences"]
    cues = json.loads(paths.artifact_path("dubbing_cues.v2.json").read_text(encoding="utf-8"))["cues"]
    assert [sentence["parent_segment_ids"] for sentence in source_sentences] == [
        ["seg_000001"],
        ["seg_000002"],
    ]
    assert [sentence["source_chunk_ids"] for sentence in source_sentences] == [
        ["wchunk_000001"],
        ["wchunk_000002"],
    ]
    assert cues[0]["parent_segment_ids"] == ["seg_000001", "seg_000002"]
    assert cues[0]["source_chunk_ids"] == ["wchunk_000001", "wchunk_000002"]
    assert cues[0]["source_text"] == "First sentence. Second sentence."


class OmitsSecondBlockOnceLLMProvider:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    async def complete_json(self, system_prompt: str, user_prompt: str, schema: dict) -> dict:
        payload = json.loads(user_prompt)
        target_segments = payload["target_segments"]
        target_ids = [segment["segment_id"] for segment in target_segments]
        self.calls.append(target_ids)
        if len(self.calls) == 1:
            return {"segments": []}
        return {
            "segments": [
                {
                    "segment_id": segment["segment_id"],
                    "vi_text": f"retry::{segment['segment_id']}",
                    "spoken_text": f"retry::{segment['segment_id']}",
                    "used_terms": [],
                    "length_ratio": 1.0,
                    "translation_warnings": [],
                }
                for segment in target_segments
            ]
        }


def test_translation_retries_block_when_target_segments_are_missing(tmp_path: Path) -> None:
    paths = WorkspacePaths.create(tmp_path, "job_retry_missing")
    segments = [
        {"segment_id": f"seg_{index:06d}", "start_ms": (index - 1) * 1000, "end_ms": index * 1000}
        for index in range(1, 10)
    ]
    _write_segments(paths, segments)
    _write_transcript(paths, segments)
    paths.artifact_path("glossary.locked.json").write_text(
        json.dumps({"schema_version": "1.0", "domain": "seo", "status": "locked", "terms": []}),
        encoding="utf-8",
    )
    store = CheckpointStore.create(paths.job_state_file, job_id="job_retry_missing", input_file=Path("input/video.mp4"))
    manifest = ArtifactManifest.create("job_retry_missing", paths.manifest_file)
    llm = OmitsSecondBlockOnceLLMProvider()
    ctx = StageContext(
        paths=paths,
        store=store,
        manifest=manifest,
        ffmpeg=None,
        provider_mode="openai_compatible",
        provider_bundle=ProviderBundle(asr=object(), llm=llm, tts=object()),
        config=DubberConfig(project=ProjectConfig(domain="seo"), dubbing_cues=DubbingCueConfig(1000, 1000, 1000)),
    )

    run_translation(ctx)

    translated = json.loads((paths.artifact_path("translated.v2.json")).read_text(encoding="utf-8"))
    assert any(llm.calls.count(target_ids) >= 2 for target_ids in llm.calls)
    assert [segment["segment_id"] for segment in translated["segments"]] == [segment["segment_id"] for segment in segments]
    assert translated["segments"][-1]["display_text"].startswith("retry::semantic_")



class PartialTranslationLLMProvider:
    def __init__(self) -> None:
        self.target_ids_by_call: list[list[str]] = []

    async def complete_json(self, system_prompt: str, user_prompt: str, schema: dict) -> dict:
        payload = json.loads(user_prompt)
        target_ids = [str(item["segment_id"]) for item in payload["target_segments"]]
        self.target_ids_by_call.append(target_ids)
        returned = target_ids[:2] if len(self.target_ids_by_call) == 1 else target_ids
        return {
            "segments": [
                {
                    "segment_id": segment_id,
                    "vi_text": f"partial::{segment_id}",
                    "spoken_text": f"partial::{segment_id}",
                    "used_terms": [],
                    "length_ratio": 1.0,
                    "translation_warnings": [],
                }
                for segment_id in returned
            ]
        }


def test_translation_retries_only_missing_segments_and_merges_partial_result(tmp_path: Path) -> None:
    paths = WorkspacePaths.create(tmp_path, "job_partial_retry")
    segments = [
        {"segment_id": f"seg_{index:06d}", "start_ms": (index - 1) * 1000, "end_ms": index * 1000}
        for index in range(1, 5)
    ]
    _write_segments(paths, segments)
    _write_transcript(paths, segments)
    paths.artifact_path("glossary.locked.json").write_text(
        json.dumps({"schema_version": "1.0", "domain": "seo", "status": "locked", "terms": []}),
        encoding="utf-8",
    )
    store = CheckpointStore.create(paths.job_state_file, job_id="job_partial_retry", input_file=Path("input/video.mp4"))
    manifest = ArtifactManifest.create("job_partial_retry", paths.manifest_file)
    llm = PartialTranslationLLMProvider()
    ctx = StageContext(
        paths=paths,
        store=store,
        manifest=manifest,
        ffmpeg=None,
        provider_mode="openai_compatible",
        provider_bundle=ProviderBundle(asr=object(), llm=llm, tts=object()),
        config=DubberConfig(project=ProjectConfig(domain="seo"), dubbing_cues=DubbingCueConfig(1000, 1000, 1000)),
    )

    run_translation(ctx)

    assert len(llm.target_ids_by_call[0]) == 4
    assert llm.target_ids_by_call[1] == llm.target_ids_by_call[0][2:]
    translated = json.loads(paths.artifact_path("translated.v2.json").read_text(encoding="utf-8"))
    assert [item["segment_id"] for item in translated["segments"]] == [item["segment_id"] for item in segments]


class BoundaryDedupeLLMProvider:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    async def complete_json(self, system_prompt: str, user_prompt: str, schema: dict) -> dict:
        payload = json.loads(user_prompt)
        if system_prompt.startswith("You extract"):
            return {"terms": []}
        target_segments = payload["target_segments"]
        target_ids = [segment["segment_id"] for segment in target_segments]
        self.calls.append(target_ids)
        return {
            "segments": [
                {
                    "segment_id": target_segments[0]["segment_id"],
                    "vi_text": "Cụm mở đầu. Phần tiếp theo.",
                    "spoken_text": "Cụm mở đầu. Phần tiếp theo.",
                    "used_terms": [],
                    "length_ratio": 1.0,
                    "translation_warnings": [],
                },
                {
                    "segment_id": target_segments[1]["segment_id"],
                    "vi_text": "Cụm mở đầu. Phần tiếp theo mở rộng.",
                    "spoken_text": "Cụm mở đầu. Phần tiếp theo mở rộng.",
                    "used_terms": [],
                    "length_ratio": 1.0,
                    "translation_warnings": [],
                },
            ]
        }


def test_translation_trims_repeated_boundary_prefix_before_cue_assembly(tmp_path: Path) -> None:
    paths = WorkspacePaths.create(tmp_path, "job_boundary_dedupe")
    segments = [
        {"segment_id": "seg_000001", "start_ms": 0, "end_ms": 1000, "source_text": "First source sentence.", "source_text_raw": "First source sentence."},
        {"segment_id": "seg_000002", "start_ms": 1000, "end_ms": 2000, "source_text": "Second source sentence.", "source_text_raw": "Second source sentence."},
    ]
    _write_segments(paths, segments)
    _write_transcript(paths, segments)
    paths.artifact_path("glossary.locked.json").write_text(
        json.dumps({"schema_version": "1.0", "domain": "seo", "status": "locked", "terms": []}),
        encoding="utf-8",
    )
    store = CheckpointStore.create(paths.job_state_file, job_id="job_boundary_dedupe", input_file=Path("input/video.mp4"))
    manifest = ArtifactManifest.create("job_boundary_dedupe", paths.manifest_file)
    llm = BoundaryDedupeLLMProvider()
    ctx = StageContext(
        paths=paths,
        store=store,
        manifest=manifest,
        ffmpeg=None,
        provider_mode="openai_compatible",
        provider_bundle=ProviderBundle(asr=object(), llm=llm, tts=object()),
        config=DubberConfig(project=ProjectConfig(domain="seo"), dubbing_cues=DubbingCueConfig(1000, 1000, 1000)),
    )

    run_translation(ctx)

    translated = json.loads(paths.artifact_path("translated.v2.json").read_text(encoding="utf-8"))
    cues = json.loads(paths.artifact_path("dubbing_cues.v2.json").read_text(encoding="utf-8"))["cues"]
    assert translated["segments"][0]["display_text"] == "Cụm mở đầu. Phần tiếp theo."
    assert translated["segments"][1]["display_text"] == "mở rộng."
    assert cues[0]["display_text"] == "Cụm mở đầu. Phần tiếp theo."
    assert cues[1]["display_text"] == "mở rộng."
    assert "boundary_overlap_trimmed" in cues[1]["translation_warnings"]


class ProtectedSpanRetryLLMProvider:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    async def complete_json(self, system_prompt: str, user_prompt: str, schema: dict) -> dict:
        payload = json.loads(user_prompt)
        self.calls.append({"system_prompt": system_prompt, "payload": payload})
        segment_id = payload["target_segments"][0]["segment_id"]
        assert payload["domain_profile"] == "calculus@1"
        assert payload["protected_spans"][segment_id][0]["canonical"] == "dr"
        if len(self.calls) == 1:
            return {
                "segments": [
                    {
                        "segment_id": segment_id,
                        "vi_text": "Diện tích là 2 pi r nhân doctor.",
                        "spoken_text": "Diện tích là 2 pi r nhân doctor.",
                        "used_terms": [],
                        "length_ratio": 1.0,
                        "translation_warnings": [],
                    }
                ]
            }
        assert "Protected notation correction required" in system_prompt
        return {
            "segments": [
                {
                    "segment_id": segment_id,
                    "vi_text": "Diện tích là 2 pi r nhân d r.",
                    "spoken_text": "Diện tích là 2 pi r nhân d r.",
                    "used_terms": ["dr"],
                    "length_ratio": 1.0,
                    "translation_warnings": [],
                }
            ]
        }


class PersistentProtectedSpanFailureLLMProvider:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    async def complete_json(self, system_prompt: str, user_prompt: str, schema: dict) -> dict:
        payload = json.loads(user_prompt)
        self.calls.append({"system_prompt": system_prompt, "payload": payload})
        segment_id = payload["target_segments"][0]["segment_id"]
        return {
            "segments": [
                {
                    "segment_id": segment_id,
                    "vi_text": "sự thay đổi theo thời gian bình phương",
                    "spoken_text": "sự thay đổi theo thời gian bình phương",
                    "used_terms": [],
                    "length_ratio": 1.0,
                    "translation_warnings": [],
                }
            ]
        }


def test_translation_retries_once_for_calculus_protected_span_violation(tmp_path: Path) -> None:
    paths = WorkspacePaths.create(tmp_path, "job_protected_retry")
    segments = [{"segment_id": "seg_000001", "start_ms": 0, "end_ms": 4000}]
    _write_segments(paths, segments)
    paths.artifact_path("transcript.v1.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "segments": [
                    {
                        "segment_id": "seg_000001",
                        "start_ms": 0,
                        "end_ms": 4000,
                        "duration_ms": 4000,
                        "source_text": "Its area is 2 pi r times dr.",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    paths.artifact_path("glossary.locked.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "domain": "mathematics",
                "domain_profile": "calculus@1",
                "status": "locked",
                "terms": [
                    {
                        "original": "dr",
                        "vietnamese": "d r",
                        "locked": True,
                        "protected": True,
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    store = CheckpointStore.create(paths.job_state_file, job_id="job_protected_retry", input_file=Path("input/video.mp4"))
    manifest = ArtifactManifest.create("job_protected_retry", paths.manifest_file)
    llm = ProtectedSpanRetryLLMProvider()
    ctx = StageContext(
        paths=paths,
        store=store,
        manifest=manifest,
        ffmpeg=None,
        provider_mode="openai_compatible",
        provider_bundle=ProviderBundle(asr=object(), llm=llm, tts=object()),
        config=DubberConfig(
            project=ProjectConfig(domain="mathematics", domain_profile="calculus"),
            dubbing_cues=DubbingCueConfig(4000, 1000, 6000),
        ),
    )

    run_translation(ctx)

    assert len(llm.calls) == 2
    cues = json.loads(paths.artifact_path("dubbing_cues.v2.json").read_text(encoding="utf-8"))["cues"]
    assert cues[0]["display_text"] == "Diện tích là 2 pi r nhân d r."
    assert cues[0]["spoken_text"] == "Diện tích là 2 pi r nhân d r."
    assert "doctor" not in cues[0]["display_text"].lower()
    translated = json.loads(paths.artifact_path("translated.v2.json").read_text(encoding="utf-8"))
    translated_artifact = json.loads(paths.artifact_path("translated.v2.json").read_text(encoding="utf-8"))
    assert translated["domain_profile"] == "calculus@1"
    assert translated["segments"][0]["protected_spans"][0]["canonical"] == "dr"
    assert translated_artifact["schema_version"] == "2.0"
    assert translated_artifact["segments"][0]["display_text"] == "Diện tích là 2 pi r nhân d r."


def test_translation_protected_span_failure_requires_manual_review_then_uses_locked_override(tmp_path: Path) -> None:
    paths = WorkspacePaths.create(tmp_path, "job_protected_manual")
    _write_segments(paths, [{"segment_id": "seg_000001", "start_ms": 0, "end_ms": 4000}])
    paths.artifact_path("transcript.v1.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "segments": [
                    {
                        "segment_id": "seg_000001",
                        "start_ms": 0,
                        "end_ms": 4000,
                        "duration_ms": 4000,
                        "source_text": "The graph is t squared.",
                        "words": [
                            {"text": "The", "start_ms": 0, "end_ms": 400},
                            {"text": "graph", "start_ms": 500, "end_ms": 900},
                            {"text": "is", "start_ms": 1000, "end_ms": 1200},
                            {"text": "t", "start_ms": 1300, "end_ms": 1500},
                            {"text": "squared.", "start_ms": 1600, "end_ms": 2200},
                        ],
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    paths.artifact_path("glossary.locked.json").write_text(
        json.dumps({"schema_version": "1.0", "domain": "mathematics", "status": "locked", "terms": []}),
        encoding="utf-8",
    )
    store = CheckpointStore.create(paths.job_state_file, job_id="job_protected_manual", input_file=Path("input/video.mp4"))
    manifest = ArtifactManifest.create("job_protected_manual", paths.manifest_file)
    llm = PersistentProtectedSpanFailureLLMProvider()
    ctx = StageContext(
        paths=paths,
        store=store,
        manifest=manifest,
        ffmpeg=None,
        provider_mode="openai_compatible",
        provider_bundle=ProviderBundle(asr=object(), llm=llm, tts=object()),
        config=DubberConfig(
            project=ProjectConfig(domain="mathematics", domain_profile="calculus"),
            dubbing_cues=DubbingCueConfig(4000, 1000, 6000),
        ),
    )

    assert run_translation(ctx) is True

    required = json.loads(paths.artifact_path("review.required.json").read_text(encoding="utf-8"))
    assert required["status"] == "required"
    assert required["review_scope"] == "translation_error"
    assert required["cues"][0]["reason"] == "translation_protected_span_review_required"
    assert required["cues"][0]["error"] == "protected span t² must be represented as t bình phương"
    assert required["cues"][0]["review_overrides"]["display_text"] == "sự thay đổi theo thời gian bình phương"

    required["status"] = "locked"
    required["cues"][0]["review_overrides"]["display_text"] = "Đồ thị là t²."
    required["cues"][0]["review_overrides"]["spoken_text"] = "Đồ thị là t bình phương."
    paths.artifact_path("review.locked.json").write_text(json.dumps(required, ensure_ascii=False), encoding="utf-8")

    assert run_translation(ctx) is False
    cues = json.loads(paths.artifact_path("dubbing_cues.v2.json").read_text(encoding="utf-8"))["cues"]
    assert cues[0]["display_text"] == "Đồ thị là t²."
    assert cues[0]["spoken_text"] == "Đồ thị là t bình phương."


class ReviewCueLLMProvider:
    async def complete_json(self, system_prompt: str, user_prompt: str, schema: dict) -> dict:
        payload = json.loads(user_prompt)
        return {
            "segments": [
                {
                    "segment_id": segment["segment_id"],
                    "vi_text": "Bản dịch trước review d r.",
                    "spoken_text": "Bản dịch trước review d r.",
                    "used_terms": ["dr"],
                    "length_ratio": 1.0,
                    "translation_warnings": [],
                }
                for segment in payload["target_segments"]
            ]
        }


class DenseTranslationLLMProvider(ReviewCueLLMProvider):
    async def complete_json(self, system_prompt: str, user_prompt: str, schema: dict) -> dict:
        payload = json.loads(user_prompt)
        return {
            "segments": [
                {
                    "segment_id": segment["segment_id"],
                    "vi_text": "Nội dung kỹ thuật này quá dài để đọc trong cửa sổ ngắn.",
                    "spoken_text": "Nội dung kỹ thuật này quá dài để đọc trong cửa sổ ngắn.",
                    "used_terms": [],
                    "length_ratio": 1.0,
                    "translation_warnings": [],
                }
                for segment in payload["target_segments"]
            ]
        }


def test_review_required_items_are_chronological_and_include_timing() -> None:
    cues = [
        {
            "cue_id": "cue_late",
            "start_ms": 3000,
            "end_ms": 4000,
            "duration_ms": 1000,
            "source_text_raw": "late raw",
            "source_text": "late normalized",
            "display_text": "late display",
            "spoken_text": "late spoken",
            "normalization_edits": [{"rule_id": "late"}],
        },
        {
            "cue_id": "cue_early",
            "start_ms": 1000,
            "end_ms": 1800,
            "duration_ms": 800,
            "source_text_raw": "early raw",
            "source_text": "early normalized",
            "display_text": "early display",
            "spoken_text": "early spoken",
            "risk_flags": ["tts_timing_density_high"],
        },
    ]

    items = _review_required_items(cues)

    assert [item["cue_id"] for item in items] == ["cue_late"]
    assert items[0]["start_ms"] == 3000


class NoCallLLMProvider:
    async def complete_json(self, system_prompt: str, user_prompt: str, schema: dict) -> dict:
        raise AssertionError("cached translation block should be reused")


def test_cached_translation_protected_span_violation_requires_review_without_failing(tmp_path: Path) -> None:
    paths = WorkspacePaths.create(tmp_path, "job_cached_protected_review")
    _write_segments(paths, [{"segment_id": "seg_000001", "start_ms": 0, "end_ms": 4000}])
    paths.artifact_path("transcript.v1.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "segments": [
                    {
                        "segment_id": "seg_000001",
                        "start_ms": 0,
                        "end_ms": 4000,
                        "duration_ms": 4000,
                        "source_text": "The graph is y of t squared.",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    paths.artifact_path("glossary.locked.json").write_text(
        json.dumps({"schema_version": "1.0", "domain": "mathematics", "status": "locked", "terms": []}),
        encoding="utf-8",
    )
    raw_path = paths.raw_dir / "translation" / "block_000001.json"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "segments": [
                    {
                        "segment_id": "cue_bb78da130c88",
                        "vi_text": "Đồ thị là y theo t bình phương.",
                        "spoken_text": "Đồ thị là y theo t bình phương.",
                        "used_terms": [],
                        "length_ratio": 1.0,
                        "translation_warnings": [],
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    checkpoint = SegmentCheckpointStore.create(
        paths.artifact_path("translation_blocks.v1.json"),
        stage=StageName.TRANSLATION.value,
        segment_ids=["block_000001"],
    )
    checkpoint.mark("block_000001", StageStatus.COMPLETED, artifact=paths.to_relative(raw_path))
    checkpoint.save()
    store = CheckpointStore.create(paths.job_state_file, job_id="job_cached_protected_review", input_file=Path("input/video.mp4"))
    manifest = ArtifactManifest.create("job_cached_protected_review", paths.manifest_file)
    ctx = StageContext(
        paths=paths,
        store=store,
        manifest=manifest,
        ffmpeg=None,
        provider_mode="openai_compatible",
        provider_bundle=ProviderBundle(asr=object(), llm=NoCallLLMProvider(), tts=object()),
        config=DubberConfig(
            project=ProjectConfig(domain="mathematics", domain_profile="calculus"),
            dubbing_cues=DubbingCueConfig(4000, 1000, 6000),
        ),
    )

    with pytest.raises(AssertionError, match="cached translation block should be reused"):
        run_translation(ctx)


def test_translation_review_required_pauses_and_locked_review_overrides_text(tmp_path: Path) -> None:
    paths = WorkspacePaths.create(tmp_path, "job_review_required")
    _write_segments(paths, [{"segment_id": "seg_000001", "start_ms": 0, "end_ms": 4000}])
    paths.artifact_path("transcript.v1.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "segments": [
                    {
                        "segment_id": "seg_000001",
                        "start_ms": 0,
                        "end_ms": 4000,
                        "duration_ms": 4000,
                        "source_text_raw": "The thickness is doctor.",
                        "source_text": "The thickness is dr.",
                        "source_text_normalized": "The thickness is dr.",
                        "normalization_confidence": 0.92,
                        "normalization_edits": [
                            {
                                "rule_id": "calculus.doctor_to_dr",
                                "original": "doctor",
                                "normalized": "dr",
                                "confidence": 0.92,
                            }
                        ],
                        "risk_flags": ["source_normalized_calculus_notation"],
                        "words": [
                            {"text": "The", "start_ms": 0, "end_ms": 200},
                            {"text": "thickness", "start_ms": 300, "end_ms": 800},
                            {"text": "is", "start_ms": 900, "end_ms": 1000},
                            {"text": "dr.", "start_ms": 1100, "end_ms": 1300},
                        ],
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    paths.artifact_path("glossary.locked.json").write_text(
        json.dumps({"schema_version": "1.0", "domain": "mathematics", "status": "locked", "terms": []}),
        encoding="utf-8",
    )
    store = CheckpointStore.create(paths.job_state_file, job_id="job_review_required", input_file=Path("input/video.mp4"))
    manifest = ArtifactManifest.create("job_review_required", paths.manifest_file)
    ctx = StageContext(
        paths=paths,
        store=store,
        manifest=manifest,
        ffmpeg=None,
        provider_mode="openai_compatible",
        provider_bundle=ProviderBundle(asr=object(), llm=ReviewCueLLMProvider(), tts=object()),
        config=DubberConfig(
            project=ProjectConfig(domain="mathematics", domain_profile="calculus"),
            dubbing_cues=DubbingCueConfig(4000, 1000, 6000),
        ),
    )

    assert run_translation(ctx) is True
    required = json.loads(paths.artifact_path("review.required.json").read_text(encoding="utf-8"))
    assert required["status"] == "required"
    assert required["cues"][0]["reason"] == "source_normalization_review_required"
    assert required["cues"][0]["source_text_raw"] == "The thickness is doctor."

    required["status"] = "locked"
    required["cues"][0]["review_overrides"]["display_text"] = "Bản dịch đã review d r."
    required["cues"][0]["review_overrides"]["spoken_text"] = "Bản dịch đã review d r."
    paths.artifact_path("review.locked.json").write_text(json.dumps(required, ensure_ascii=False), encoding="utf-8")

    assert run_translation(ctx) is False
    cues_v2 = json.loads(paths.artifact_path("dubbing_cues.v2.json").read_text(encoding="utf-8"))["cues"]
    assert cues_v2[0]["display_text"] == "Bản dịch đã review d r."
    assert cues_v2[0]["spoken_text"] == "Bản dịch đã review d r."


def test_translation_locked_review_applies_safe_timeline_override(tmp_path: Path) -> None:
    paths = WorkspacePaths.create(tmp_path, "job_review_timeline")
    _write_segments(paths, [{"segment_id": "seg_000001", "start_ms": 0, "end_ms": 4000}])
    paths.artifact_path("transcript.v1.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "segments": [
                    {
                        "segment_id": "seg_000001",
                        "start_ms": 0,
                        "end_ms": 4000,
                        "duration_ms": 4000,
                        "source_text_raw": "The thickness is doctor.",
                        "source_text": "The thickness is dr.",
                        "source_text_normalized": "The thickness is dr.",
                        "normalization_confidence": 0.92,
                        "normalization_edits": [{"rule_id": "calculus.doctor_to_dr"}],
                        "risk_flags": ["source_normalized_calculus_notation"],
                        "words": [
                            {"text": "The", "start_ms": 0, "end_ms": 200},
                            {"text": "thickness", "start_ms": 300, "end_ms": 800},
                            {"text": "is", "start_ms": 900, "end_ms": 1000},
                            {"text": "dr.", "start_ms": 1100, "end_ms": 1300},
                        ],
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    paths.artifact_path("glossary.locked.json").write_text(
        json.dumps({"schema_version": "1.0", "domain": "mathematics", "status": "locked", "terms": []}),
        encoding="utf-8",
    )
    store = CheckpointStore.create(paths.job_state_file, job_id="job_review_timeline", input_file=Path("input/video.mp4"))
    manifest = ArtifactManifest.create("job_review_timeline", paths.manifest_file)
    ctx = StageContext(
        paths=paths,
        store=store,
        manifest=manifest,
        ffmpeg=None,
        provider_mode="openai_compatible",
        provider_bundle=ProviderBundle(asr=object(), llm=ReviewCueLLMProvider(), tts=object()),
        config=DubberConfig(
            project=ProjectConfig(domain="mathematics", domain_profile="calculus"),
            dubbing_cues=DubbingCueConfig(4000, 1000, 6000),
        ),
    )

    assert run_translation(ctx) is True
    required = json.loads(paths.artifact_path("review.required.json").read_text(encoding="utf-8"))
    required["status"] = "locked"
    required["cues"][0]["review_overrides"]["start_ms"] = 120
    required["cues"][0]["review_overrides"]["end_ms"] = 3880
    paths.artifact_path("review.locked.json").write_text(json.dumps(required, ensure_ascii=False), encoding="utf-8")

    assert run_translation(ctx) is False
    cues_v2 = json.loads(paths.artifact_path("dubbing_cues.v2.json").read_text(encoding="utf-8"))["cues"]
    assert cues_v2[0]["start_ms"] == 120
    assert cues_v2[0]["end_ms"] == 3880
    assert cues_v2[0]["duration_ms"] == 3760
    timeline = json.loads(paths.artifact_path("speech_timeline.v1.json").read_text(encoding="utf-8"))
    assert timeline["speech_intervals"][0]["start_ms"] == 120


def test_translation_locked_review_rejects_overlapping_timeline_override(tmp_path: Path) -> None:
    paths = WorkspacePaths.create(tmp_path, "job_review_timeline_overlap")
    segments = [
        {"segment_id": "seg_000001", "start_ms": 0, "end_ms": 2000},
        {"segment_id": "seg_000002", "start_ms": 2500, "end_ms": 4500},
    ]
    _write_segments(paths, segments)
    _write_transcript(paths, segments)
    paths.artifact_path("glossary.locked.json").write_text(
        json.dumps({"schema_version": "1.0", "domain": "mathematics", "status": "locked", "terms": []}),
        encoding="utf-8",
    )
    cue_id = str(build_dubbing_cues(
        [
            {
                **segment,
                "source_text": f"source {segment['segment_id']}",
            }
            for segment in segments
        ],
        target_duration_ms=2000,
        min_duration_ms=1000,
        max_duration_ms=2200,
    )[0]["cue_id"])
    locked = {
        "schema_version": "1.0",
        "status": "locked",
        "cues": [
            {
                "cue_id": cue_id,
                "review_overrides": {
                    "start_ms": 0,
                    "end_ms": 3000,
                },
            }
        ],
    }
    paths.artifact_path("review.locked.json").write_text(json.dumps(locked), encoding="utf-8")
    store = CheckpointStore.create(
        paths.job_state_file,
        job_id="job_review_timeline_overlap",
        input_file=Path("input/video.mp4"),
    )
    manifest = ArtifactManifest.create("job_review_timeline_overlap", paths.manifest_file)
    ctx = StageContext(
        paths=paths,
        store=store,
        manifest=manifest,
        ffmpeg=None,
        provider_mode="openai_compatible",
        provider_bundle=ProviderBundle(asr=object(), llm=ReviewCueLLMProvider(), tts=object()),
        config=DubberConfig(
            project=ProjectConfig(domain="mathematics", domain_profile="calculus"),
            dubbing_cues=DubbingCueConfig(2000, 1000, 2200),
        ),
    )

    with pytest.raises(ValueError, match="overlaps next cue"):
        run_translation(ctx)


def test_review_checksum_ignores_model_generated_translation_text() -> None:
    original = [{
        "cue_id": "cue_stable",
        "start_ms": 100,
        "end_ms": 2100,
        "source_text": "Stable source text.",
        "semantic_unit_ids": ["semantic_1"],
        "display_text": "Bản dịch đầu.",
        "spoken_text": "Bản dịch đầu.",
    }]
    retried = [{**original[0], "display_text": "Bản dịch khác.", "spoken_text": "Bản dịch khác."}]

    assert _review_cue_set_checksum(original) == _review_cue_set_checksum(retried)
    assert _cue_set_checksum(original) != _cue_set_checksum(retried)


def test_review_lock_reopens_for_new_high_risk_trigger() -> None:
    original = [{
        "cue_id": "cue_stable",
        "start_ms": 100,
        "end_ms": 2100,
        "source_text": "Stable source text.",
        "semantic_unit_ids": ["semantic_1"],
        "risk_flags": [],
    }]
    locked = {
        "cue_set_checksum": _review_cue_set_checksum(original),
        "cues": [{
            "cue_id": "cue_stable",
            "review_trigger_ids": [],
            "review_overrides": {
                "source_text_normalized": "Stable source text.",
                "display_text": "Bản dịch đã duyệt.",
                "start_ms": 100,
                "end_ms": 2100,
            },
        }],
    }
    current = [{**original[0], "risk_flags": ["semantic_validation_failed"]}]

    _apply_review_locked(current, locked)

    assert [item["cue_id"] for item in _review_required_items(current)] == ["cue_stable"]


def test_review_lock_ignores_unchanged_timing_when_source_cues_slightly_overlap() -> None:
    cues = [
        {
            "cue_id": "cue_reviewed",
            "start_ms": 90_344,
            "end_ms": 94_964,
            "duration_ms": 4_620,
            "source_text": "Reviewed source.",
            "display_text": "Bản dịch cũ.",
            "spoken_text": "Bản dịch cũ.",
            "semantic_unit_ids": ["semantic_1"],
            "risk_flags": [],
        },
        {
            "cue_id": "cue_next",
            "start_ms": 94_960,
            "end_ms": 105_500,
            "duration_ms": 10_540,
            "source_text": "Next source.",
            "display_text": "Câu tiếp theo.",
            "spoken_text": "Câu tiếp theo.",
            "semantic_unit_ids": ["semantic_2"],
            "risk_flags": [],
        },
    ]
    locked = {
        "cue_set_checksum": _review_cue_set_checksum(cues),
        "cues": [{
            "cue_id": "cue_reviewed",
            "review_trigger_ids": [],
            "review_overrides": {
                "display_text": "Bản dịch đã duyệt.",
                "spoken_text": "Bản dịch đã duyệt.",
                "start_ms": 90_344,
                "end_ms": 94_964,
            },
        }],
    }

    _apply_review_locked(cues, locked)

    assert cues[0]["display_text"] == "Bản dịch đã duyệt."
    assert cues[0]["start_ms"] == 90_344
    assert cues[0]["end_ms"] == 94_964


def test_review_lock_covers_previously_approved_high_risk_trigger() -> None:
    cue = {
        "cue_id": "cue_stable",
        "start_ms": 100,
        "end_ms": 2100,
        "duration_ms": 2000,
        "source_text": "Stable source text.",
        "source_text_raw": "Stable source text.",
        "semantic_unit_ids": ["semantic_1"],
        "risk_flags": ["semantic_validation_failed"],
    }
    required_item = _review_required_items([cue])[0]
    locked = {
        "cue_set_checksum": _review_cue_set_checksum([cue]),
        "cues": [{
            "cue_id": "cue_stable",
            "review_trigger_ids": required_item["review_trigger_ids"],
            "review_overrides": required_item["review_overrides"],
        }],
    }
    current = [dict(cue)]

    _apply_review_locked(current, locked)

    assert _review_required_items(current) == []


def test_review_lock_reopens_when_hard_translation_error_persists() -> None:
    cue = {
        "cue_id": "cue_stable",
        "start_ms": 100,
        "end_ms": 2100,
        "duration_ms": 2000,
        "source_text": "Stable source text.",
        "source_text_raw": "Stable source text.",
        "semantic_unit_ids": ["semantic_1"],
        "risk_flags": [],
        "translation_spoken_text_errors": ["spoken_text is required"],
    }
    locked = {
        "cue_set_checksum": _review_cue_set_checksum([cue]),
        "cues": [{
            "cue_id": "cue_stable",
            "review_trigger_ids": [],
            "review_overrides": {
                "source_text_normalized": "Stable source text.",
                "display_text": "Bản dịch đã duyệt.",
                "spoken_text": "",
                "start_ms": 100,
                "end_ms": 2100,
            },
        }],
    }
    current = [dict(cue)]

    _apply_review_locked(current, locked)

    assert [item["reason"] for item in _review_required_items(current)] == [
        "translation_spoken_text_review_required"
    ]


def test_legacy_review_lock_survives_translation_retry_when_source_and_timing_match() -> None:
    original = [{
        "cue_id": "cue_stable",
        "start_ms": 100,
        "end_ms": 2100,
        "source_text": "Stable source text.",
        "semantic_unit_ids": ["semantic_1"],
        "display_text": "Bản dịch đầu.",
        "spoken_text": "Bản dịch đầu.",
    }]
    retried = [{**original[0], "display_text": "Bản dịch khác.", "spoken_text": "Bản dịch khác."}]
    legacy_lock = {
        "schema_version": "1.0",
        "cue_set_checksum": _cue_set_checksum(original),
        "cues": [{
            "cue_id": "cue_stable",
            "review_overrides": {
                "source_text_normalized": "Stable source text.",
                "display_text": "Bản dịch đã duyệt.",
                "spoken_text": "Bản dịch đã duyệt.",
                "start_ms": 100,
                "end_ms": 2100,
            },
        }],
    }

    _apply_review_locked(retried, legacy_lock)

    assert retried[0]["review_status"] == "locked"
    assert retried[0]["display_text"] == "Bản dịch đã duyệt."
    assert retried[0]["spoken_text"] == "Bản dịch đã duyệt."


def test_legacy_review_lock_applies_matching_items_when_other_cues_changed() -> None:
    current = [{
        "cue_id": "cue_stable",
        "start_ms": 100,
        "end_ms": 2100,
        "source_text": "Stable source text.",
        "display_text": "Bản dịch retry.",
    }]
    legacy_lock = {
        "cue_set_checksum": "legacy-translation-dependent-checksum",
        "cues": [
            {
                "cue_id": "cue_old_stable",
                "review_overrides": {
                    "source_text_normalized": "Stable source text.",
                    "display_text": "Bản dịch đã duyệt.",
                    "start_ms": 100,
                    "end_ms": 2100,
                },
            },
            {
                "cue_id": "cue_removed",
                "review_overrides": {
                    "source_text_normalized": "Removed source text.",
                    "display_text": "Không được áp dụng.",
                    "start_ms": 2200,
                    "end_ms": 3200,
                },
            },
        ],
    }

    _apply_review_locked(current, legacy_lock)

    assert current[0]["review_status"] == "locked"
    assert current[0]["display_text"] == "Bản dịch đã duyệt."


def test_legacy_review_lock_rejects_changed_source() -> None:
    cues = [{
        "cue_id": "cue_stable",
        "start_ms": 100,
        "end_ms": 2100,
        "source_text": "New source text.",
        "semantic_unit_ids": ["semantic_1"],
        "display_text": "Bản dịch mới.",
        "spoken_text": "Bản dịch mới.",
    }]
    legacy_lock = {
        "schema_version": "1.0",
        "cue_set_checksum": "legacy-translation-dependent-checksum",
        "cues": [{
            "cue_id": "cue_stable",
            "review_overrides": {
                "source_text_normalized": "Old source text.",
                "display_text": "Bản dịch cũ.",
                "start_ms": 100,
                "end_ms": 2100,
            },
        }],
    }

    _apply_review_locked(cues, legacy_lock)

    assert "review_status" not in cues[0]
    assert cues[0]["display_text"] == "Bản dịch mới."


def test_translation_stale_review_lock_does_not_approve_new_high_risk_cue(tmp_path: Path) -> None:
    paths = WorkspacePaths.create(tmp_path, "job_stale_review_lock")
    _write_segments(paths, [{"segment_id": "seg_000001", "start_ms": 0, "end_ms": 2000}])
    paths.artifact_path("transcript.v1.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "segments": [
                    {
                        "segment_id": "seg_000001",
                        "start_ms": 0,
                        "end_ms": 2000,
                        "duration_ms": 2000,
                        "source_text_raw": "Repeated raw text.",
                        "source_text": "Normalized text.",
                        "normalization_edits": [
                            {
                                "rule_id": "generic.repeated_asr_loop",
                                "original": "Repeated raw text.",
                                "normalized": "Normalized text.",
                            }
                        ],
                        "risk_flags": ["source_normalized_repetitive_asr_loop"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    paths.artifact_path("glossary.locked.json").write_text(
        json.dumps({"schema_version": "1.0", "domain": "AI", "status": "locked", "terms": []}),
        encoding="utf-8",
    )
    paths.artifact_path("review.locked.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "status": "locked",
                "cues": [{"cue_id": "cue_from_old_transcript", "review_overrides": {"spoken_text": "old"}}],
            }
        ),
        encoding="utf-8",
    )
    store = CheckpointStore.create(
        paths.job_state_file,
        job_id="job_stale_review_lock",
        input_file=Path("input/video.mp4"),
    )
    ctx = StageContext(
        paths=paths,
        store=store,
        manifest=ArtifactManifest.create("job_stale_review_lock", paths.manifest_file),
        ffmpeg=None,
        provider_mode="openai_compatible",
        provider_bundle=ProviderBundle(asr=object(), llm=ReviewCueLLMProvider(), tts=object()),
        config=DubberConfig(project=ProjectConfig(domain="AI")),
    )

    assert run_translation(ctx) is True
    required = json.loads(paths.artifact_path("review.required.json").read_text(encoding="utf-8"))
    assert required["cues"][0]["cue_id"] != "cue_from_old_transcript"


def test_translation_records_timing_density_as_advisory_without_blocking(tmp_path: Path) -> None:
    paths = WorkspacePaths.create(tmp_path, "job_tts_timing_review")
    segments = [{"segment_id": "seg_000001", "start_ms": 0, "end_ms": 1200}]
    _write_segments(paths, segments)
    _write_transcript(paths, segments)
    paths.artifact_path("glossary.locked.json").write_text(
        json.dumps({"schema_version": "1.0", "domain": "AI", "status": "locked", "terms": []}),
        encoding="utf-8",
    )
    ctx = StageContext(
        paths=paths,
        store=CheckpointStore.create(
            paths.job_state_file,
            job_id="job_tts_timing_review",
            input_file=Path("input/video.mp4"),
        ),
        manifest=ArtifactManifest.create("job_tts_timing_review", paths.manifest_file),
        ffmpeg=None,
        provider_mode="openai_compatible",
        provider_bundle=ProviderBundle(asr=object(), llm=DenseTranslationLLMProvider(), tts=object()),
        config=DubberConfig(
            project=ProjectConfig(domain="AI"),
            dubbing_cues=DubbingCueConfig(1200, 1000, 1600),
            tts_service=TTSServiceConfig(max_speedup_ratio=1.2),
        ),
    )

    assert run_translation(ctx) is True
    cues = json.loads(paths.artifact_path("dubbing_cues.v3.json").read_text(encoding="utf-8"))["cues"]
    assert "tts_timing_density_high" in cues[0]["risk_flags"]
    required = json.loads(paths.artifact_path("review.required.json").read_text(encoding="utf-8"))
    assert "risk:tts_timing_density_high" not in required["cues"][0]["review_trigger_ids"]


def test_translation_review_required_for_llm_source_normalization_suggestion(tmp_path: Path) -> None:
    paths = WorkspacePaths.create(tmp_path, "job_review_suggestion")
    _write_segments(paths, [{"segment_id": "seg_000001", "start_ms": 0, "end_ms": 4000}])
    paths.artifact_path("transcript.v1.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "segments": [
                    {
                        "segment_id": "seg_000001",
                        "start_ms": 0,
                        "end_ms": 4000,
                        "duration_ms": 4000,
                        "source_text_raw": "The doctor appears in notation.",
                        "source_text": "The doctor appears in notation.",
                        "source_text_normalized": "The doctor appears in notation.",
                        "normalization_confidence": 1.0,
                        "normalization_edits": [],
                        "normalization_suggestions": [
                            {
                                "candidate_id": "seg_000001:doctor:1",
                                "original": "doctor",
                                "suggested_normalized": "dr",
                                "confidence": 0.84,
                                "reason": "May be calculus notation.",
                                "rule_id": "llm.source_normalization_suggestion",
                            }
                        ],
                        "risk_flags": ["source_normalization_llm_suggestion"],
                        "words": [
                            {"text": "The", "start_ms": 0, "end_ms": 200},
                            {"text": "doctor", "start_ms": 300, "end_ms": 700},
                            {"text": "appears", "start_ms": 800, "end_ms": 1100},
                            {"text": "in", "start_ms": 1200, "end_ms": 1300},
                            {"text": "notation.", "start_ms": 1400, "end_ms": 1800},
                        ],
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    paths.artifact_path("glossary.locked.json").write_text(
        json.dumps({"schema_version": "1.0", "domain": "mathematics", "status": "locked", "terms": []}),
        encoding="utf-8",
    )
    store = CheckpointStore.create(paths.job_state_file, job_id="job_review_suggestion", input_file=Path("input/video.mp4"))
    manifest = ArtifactManifest.create("job_review_suggestion", paths.manifest_file)
    ctx = StageContext(
        paths=paths,
        store=store,
        manifest=manifest,
        ffmpeg=None,
        provider_mode="openai_compatible",
        provider_bundle=ProviderBundle(asr=object(), llm=ReviewCueLLMProvider(), tts=object()),
        config=DubberConfig(
            project=ProjectConfig(domain="mathematics", domain_profile="calculus"),
            dubbing_cues=DubbingCueConfig(4000, 1000, 6000),
        ),
    )

    assert run_translation(ctx) is True
    required = json.loads(paths.artifact_path("review.required.json").read_text(encoding="utf-8"))
    assert required["cues"][0]["normalization_edits"] == []
    assert required["cues"][0]["normalization_suggestions"][0]["suggested_normalized"] == "dr"


def test_translation_requires_review_for_high_risk_vad_boundary(tmp_path: Path) -> None:
    paths = WorkspacePaths.create(tmp_path, "job_review_vad_boundary")
    segments = [{"segment_id": "seg_000001", "start_ms": 0, "end_ms": 4000}]
    _write_segments(paths, segments)
    _write_transcript(paths, segments)
    transcript_path = paths.artifact_path("transcript.v1.json")
    transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
    transcript["segments"][0].update({
        "source_text_raw": "source seg_000001",
        "risk_flags": ["hard_split"],
        "vad_split_reason": "vad_hard_split",
        "vad_risk_flags": ["hard_split"],
        "words": [
            {"text": "source", "start_ms": 0, "end_ms": 1000},
            {"text": "seg_000001", "start_ms": 1200, "end_ms": 3000},
        ],
    })
    transcript_path.write_text(json.dumps(transcript), encoding="utf-8")
    paths.artifact_path("glossary.locked.json").write_text(
        json.dumps({"schema_version": "1.0", "domain": "mathematics", "status": "locked", "terms": []}),
        encoding="utf-8",
    )
    store = CheckpointStore.create(
        paths.job_state_file,
        job_id="job_review_vad_boundary",
        input_file=Path("input/video.mp4"),
    )
    manifest = ArtifactManifest.create("job_review_vad_boundary", paths.manifest_file)
    ctx = StageContext(
        paths=paths,
        store=store,
        manifest=manifest,
        ffmpeg=None,
        provider_mode="openai_compatible",
        provider_bundle=ProviderBundle(asr=object(), llm=ReviewCueLLMProvider(), tts=object()),
        config=DubberConfig(
            project=ProjectConfig(domain="mathematics", domain_profile="calculus"),
            dubbing_cues=DubbingCueConfig(4000, 1000, 6000),
        ),
    )

    assert run_translation(ctx) is True
    required = json.loads(paths.artifact_path("review.required.json").read_text(encoding="utf-8"))
    assert required["cues"][0]["reason"] == "asr_timeline_review_required"
    assert required["cues"][0]["risk_flags"] == ["hard_split", "semantic_validation_failed"]


def test_translation_attaches_normalization_review_only_to_affected_child_cue(tmp_path: Path) -> None:
    paths = WorkspacePaths.create(tmp_path, "job_review_affected_cue")
    _write_segments(paths, [{"segment_id": "seg_000001", "start_ms": 0, "end_ms": 3500}])
    paths.artifact_path("transcript.v1.json").write_text(
        json.dumps({
            "schema_version": "1.0",
            "segments": [{
                "segment_id": "seg_000001",
                "start_ms": 0,
                "end_ms": 3500,
                "duration_ms": 3500,
                "source_text_raw": "Intro words. thickness doctor.",
                "source_text": "Intro words. thickness dr.",
                "source_text_normalized": "Intro words. thickness dr.",
                "normalization_confidence": 0.92,
                "normalization_edits": [{
                    "rule_id": "calculus.doctor_to_dr",
                    "original": "doctor",
                    "normalized": "dr",
                    "start_char": 23,
                    "end_char": 29,
                    "confidence": 0.92,
                    "reason": "calculus context",
                }],
                "risk_flags": ["source_normalized_calculus_notation"],
                "words": [
                    {"text": "Intro", "raw_text": "Intro", "start_ms": 0, "end_ms": 400},
                    {"text": "words.", "raw_text": "words.", "start_ms": 500, "end_ms": 1000},
                    {"text": "thickness", "raw_text": "thickness", "start_ms": 2500, "end_ms": 3000},
                    {"text": "dr.", "raw_text": "doctor.", "start_ms": 3100, "end_ms": 3500},
                ],
            }],
        }),
        encoding="utf-8",
    )
    paths.artifact_path("glossary.locked.json").write_text(
        json.dumps({"schema_version": "1.0", "domain": "mathematics", "status": "locked", "terms": []}),
        encoding="utf-8",
    )
    store = CheckpointStore.create(
        paths.job_state_file,
        job_id="job_review_affected_cue",
        input_file=Path("input/video.mp4"),
    )
    manifest = ArtifactManifest.create("job_review_affected_cue", paths.manifest_file)
    ctx = StageContext(
        paths=paths,
        store=store,
        manifest=manifest,
        ffmpeg=None,
        provider_mode="openai_compatible",
        provider_bundle=ProviderBundle(asr=object(), llm=ReviewCueLLMProvider(), tts=object()),
        config=DubberConfig(
            project=ProjectConfig(domain="mathematics", domain_profile="calculus"),
            dubbing_cues=DubbingCueConfig(1000, 500, 1800),
        ),
    )

    assert run_translation(ctx) is True
    required = json.loads(paths.artifact_path("review.required.json").read_text(encoding="utf-8"))
    assert len(required["cues"]) == 1
    assert required["cues"][0]["source_text_raw"] == "thickness doctor."


def _write_segments(paths: WorkspacePaths, segments: list[dict[str, object]]) -> None:
    paths.artifact_path("segments.v1.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "job_id": paths.root.name,
                "source_audio": "audio/vocals.wav",
                "segments": [
                    {
                        "segment_id": segment["segment_id"],
                        "start_ms": segment["start_ms"],
                        "end_ms": segment["end_ms"],
                        "duration_ms": int(segment["end_ms"]) - int(segment["start_ms"]),
                    }
                    for segment in segments
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def _write_transcript(paths: WorkspacePaths, segments: list[dict[str, object]]) -> None:
    paths.artifact_path("transcript.v1.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "provider": {"type": "openai_compatible", "model": "provider-asr"},
                "segments": [
                    {
                        "segment_id": segment["segment_id"],
                        "start_ms": segment["start_ms"],
                        "end_ms": segment["end_ms"],
                        "source_text": f"source {segment['segment_id']}",
                        "confidence": 0.9,
                        "asr_warnings": [],
                        "raw_response_path": f"raw/asr/{segment['segment_id']}.json",
                    }
                    for segment in segments
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def test_boundary_selector_windows_large_timeline_and_handles_provider_error(tmp_path: Path) -> None:
    from dubber.pipeline.stages import _boundary_selector
    from dubber.providers.retry import ProviderRequestError

    captured_payloads = []

    class MockLLM:
        async def complete_structured_json(self, system_prompt, user_prompt, schema, **kwargs):
            payload = json.loads(user_prompt)
            captured_payloads.append(payload)
            allowed = payload["allowed_word_indices"]
            return {"word_indices": [allowed[len(allowed) // 2]], "confidence": 0.95}

    paths = WorkspacePaths.create(tmp_path, "job_test_boundary")
    store = CheckpointStore.create(paths.job_state_file, job_id="job_test_boundary", input_file=Path("input/video.mp4"))
    manifest = ArtifactManifest.create("job_test_boundary", paths.manifest_file)
    ctx = StageContext(
        paths=paths,
        store=store,
        manifest=manifest,
        ffmpeg=None,
        provider_mode="openai_compatible",
        provider_bundle=ProviderBundle(asr=object(), llm=MockLLM(), tts=object()),
        config=DubberConfig(),
    )

    selector = _boundary_selector(ctx)
    assert selector is not None

    words = [
        {"word_index": i, "text": f"word{i}.", "start_ms": i * 100, "end_ms": i * 100 + 80}
        for i in range(2000)
    ]
    allowed = [1000, 1005, 1010]
    result = selector(words, allowed, 15000)

    assert result == [1005]
    assert len(captured_payloads) == 1
    payload_words = captured_payloads[0]["words"]
    assert len(payload_words) < 100
    assert any(w["word_index"] == 1005 for w in payload_words)

    class FailingLLM:
        async def complete_structured_json(self, system_prompt, user_prompt, schema, **kwargs):
            raise ProviderRequestError(provider="llm", attempts=1, cause=RuntimeError("400 Bad Request"))

    ctx_failing = StageContext(
        paths=paths,
        store=store,
        manifest=manifest,
        ffmpeg=None,
        provider_mode="openai_compatible",
        provider_bundle=ProviderBundle(asr=object(), llm=FailingLLM(), tts=object()),
        config=DubberConfig(),
    )
    failing_selector = _boundary_selector(ctx_failing)
    assert failing_selector is not None
    fallback_result = failing_selector(words, allowed, 15000)
    assert fallback_result == []

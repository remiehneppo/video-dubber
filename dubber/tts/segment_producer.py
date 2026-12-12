from __future__ import annotations

from dubber.tts.speech import inference_text
from dubber.providers.tts_openai_compatible import OpenAICompatibleTTSProvider

import shutil

from collections.abc import Awaitable, Callable
from math import ceil
from pathlib import Path
from typing import Any

from dubber.core.enums import LLMRole
from dubber.core.io import read_json, write_json_atomic
from dubber.core.concurrency import ProviderConcurrency
from dubber.core.paths import WorkspacePaths
from dubber.domain.profiles import protected_translation_errors
from dubber.providers.factory import ProviderBundle, llm_for_role
from dubber.providers.ffmpeg import FFmpegAdapter
from dubber.tts.aligner import apply_time_stretch
from dubber.tts.audio_quality import (
    TTSQualityReport,
    analyze_tts_wav,
    compact_excessive_internal_silence,
    compact_internal_pauses_to_fit,
    trim_edge_silence,
)
from dubber.tts.clause_builder import build_tts_clauses
from dubber.tts.duration_planner import plan_segment_duration
from dubber.tts.mock import synthesize_silence_wav, synthesize_tone_wav
from dubber.tts.rephrase import (
    EquivalenceResult,
    judge_tts_equivalence,
    rephrase_preservation_errors,
    rephrase_tts_text,
)
from dubber.llm.request_executor import LLMRequestExecutor
from dubber.tts.semantic import SemanticMetrics, compare_tts_transcript


async def _run_llm_role(
    concurrency: object,
    role: str,
    operation: Callable[[], Awaitable[Any]],
) -> Any:
    if concurrency is None:
        return await operation()
    run_role = getattr(concurrency, "run_llm_role", None)
    if callable(run_role):
        return await run_role(role, operation)
    return await concurrency.run_llm(operation)  # type: ignore[attr-defined]


def produce_mock_tts_segment(*, paths: WorkspacePaths, segment: dict[str, Any]) -> dict[str, Any]:
    segment_id = str(segment["segment_id"])
    orig_ms = int(segment["duration_ms"])
    raw_audio_path = paths.tts_dir / f"{segment_id}.raw.wav"
    tts_duration_ms = max(100, int(orig_ms * 1.1))
    synthesize_tone_wav(raw_audio_path, tts_duration_ms)
    return realign_mock_segment(paths, segment, raw_audio_path, tts_duration_ms)


def realign_mock_segment(paths, segment, raw_audio_path, tts_duration_ms):
    return _align_segment(
        paths=paths,
        segment=segment,
        raw_audio_path=raw_audio_path,
        tts_duration_ms=tts_duration_ms,
        provider_metadata={},
    )


async def produce_provider_tts_rows(
    *,
    paths: WorkspacePaths,
    segment: dict[str, Any],
    text: str,
    provider_bundle: ProviderBundle,
    ffmpeg: FFmpegAdapter,
    next_segment_start_ms: int | None,
    clause_pause_threshold_ms: int = 700,
    **tts_options: Any,
) -> list[dict[str, Any]]:
    clauses = build_tts_clauses(segment, text, min_pause_ms=clause_pause_threshold_ms)
    rows: list[dict[str, Any]] = []
    for index, clause in enumerate(clauses):
        is_last_clause = index == len(clauses) - 1
        clause_next_start_ms = (
            next_segment_start_ms
            if is_last_clause
            else clauses[index + 1].start_ms + int(tts_options.get("start_delay_ms", 0))
        )
        row = await produce_provider_tts_segment(
            paths=paths,
            segment=clause.to_segment(),
            text=clause.translated_text,
            provider_bundle=provider_bundle,
            ffmpeg=ffmpeg,
            next_segment_start_ms=clause_next_start_ms,
            **tts_options,
        )
        row["parent_segment_id"] = clause.parent_segment_id
        row["clause_index"] = index + 1
        row["clause_count"] = len(clauses)
        row["source_clause_text"] = clause.source_text
        rows.append(row)
    return rows


def accept_semantic_tts_attempt(
    *,
    paths: WorkspacePaths,
    segment: dict[str, Any],
    text: str,
    accepted_attempt: dict[str, object],
    max_speedup_ratio: float,
    next_segment_start_ms: int | None,
    max_overflow_ms: int,
    overflow_reserve_ms: int,
    start_delay_ms: int,
) -> dict[str, Any]:
    segment_id = str(segment["segment_id"])
    audio_path = str(accepted_attempt.get("audio_path") or "")
    if not audio_path or accepted_attempt.get("semantic_ok") is not False:
        raise ValueError(f"{segment_id}: tts_semantic_acceptance_invalid")
    attempt_audio_path = paths.resolve_relative(audio_path)
    if not attempt_audio_path.is_file():
        raise ValueError(f"{segment_id}: tts_semantic_acceptance_audio_missing path={audio_path}")

    quality_attempts = [
        dict(item)
        for item in accepted_attempt.get("quality_attempts", [])
        if isinstance(item, dict)
    ]
    quality_sidecar: dict[str, Any] = {}
    if not quality_attempts or not str(accepted_attempt.get("final_text") or ""):
        quality_path = paths.raw_dir / "tts" / f"{segment_id}.quality.json"
        if quality_path.exists():
            quality_sidecar = read_json(quality_path)
            sidecar_attempts = [
                dict(item)
                for item in quality_sidecar.get("quality_attempts", [])
                if isinstance(item, dict)
            ]
            matching_attempt = next(
                (item for item in sidecar_attempts if str(item.get("audio_path") or "") == audio_path),
                None,
            )
            if matching_attempt is not None:
                accepted_attempt = {**matching_attempt, **accepted_attempt}
                quality_attempts = sidecar_attempts
    final_text = str(accepted_attempt.get("final_text") or quality_sidecar.get("final_text") or text)
    transcript = str(accepted_attempt.get("asr_transcript") or "")
    if not transcript or not quality_attempts:
        raise ValueError(f"{segment_id}: tts_semantic_acceptance_metadata_missing")

    quality_report = TTSQualityReport(
        ok=bool(accepted_attempt.get("ok", False)),
        duration_ms=int(accepted_attempt.get("duration_ms", 0)),
        rms=float(accepted_attempt.get("rms", 0.0)),
        peak=int(accepted_attempt.get("peak", 0)),
        clipped_sample_ratio=float(accepted_attempt.get("clipped_sample_ratio", 0.0)),
        leading_silence_ms=int(accepted_attempt.get("leading_silence_ms", 0)),
        trailing_silence_ms=int(accepted_attempt.get("trailing_silence_ms", 0)),
        max_internal_silence_ms=int(accepted_attempt.get("max_internal_silence_ms", 0)),
        warnings=[str(item) for item in accepted_attempt.get("warnings", [])],
    )
    if not quality_report.ok or quality_report.duration_ms <= 0:
        raise ValueError(f"{segment_id}: tts_semantic_acceptance_audio_quality_invalid")

    overflow_budget_ms = _overflow_budget_ms(
        segment,
        next_segment_start_ms,
        max_overflow_ms=max_overflow_ms,
        overflow_reserve_ms=overflow_reserve_ms,
        start_delay_ms=start_delay_ms,
    )
    available_ms = int(segment["duration_ms"]) + overflow_budget_ms
    required_speedup_ratio = quality_report.duration_ms / max(1, available_ms)
    if required_speedup_ratio > max_speedup_ratio:
        raise ValueError(
            f"{segment_id}: tts_duration_exceeds_max_speedup "
            f"duration_ms={quality_report.duration_ms} target_window_ms={available_ms} "
            f"required_speedup_ratio={required_speedup_ratio:.3f} "
            f"max_speedup_ratio={max_speedup_ratio:.3f}"
        )

    normalized_metrics = compare_tts_transcript(final_text, transcript)
    semantic_metrics = SemanticMetrics(
        expected_text=normalized_metrics.expected_text,
        transcript=normalized_metrics.transcript,
        cer=float(accepted_attempt.get("cer", normalized_metrics.cer)),
        token_recall=float(accepted_attempt.get("token_recall", normalized_metrics.token_recall)),
    )
    raw_audio_path = paths.tts_dir / f"{segment_id}.raw.wav"
    shutil.copy2(attempt_audio_path, raw_audio_path)
    row = _align_segment(
        paths=paths,
        segment=segment,
        raw_audio_path=raw_audio_path,
        tts_duration_ms=quality_report.duration_ms,
        provider_metadata={
            **dict(accepted_attempt.get("provider_metadata", {})),
            "manual_accept_semantic": True,
            "accepted_attempt_audio_path": audio_path,
        },
        quality_report=quality_report,
        quality_attempts=quality_attempts,
        synthesis_attempts=int(accepted_attempt.get("attempt", len(quality_attempts))),
        rephrase_attempts=0,
        final_text=final_text,
        source_text=text,
        max_speedup_ratio=max_speedup_ratio,
        max_overflow_ms=overflow_budget_ms,
        start_delay_ms=start_delay_ms,
        semantic_metrics=semantic_metrics,
    )
    write_json_atomic(
        paths.raw_dir / "tts" / f"{segment_id}.quality.json",
        {
            "schema_version": "1.0",
            "cue_id": segment_id,
            "status": "completed",
            "final_text": final_text,
            "quality_attempts": quality_attempts,
            "manual_decision": "accept_semantic",
        },
    )
    return row



async def produce_provider_tts_segment(
    *,
    paths: WorkspacePaths,
    segment: dict[str, Any],
    text: str,
    provider_bundle: ProviderBundle,
    ffmpeg: FFmpegAdapter,
    voice: str = "default",
    quality_retry_attempts: int = 3,
    rephrase_attempts: int = 2,
    max_speedup_ratio: float = 1.3,
    min_rms: float = 500,
    silence_rms_threshold: int = 120,
    max_edge_silence_ms: int = 1200,
    max_internal_silence_ms: int = 2500,
    clipping_peak_threshold: int = 32760,
    max_clipped_sample_ratio: float = 0.001,
    next_segment_start_ms: int | None = None,
    max_overflow_ms: int = 6_000,
    overflow_reserve_ms: int = 120,
    start_delay_ms: int = 0,
    retained_edge_silence_ms: int = 100,
    semantic_validation_enabled: bool = True,
    semantic_max_cer: float = 0.25,
    semantic_min_token_recall: float = 0.85,
    semantic_retry_attempts: int = 3,
    allow_timing_overflow: bool = False,
    allow_destructive_omit: bool = False,
    concurrency: ProviderConcurrency | None = None,
    llm_request_executor: LLMRequestExecutor | None = None,
    initial_audio: bytes | None = None,
    reused_raw: bool = False,
    require_rephrase_approval: bool = False,
    check_pause=None,
) -> dict[str, Any]:
    segment_id = str(segment["segment_id"])
    raw_audio_path = paths.tts_dir / f"{segment_id}.raw.wav"
    overflow_budget_ms = _overflow_budget_ms(
        segment,
        next_segment_start_ms,
        max_overflow_ms=max_overflow_ms,
        overflow_reserve_ms=overflow_reserve_ms,
        start_delay_ms=start_delay_ms,
    )
    if not text.strip():
        if str(segment.get("source_text", "")).strip() and not allow_destructive_omit:
            raise ValueError(f"{segment_id}: tts_nonempty_source_cannot_be_silenced")
        original_text = str(
            segment.get("spoken_text") or segment.get("translated_text") or text
        ).strip()
        tts_duration_ms = int(segment["duration_ms"])
        synthesize_silence_wav(raw_audio_path, tts_duration_ms)
        row = _align_segment(
            paths=paths,
            segment=segment,
            raw_audio_path=raw_audio_path,
            tts_duration_ms=tts_duration_ms,
            provider_metadata={"content_type": "audio/wav", "generated_silence": True},
            synthesis_attempts=0,
            rephrase_attempts=0,
            final_text="",
            source_text=original_text,
            max_speedup_ratio=max_speedup_ratio,
            max_overflow_ms=overflow_budget_ms,
            start_delay_ms=start_delay_ms,
            semantic_metrics=compare_tts_transcript("", ""),
        )
        if allow_destructive_omit:
            row["manual_decision"] = "destructive_omit"
        return row

    tts_voice = voice if voice != "default" else getattr(provider_bundle.tts, "voice", voice)
    speech = segment.get("speech", {})
    tts_voice = speech.get("voice") or tts_voice
    options = {"phoneme_dict": speech["phoneme_dict"]} if speech.get("phoneme_dict") else {}
    if isinstance(provider_bundle.tts, OpenAICompatibleTTSProvider):
        options["check_pause"] = check_pause
    source_text = text
    current_text = text
    synthesis_attempts = 0
    rephrase_count = 0
    quality_attempts: list[dict[str, object]] = []
    provider_metadata: dict[str, Any] = {}
    last_report: TTSQualityReport | None = None
    semantic_metrics: SemanticMetrics | None = None
    equivalence_result: EquivalenceResult | None = None
    waveform_failures = 0
    semantic_failures = 0
    orig_ms = int(segment["duration_ms"])

    while True:
        accepted = False
        attempt_budget = max(1, quality_retry_attempts) + max(1, semantic_retry_attempts) - 1
        for _ in range(attempt_budget):
            if check_pause is not None:
                check_pause()
            synthesis_attempts += 1
            attempt_path = paths.tts_dir / f"{segment_id}.attempt_{synthesis_attempts:03d}.wav"
            prepared = inference_text(current_text, speech)
            if synthesis_attempts == 1 and initial_audio is not None:
                tts_result = provider_bundle.tts.write_audio(initial_audio, attempt_path)
                tts_result.provider_metadata["reused_raw" if reused_raw else "batch"] = True
            elif concurrency is None:
                tts_result = await provider_bundle.tts.synthesize(
                    prepared, voice=tts_voice, output_path=attempt_path, **options
                )
            else:
                tts_result = await concurrency.run_tts(
                    lambda: provider_bundle.tts.synthesize(
                        prepared, voice=tts_voice, output_path=attempt_path, **options
                    )
                )
            provider_metadata = tts_result.provider_metadata
            tts_duration_ms = tts_result.duration_ms or ffmpeg.duration_ms(tts_result.audio_path)
            last_report = analyze_tts_wav(
                tts_result.audio_path,
                min_rms=min_rms,
                silence_rms_threshold=silence_rms_threshold,
                max_edge_silence_ms=max_edge_silence_ms,
                max_internal_silence_ms=max_internal_silence_ms,
                clipping_peak_threshold=clipping_peak_threshold,
                max_clipped_sample_ratio=max_clipped_sample_ratio,
            )
            tts_duration_ms = last_report.duration_ms or tts_duration_ms
            quality_attempts.append(last_report.to_dict())
            quality_attempts[-1].update({
                "attempt": synthesis_attempts,
                "audio_path": paths.to_relative(tts_result.audio_path),
                "provider_metadata": provider_metadata,
                "duration_ms": tts_duration_ms,
            })
            if any(warning in last_report.warnings for warning in ("tts_audio_leading_silence", "tts_audio_trailing_silence")):
                duration_before_trim_ms = tts_duration_ms
                if trim_edge_silence(
                    tts_result.audio_path,
                    silence_rms_threshold=silence_rms_threshold,
                    retained_edge_silence_ms=retained_edge_silence_ms,
                ):
                    last_report = analyze_tts_wav(
                        tts_result.audio_path,
                        min_rms=min_rms,
                        silence_rms_threshold=silence_rms_threshold,
                        max_edge_silence_ms=max_edge_silence_ms,
                        max_internal_silence_ms=max_internal_silence_ms,
                        clipping_peak_threshold=clipping_peak_threshold,
                        max_clipped_sample_ratio=max_clipped_sample_ratio,
                    )
                    tts_duration_ms = last_report.duration_ms or tts_duration_ms
                    quality_attempts.append(last_report.to_dict())
                    provider_metadata = {
                        **provider_metadata,
                        "edge_silence_trimmed": True,
                        "duration_before_edge_trim_ms": duration_before_trim_ms,
                        "duration_after_edge_trim_ms": tts_duration_ms,
                    }
            if "tts_audio_internal_silence" in last_report.warnings:
                duration_before_compaction_ms = tts_duration_ms
                if compact_excessive_internal_silence(
                    tts_result.audio_path,
                    silence_rms_threshold=silence_rms_threshold,
                    max_internal_silence_ms=max_internal_silence_ms,
                ):
                    last_report = analyze_tts_wav(
                        tts_result.audio_path,
                        min_rms=min_rms,
                        silence_rms_threshold=silence_rms_threshold,
                        max_edge_silence_ms=max_edge_silence_ms,
                        max_internal_silence_ms=max_internal_silence_ms,
                        clipping_peak_threshold=clipping_peak_threshold,
                        max_clipped_sample_ratio=max_clipped_sample_ratio,
                    )
                    tts_duration_ms = last_report.duration_ms or tts_duration_ms
                    quality_attempts.append(last_report.to_dict())
                    provider_metadata = {
                        **provider_metadata,
                        "internal_silence_compacted": True,
                        "duration_before_compaction_ms": duration_before_compaction_ms,
                        "duration_after_compaction_ms": tts_duration_ms,
                    }
            quality_attempts[-1].update({
                "attempt": synthesis_attempts,
                "audio_path": paths.to_relative(tts_result.audio_path),
                "provider_metadata": provider_metadata,
                "duration_ms": tts_duration_ms,
            })
            _write_quality_trace(paths, segment_id, current_text, quality_attempts, status="running")
            if not last_report.ok:
                waveform_failures += 1
                if waveform_failures >= max(1, quality_retry_attempts):
                    break
                continue
            if semantic_validation_enabled and provider_bundle.asr is not None:
                if concurrency is None:
                    asr_result = await provider_bundle.asr.transcribe(tts_result.audio_path, language="vi")
                else:
                    asr_result = await concurrency.run_asr(
                        lambda: provider_bundle.asr.transcribe(tts_result.audio_path, language="vi")
                    )
                semantic_metrics = compare_tts_transcript(current_text, asr_result.text)
                quality_attempts[-1].update({
                    "asr_transcript": asr_result.text,
                    "cer": semantic_metrics.cer,
                    "token_recall": semantic_metrics.token_recall,
                    "semantic_ok": semantic_metrics.ok(
                        max_cer=semantic_max_cer,
                        min_token_recall=semantic_min_token_recall,
                    ),
                })
                _write_quality_trace(paths, segment_id, current_text, quality_attempts, status="running")
                if not quality_attempts[-1]["semantic_ok"]:
                    semantic_failures += 1
                    if semantic_failures >= max(1, semantic_retry_attempts):
                        break
                    continue
            else:
                semantic_metrics = compare_tts_transcript(current_text, current_text)
                quality_attempts[-1].update({
                    "asr_transcript": current_text,
                    "cer": 0.0,
                    "token_recall": 1.0,
                    "semantic_ok": True,
                    "semantic_skipped": True,
                })
                _write_quality_trace(paths, segment_id, current_text, quality_attempts, status="running")
            tts_result.audio_path.replace(raw_audio_path)
            _write_quality_trace(paths, segment_id, current_text, quality_attempts, status="completed")
            accepted = True
            break
        if not accepted:
            if last_report is not None and last_report.ok and semantic_metrics is not None:
                error = (
                    f"{segment_id}: tts_semantic_quality_failed "
                    f"cer={semantic_metrics.cer} token_recall={semantic_metrics.token_recall} "
                    f"attempts={semantic_failures}"
                )
                _write_quality_trace(paths, segment_id, current_text, quality_attempts, status="failed", final_error=error)
                raise ValueError(error)
            error = _tts_quality_error(
                segment_id,
                text=current_text,
                synthesis_attempts=synthesis_attempts,
                rephrase_attempts=rephrase_count,
                report=last_report,
            )
            _write_quality_trace(paths, segment_id, current_text, quality_attempts, status="failed", final_error=str(error))
            raise error

        assert last_report is not None
        available_ms = orig_ms + overflow_budget_ms
        if tts_duration_ms > available_ms:
            if compact_internal_pauses_to_fit(
                raw_audio_path,
                target_duration_ms=available_ms,
                silence_rms_threshold=silence_rms_threshold,
            ):
                last_report = analyze_tts_wav(
                    raw_audio_path,
                    min_rms=min_rms,
                    silence_rms_threshold=silence_rms_threshold,
                    max_edge_silence_ms=max_edge_silence_ms,
                    max_internal_silence_ms=max_internal_silence_ms,
                    clipping_peak_threshold=clipping_peak_threshold,
                    max_clipped_sample_ratio=max_clipped_sample_ratio,
                )
                tts_duration_ms = last_report.duration_ms or tts_duration_ms
                provider_metadata = {
                    **provider_metadata,
                    "micro_pauses_compacted": True,
                }
        required_speedup_ratio = max(1.0, tts_duration_ms / available_ms)
        if required_speedup_ratio <= max_speedup_ratio:
            return _align_segment(
                paths=paths,
                segment=segment,
                raw_audio_path=raw_audio_path,
                tts_duration_ms=tts_duration_ms,
                provider_metadata=provider_metadata,
                quality_report=last_report,
                quality_attempts=quality_attempts,
                synthesis_attempts=synthesis_attempts,
                rephrase_attempts=rephrase_count,
                final_text=current_text,
                source_text=source_text,
                max_speedup_ratio=max_speedup_ratio,
                rephrase_already_attempted=rephrase_count > 0,
                max_overflow_ms=overflow_budget_ms,
                start_delay_ms=start_delay_ms,
                semantic_metrics=semantic_metrics,
                equivalence_result=equivalence_result,
            )

        if allow_timing_overflow:
            row = _align_segment(
                paths=paths,
                segment=segment,
                raw_audio_path=raw_audio_path,
                tts_duration_ms=tts_duration_ms,
                provider_metadata={**provider_metadata, "manual_accept_overflow": True},
                quality_report=last_report,
                quality_attempts=quality_attempts,
                synthesis_attempts=synthesis_attempts,
                rephrase_attempts=rephrase_count,
                final_text=current_text,
                source_text=source_text,
                max_speedup_ratio=max_speedup_ratio,
                max_overflow_ms=max(0, tts_duration_ms - orig_ms),
                start_delay_ms=start_delay_ms,
                semantic_metrics=semantic_metrics,
                equivalence_result=equivalence_result,
            )
            row["manual_decision"] = "accept_overflow"
            return row

        if rephrase_count >= rephrase_attempts:
            error = (
                f"{segment_id}: tts_duration_exceeds_max_speedup "
                f"duration_ms={tts_duration_ms} source_window_ms={orig_ms} "
                f"available_overflow_ms={overflow_budget_ms} target_window_ms={available_ms} "
                f"required_speedup_ratio={required_speedup_ratio:.3f} "
                f"max_speedup_ratio={max_speedup_ratio:.3f} rms={last_report.rms} "
                f"max_internal_silence_ms={last_report.max_internal_silence_ms} "
                f"clipped_sample_ratio={last_report.clipped_sample_ratio} "
                f"source_text_chars={len(source_text)} final_text_chars={len(current_text)}"
            )
            _write_quality_trace(paths, segment_id, current_text, quality_attempts, status="failed", final_error=error)
            raise ValueError(error)
        required_compression_ratio = min(
            1.0,
            (available_ms * max_speedup_ratio) / max(1, tts_duration_ms),
        )
        max_chars = max(1, ceil(len(current_text) * required_compression_ratio))
        while True:
            if check_pause is not None:
                check_pause()
            rephrase_count += 1

            async def rephrase() -> str:
                return await rephrase_tts_text(
                    llm_for_role(provider_bundle, LLMRole.TTS_REPHRASE.value),
                    text=current_text,
                    target_duration_ms=available_ms,
                    current_duration_ms=tts_duration_ms,
                    segment_id=segment_id,
                    protected_spans=[
                        dict(span)
                        for span in segment.get("protected_spans", [])
                        if isinstance(span, dict)
                    ],
                    max_chars=max_chars,
                    required_compression_ratio=round(required_compression_ratio, 4),
                    request_executor=llm_request_executor,
                )

            try:
                rephrased_text = await _run_llm_role(concurrency, "tts_rephrase", rephrase)
            except ValueError as exc:
                if "tts_rephrase_empty" not in str(exc):
                    raise
                if rephrase_count >= rephrase_attempts:
                    error = f"{segment_id}: tts_rephrase_empty attempts={rephrase_count}"
                    _write_quality_trace(
                        paths,
                        segment_id,
                        current_text,
                        quality_attempts,
                        status="failed",
                        final_error=error,
                    )
                    raise ValueError(error) from exc
                continue
            protected_errors = protected_translation_errors(
                str(segment.get("source_text", source_text)),
                rephrased_text,
                [span for span in segment.get("protected_spans", []) if isinstance(span, dict)],
            )
            if protected_errors:
                error = (
                    f"{segment_id}: tts_rephrase_protected_span_violation "
                    + "; ".join(protected_errors)
                )
                _write_quality_trace(
                    paths,
                    segment_id,
                    current_text,
                    quality_attempts,
                    status="failed",
                    final_error=error,
                )
                raise ValueError(error)
            preservation_errors = rephrase_preservation_errors(source_text, rephrased_text)
            if preservation_errors:
                if rephrase_count < rephrase_attempts:
                    continue
                error = f"{segment_id}: tts_rephrase_not_equivalent " + "; ".join(preservation_errors)
                _write_quality_trace(
                    paths, segment_id, rephrased_text, quality_attempts,
                    status="failed", final_error=error,
                )
                raise ValueError(error)
            async def judge_equivalence() -> EquivalenceResult:
                return await judge_tts_equivalence(
                    llm_for_role(provider_bundle, LLMRole.TTS_SEMANTIC_GATE.value),
                    original_text=source_text,
                    candidate_text=rephrased_text,
                    segment_id=segment_id,
                    request_executor=llm_request_executor,
                )

            equivalence_result = await _run_llm_role(
                concurrency, "tts_semantic_gate", judge_equivalence
            )
            if not equivalence_result.accepted:
                if rephrase_count < rephrase_attempts:
                    continue
                error = (
                    f"{segment_id}: tts_rephrase_not_equivalent "
                    f"confidence={equivalence_result.confidence:.3f} "
                    f"missing_facts={equivalence_result.missing_facts} "
                    f"changed_facts={equivalence_result.changed_facts}"
                )
                _write_quality_trace(
                    paths, segment_id, rephrased_text, quality_attempts,
                    status="failed", final_error=error,
                )
                raise ValueError(error)
            if len(rephrased_text) <= max_chars:
                if require_rephrase_approval:
                    error = f"{segment_id}: tts_duration_exceeds_max_speedup suggestion_requires_approval"
                    quality_attempts.append({"suggested_spoken_text": rephrased_text})
                    _write_quality_trace(paths, segment_id, current_text, quality_attempts, status="failed", final_error=error)
                    raise ValueError(error)
                current_text = rephrased_text
                break
            if rephrase_count >= rephrase_attempts:
                error = (
                    f"{segment_id}: tts_rephrase_exceeds_char_limit "
                    f"max_chars={max_chars} actual_chars={len(rephrased_text)} "
                    f"attempts={rephrase_count}"
                )
                _write_quality_trace(
                    paths,
                    segment_id,
                    rephrased_text,
                    quality_attempts,
                    status="failed",
                    final_error=error,
                )
                raise ValueError(error)
        waveform_failures = 0
        semantic_failures = 0
        semantic_metrics = None


def _align_segment(
    *,
    paths: WorkspacePaths,
    segment: dict[str, Any],
    raw_audio_path: Path,
    tts_duration_ms: int,
    provider_metadata: dict[str, Any],
    quality_report: TTSQualityReport | None = None,
    quality_attempts: list[dict[str, object]] | None = None,
    synthesis_attempts: int = 1,
    rephrase_attempts: int = 0,
    final_text: str | None = None,
    source_text: str | None = None,
    max_speedup_ratio: float = 1.3,
    rephrase_already_attempted: bool = False,
    max_overflow_ms: int = 0,
    start_delay_ms: int = 0,
    semantic_metrics: SemanticMetrics | None = None,
    equivalence_result: EquivalenceResult | None = None,
) -> dict[str, Any]:
    segment_id = str(segment["segment_id"])
    orig_ms = int(segment["duration_ms"])
    aligned_audio_path = paths.tts_dir / f"{segment_id}.wav"
    timing_plan = plan_segment_duration(
        segment_id,
        orig_duration_ms=orig_ms,
        tts_duration_ms=tts_duration_ms,
        speedup_hard_limit=max_speedup_ratio,
        rephrase_already_attempted=rephrase_already_attempted,
        max_overflow_ms=max_overflow_ms,
    )
    apply_time_stretch(
        raw_audio_path,
        aligned_audio_path,
        timing_plan.stretch_ratio if timing_plan.action in {"time_stretch", "time_stretch_overflow"} else 1.0,
    )
    row = {
        "segment_id": segment["segment_id"],
        "target_start_ms": int(segment["start_ms"]) + start_delay_ms,
        "target_end_ms": _target_end_ms(
            segment,
            timing_plan.action,
            tts_duration_ms,
            timing_plan.overflow_ms,
            start_delay_ms=start_delay_ms,
        ),
        "original_start_ms": int(segment["start_ms"]),
        "original_end_ms": int(segment["end_ms"]),
        "commentary_delay_ms": start_delay_ms,
        "orig_duration_ms": orig_ms,
        "tts_duration_ms": tts_duration_ms,
        "alignment_action": timing_plan.action,
        "stretch_ratio": timing_plan.stretch_ratio,
        "overflow_ms": timing_plan.overflow_ms,
        "available_overflow_ms": max_overflow_ms,
        "target_window_ms": orig_ms + max_overflow_ms,
        "raw_audio_path": paths.to_relative(raw_audio_path),
        "audio_path": paths.to_relative(aligned_audio_path),
        "warnings": timing_plan.warnings,
        "provider_metadata": provider_metadata,
        "synthesis_attempts": synthesis_attempts,
        "rephrase_attempts": rephrase_attempts,
    }
    if quality_report is not None:
        row["quality_report"] = quality_report.to_dict()
    if quality_attempts is not None:
        row["quality_attempts"] = quality_attempts
    if final_text is not None:
        row["final_text"] = final_text
        row["final_text_chars"] = len(final_text)
    if source_text is not None:
        row["original_text"] = source_text
        row["source_text_chars"] = len(source_text)
    if semantic_metrics is not None:
        row["semantic_metrics"] = semantic_metrics.to_dict()
    if equivalence_result is not None:
        row["equivalence_result"] = equivalence_result.to_dict()
    if final_text is not None and source_text is not None:
        row["compression_ratio"] = len(final_text) / max(1, len(source_text))
    return row


def _overflow_budget_ms(
    segment: dict[str, Any],
    next_segment_start_ms: int | None,
    *,
    max_overflow_ms: int,
    overflow_reserve_ms: int,
    start_delay_ms: int = 0,
) -> int:
    if next_segment_start_ms is None:
        return 0
    target_start_ms = int(segment["start_ms"]) + start_delay_ms
    orig_ms = int(segment["duration_ms"])
    available_ms = max(0, next_segment_start_ms - target_start_ms - max(0, overflow_reserve_ms))
    return min(max(0, max_overflow_ms), max(0, available_ms - orig_ms))


def _target_end_ms(
    segment: dict[str, Any],
    action: str,
    tts_duration_ms: int,
    overflow_ms: int,
    *,
    start_delay_ms: int = 0,
) -> int:
    if action == "overflow":
        return int(segment["start_ms"]) + start_delay_ms + tts_duration_ms
    if action == "time_stretch_overflow":
        return int(segment["start_ms"]) + start_delay_ms + int(segment["duration_ms"]) + overflow_ms
    return int(segment["start_ms"]) + start_delay_ms + int(segment["duration_ms"])


def _tts_quality_error(
    segment_id: str,
    *,
    text: str,
    synthesis_attempts: int,
    rephrase_attempts: int,
    report: TTSQualityReport | None,
) -> ValueError:
    if report is None:
        return ValueError(f"{segment_id}: tts_audio_quality_failed no_report text_chars={len(text)}")
    return ValueError(
        f"{segment_id}: tts_audio_quality_failed warnings={','.join(report.warnings)} "
        f"duration_ms={report.duration_ms} rms={report.rms} peak={report.peak} "
        f"max_internal_silence_ms={report.max_internal_silence_ms} "
        f"clipped_sample_ratio={report.clipped_sample_ratio} "
        f"synthesis_attempts={synthesis_attempts} rephrase_attempts={rephrase_attempts} "
        f"text_chars={len(text)}"
    )


def _write_quality_trace(
    paths: WorkspacePaths,
    segment_id: str,
    final_text: str,
    quality_attempts: list[dict[str, object]],
    *,
    status: str,
    final_error: str | None = None,
) -> None:
    payload: dict[str, object] = {
        "schema_version": "1.0",
        "cue_id": segment_id,
        "status": status,
        "final_text": final_text,
        "quality_attempts": quality_attempts,
    }
    if final_error is not None:
        payload["final_error"] = final_error
    write_json_atomic(paths.raw_dir / "tts" / f"{segment_id}.quality.json", payload)

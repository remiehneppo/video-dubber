from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dubber.core.enums import (
    JobStatus,
    LLMProviderKind,
    LLMRole,
    StageName,
    StageStatus,
    TranslationMode,
)
from dubber.core.job_metadata import JobMetadata


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class ProjectConfig:
    name: str = "video-dubber"
    output_format: str = "mp4"
    domain: str = "mathematics"
    domain_profile: str = ""
    output_dir: Path = Path("output")
    workspace_dir: Path = Path("workspace")


@dataclass(frozen=True)
class RuntimeConfig:
    max_parallel_jobs: int = 1
    asr_concurrency: int = 4
    llm_concurrency: int = 2
    tts_concurrency: int = 4
    retry_max_attempts: int = 3
    retry_backoff_sec: int = 2
    request_timeout_sec: int = 120


@dataclass(frozen=True)
class InputConfig:
    allowed_extensions: list[str] = field(default_factory=lambda: [".mp4", ".mkv", ".mov"])
    max_file_size_mb: int = 4096
    max_duration_minutes: int = 180


@dataclass(frozen=True)
class VadConfig:
    mode: str = "asr_context_chunks"
    frame_ms: int = 100
    threshold_ratio: float = 0.08
    min_speech_duration_ms: int = 700
    target_min_chunk_ms: int = 20_000
    preferred_max_chunk_ms: int = 45_000
    hard_max_chunk_ms: int = 90_000
    silence_merge_threshold_ms: int = 2_500
    context_padding_ms: int = 1_500
    soft_split_allowed: bool = False
    silero_model_path: Path = Path("models/silero_vad.onnx")
    silero_model_url: str = "https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx"
    silero_auto_download: bool = True
    silero_threshold: float = 0.5
    min_silence_duration_ms: int = 500
    speech_padding_ms: int = 250
    merge_gap_ms: int = 300


@dataclass(frozen=True)
class MixingConfig:
    original_ducking_db: float = -22.0
    tts_boost_db: float = 8.0
    final_loudness_normalization: bool = True


@dataclass(frozen=True)
class SubtitleConfig:
    enabled: bool = False
    mode: str = "burn_in"
    output_sidecar: bool = True
    max_height_ratio: float = 0.10
    background_opacity: float = 0.75
    font_family: str = "Arial"
    font_size_ratio: float = 0.026
    bottom_margin_ratio: float = 0.035
    source_enabled: bool = True
    translation_enabled: bool = True
    max_cue_duration_ms: int = 4_500
    min_cue_duration_ms: int = 1_000
    max_chars_per_line: int = 64


@dataclass(frozen=True)
class TranslationConfig:
    glossary_review: bool = True
    generate_spoken_text: bool = True
    min_context_words: int = 120
    max_context_words: int = 350
    context_overlap_words: int = 40
    target_segment_count: int = 6
    auto_job_summary: bool = False


@dataclass(frozen=True)
class SourceNormalizationConfig:
    llm_adjudication: bool = False


@dataclass(frozen=True)
class DubbingCueConfig:
    target_duration_ms: int = 8_000
    min_duration_ms: int = 2_500
    max_duration_ms: int = 12_000

    def __post_init__(self) -> None:
        if not 0 < self.min_duration_ms <= self.target_duration_ms <= self.max_duration_ms:
            raise ValueError("dubbing_cues durations must satisfy 0 < min <= target <= max")


@dataclass(frozen=True)
class ASRServiceConfig:
    provider: str = "openai_compatible"
    base_url: str = ""
    api_key: str = ""
    model: str = "whisper-1"
    language: str = "en"
    timestamp_mode: str = "prefer_word"
    require_timestamps: bool = True
    require_word_timestamps: bool = True
    allow_chunk_text_fallback: bool = False
    vad_filter: bool = False


@dataclass(frozen=True)
class ASRChunkingConfig:
    enabled: bool = True
    max_chunk_duration_ms: int = 60_000
    initial_silence_ms: int = 5_000
    min_silence_ms: int = 500
    silence_step_ms: int = 500
    trailing_silence_cap_ms: int = 5_000


@dataclass(frozen=True)
class TranscriptSegmentationConfig:
    target_min_segment_ms: int = 8_000
    preferred_max_segment_ms: int = 25_000
    max_segment_ms: int = 45_000
    min_pause_split_ms: int = 600
    prefer_punctuation_split: bool = True


LLM_STAGE_ROLES: tuple[str, ...] = tuple(role.value for role in LLMRole)
_VALID_PROVIDERS: frozenset[str] = frozenset(kind.value for kind in LLMProviderKind)
_VALID_MODES: frozenset[str] = frozenset(mode.value for mode in TranslationMode)


@dataclass(frozen=True)
class LLMSamplingParams:
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    repeat_penalty: float | None = None
    max_tokens: int | None = None

    def to_payload_dict(
        self,
        *,
        default_temperature: float | None = None,
        default_max_tokens: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        temp = self.temperature if self.temperature is not None else default_temperature
        if temp is not None:
            payload["temperature"] = float(temp)
        if self.top_p is not None:
            payload["top_p"] = float(self.top_p)
        if self.top_k is not None:
            payload["top_k"] = int(self.top_k)
        if self.repeat_penalty is not None:
            payload["repeat_penalty"] = float(self.repeat_penalty)
        effective_max_tokens = self.max_tokens if self.max_tokens is not None else default_max_tokens
        if effective_max_tokens is not None:
            payload["max_tokens"] = int(effective_max_tokens)
        return payload


@dataclass(frozen=True)
class LLMServiceConfig:
    provider: str = LLMProviderKind.OPENAI_COMPATIBLE.value
    base_url: str = ""
    api_key: str = ""
    model: str = "gpt-4o-mini"
    temperature: float = 0.3


@dataclass(frozen=True)
class StageModelConfig:
    provider: str = ""
    mode: str = ""
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    repeat_penalty: float | None = None
    max_tokens: int | None = None
    concurrency: int | None = None
    model_path: str = ""
    server_binary: str = "llama-server"
    host: str = "127.0.0.1"
    port: int = 0
    ctx_size: int = 4096
    gpu_layers: str = "auto"
    parallel: int = 2
    startup_timeout_sec: int = 120
    extra_args: tuple[str, ...] = ()
    prompt_style: str = "hy_mt"
    prompt_template: str = ""
    target_language: str = "Vietnamese"
    include_glossary: bool = True
    include_context: bool = True

    @property
    def sampling(self) -> LLMSamplingParams:
        return LLMSamplingParams(
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            repeat_penalty=self.repeat_penalty,
            max_tokens=self.max_tokens,
        )

    def validate_for_role(self, role: str) -> None:
        if role not in LLM_STAGE_ROLES:
            raise ValueError(f"Unsupported stage model role: {role}")
        if self.provider and self.provider not in _VALID_PROVIDERS:
            raise ValueError(f"Unsupported stage_models.{role}.provider: {self.provider}")
        if self.mode and self.mode not in _VALID_MODES:
            raise ValueError(f"Unsupported stage_models.{role}.mode: {self.mode}")
        if self.mode == TranslationMode.MT_PLAIN.value and role != LLMRole.TRANSLATION.value:
            raise ValueError(f"stage_models.{role}.mode=mt_plain is only supported for translation")
        if self.prompt_style not in {"hy_mt", "custom"}:
            raise ValueError(f"Unsupported stage_models.{role}.prompt_style: {self.prompt_style}")
        if self.prompt_style == "custom":
            if not self.prompt_template.strip() or "{source_text}" not in self.prompt_template:
                raise ValueError(
                    f"stage_models.{role}.prompt_template must be non-empty and contain '{{source_text}}' when prompt_style=custom"
                )
        if not 0 <= self.port <= 65535:
            raise ValueError(f"stage_models.{role}.port must be between 0 and 65535, got {self.port!r}")
        if self.ctx_size < 256:
            raise ValueError(f"stage_models.{role}.ctx_size must be >= 256, got {self.ctx_size!r}")
        if self.parallel < 1:
            raise ValueError(f"stage_models.{role}.parallel must be >= 1, got {self.parallel!r}")
        if self.startup_timeout_sec < 1:
            raise ValueError(
                f"stage_models.{role}.startup_timeout_sec must be >= 1, got {self.startup_timeout_sec!r}"
            )
        if self.concurrency is not None and self.concurrency < 1:
            raise ValueError(f"stage_models.{role}.concurrency must be >= 1, got {self.concurrency!r}")
        if self.max_tokens is not None and self.max_tokens < 1:
            raise ValueError(f"stage_models.{role}.max_tokens must be >= 1, got {self.max_tokens!r}")
        if self.top_k is not None and self.top_k < 1:
            raise ValueError(f"stage_models.{role}.top_k must be >= 1, got {self.top_k!r}")


@dataclass(frozen=True, kw_only=True)
class ResolvedStageModelConfig(StageModelConfig):
    role: str
    inherited: bool
    temperature: float


@dataclass(frozen=True)
class LLMOptimizationConfig:
    enabled: bool = False
    max_prompt_chars: int = 40_000
    max_request_bytes: int = 98_304
    semantic_gate_batch_size: int = 8
    usage_telemetry: bool = True
    schema_mode: str = "embedded"

    def __post_init__(self) -> None:
        if self.max_prompt_chars < 1:
            raise ValueError("llm_optimization.max_prompt_chars must be >= 1")
        if self.max_request_bytes < 1:
            raise ValueError("llm_optimization.max_request_bytes must be >= 1")
        if self.semantic_gate_batch_size < 1:
            raise ValueError("llm_optimization.semantic_gate_batch_size must be >= 1")
        if self.schema_mode not in {"lean_fallback", "embedded"}:
            raise ValueError("llm_optimization.schema_mode must be lean_fallback or embedded")


@dataclass(frozen=True)
class TTSServiceConfig:
    provider: str = "openai_compatible"
    base_url: str = ""
    api_key: str = ""
    model: str = "tts-1"
    voice: str = "nova"
    batch_size: int = 1
    quality_retry_attempts: int = 3
    rephrase_attempts: int = 2
    max_speedup_ratio: float = 1.2
    min_rms: float = 500
    silence_rms_threshold: int = 120
    max_edge_silence_ms: int = 1200
    max_internal_silence_ms: int = 2500
    clipping_peak_threshold: int = 32760
    max_clipped_sample_ratio: float = 0.001
    max_overflow_ms: int = 6_000
    overflow_reserve_ms: int = 120
    start_delay_ms: int = 0
    retained_edge_silence_ms: int = 100
    semantic_validation_enabled: bool = True
    semantic_max_cer: float = 0.25
    semantic_min_token_recall: float = 0.85
    semantic_retry_attempts: int = 3

    def __post_init__(self) -> None:
        if not 0 <= self.rephrase_attempts <= 2:
            raise ValueError("tts_service.rephrase_attempts must be between 0 and 2")
        if self.max_speedup_ratio < 1.0:
            raise ValueError("tts_service.max_speedup_ratio must be >= 1.0")
        if not 0.0 <= self.semantic_max_cer <= 1.0:
            raise ValueError("tts_service.semantic_max_cer must be between 0.0 and 1.0")
        if not 0.0 <= self.semantic_min_token_recall <= 1.0:
            raise ValueError("tts_service.semantic_min_token_recall must be between 0.0 and 1.0")


@dataclass(frozen=True)
class DubberConfig:
    project: ProjectConfig = field(default_factory=ProjectConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    input: InputConfig = field(default_factory=InputConfig)
    translation: TranslationConfig = field(default_factory=TranslationConfig)
    source_normalization: SourceNormalizationConfig = field(default_factory=SourceNormalizationConfig)
    dubbing_cues: DubbingCueConfig = field(default_factory=DubbingCueConfig)
    mixing: MixingConfig = field(default_factory=MixingConfig)
    subtitles: SubtitleConfig = field(default_factory=SubtitleConfig)
    vad: VadConfig = field(default_factory=VadConfig)
    asr_service: ASRServiceConfig = field(default_factory=ASRServiceConfig)
    asr_chunking: ASRChunkingConfig = field(default_factory=ASRChunkingConfig)
    transcript_segmentation: TranscriptSegmentationConfig = field(default_factory=TranscriptSegmentationConfig)
    llm_service: LLMServiceConfig = field(default_factory=LLMServiceConfig)
    llm_optimization: LLMOptimizationConfig = field(default_factory=LLMOptimizationConfig)
    tts_service: TTSServiceConfig = field(default_factory=TTSServiceConfig)
    stage_models: dict[str, StageModelConfig] = field(default_factory=dict)

    def resolve_stage_model(self, role: str) -> ResolvedStageModelConfig:
        if role not in LLM_STAGE_ROLES:
            raise ValueError(f"Unsupported stage model role: {role}")
        override = self.stage_models.get(role)
        base_cfg = override or StageModelConfig()
        base_cfg.validate_for_role(role)
        provider = base_cfg.provider or self.llm_service.provider
        if provider not in _VALID_PROVIDERS:
            raise ValueError(f"Unsupported stage_models.{role}.provider: {provider}")
        mode = base_cfg.mode or TranslationMode.LLM_JSON.value

        fields_dict = asdict(base_cfg)
        fields_dict["extra_args"] = base_cfg.extra_args
        if provider == LLMProviderKind.LLAMA_CPP_SERVER.value:
            model = base_cfg.model or (Path(base_cfg.model_path).name if base_cfg.model_path else "")
            fields_dict.update({
                "provider": provider,
                "mode": mode,
                "base_url": "",
                "api_key": "",
                "model": model,
                "temperature": (
                    base_cfg.temperature
                    if base_cfg.temperature is not None
                    else (0.7 if mode == TranslationMode.MT_PLAIN.value else 0.0)
                ),
            })
        else:
            fields_dict.update({
                "provider": provider,
                "mode": mode,
                "base_url": base_cfg.base_url or self.llm_service.base_url,
                "api_key": base_cfg.api_key or self.llm_service.api_key,
                "model": base_cfg.model or self.llm_service.model,
                "temperature": (
                    base_cfg.temperature
                    if base_cfg.temperature is not None
                    else (0.7 if mode == TranslationMode.MT_PLAIN.value else self.llm_service.temperature)
                ),
            })

        return ResolvedStageModelConfig(
            role=role,
            inherited=override is None,
            **fields_dict,
        )

    def with_stage_model_override(self, role: str, **updates: object) -> DubberConfig:
        if role not in LLM_STAGE_ROLES:
            raise ValueError(f"Unsupported stage model role: {role}")
        current = self.stage_models.get(role, StageModelConfig())
        updated_stage = replace(current, **updates)
        new_stage_models = dict(self.stage_models)
        new_stage_models[role] = updated_stage
        return replace(self, stage_models=new_stage_models)


@dataclass(frozen=True)
class StageProgress:
    status: StageStatus = StageStatus.PENDING
    artifact: str | None = None
    done: int | None = None
    total: int | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        data: dict[str, object] = {"status": self.status.value}
        if self.artifact is not None:
            data["artifact"] = self.artifact
        if self.done is not None:
            data["done"] = self.done
        if self.total is not None:
            data["total"] = self.total
        if self.error is not None:
            data["error"] = self.error
        return data

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> StageProgress:
        return cls(
            status=StageStatus(str(data["status"])),
            artifact=str(data["artifact"]) if data.get("artifact") is not None else None,
            done=int(data["done"]) if data.get("done") is not None else None,
            total=int(data["total"]) if data.get("total") is not None else None,
            error=str(data["error"]) if data.get("error") is not None else None,
        )


@dataclass(frozen=True)
class JobState:
    schema_version: str
    job_id: str
    status: JobStatus
    current_stage: StageName
    input_file: Path
    stages: dict[StageName, StageProgress]
    last_error: str | None
    created_at: str
    updated_at: str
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

    @property
    def metadata(self) -> JobMetadata:
        return JobMetadata(
            video_title=self.video_title,
            title_source=self.title_source,
            source_type=self.source_type,
            source_url=self.source_url,
            source_channel=self.source_channel,
            youtube_id=self.youtube_id,
            auto_title_vi=self.auto_title_vi,
            content_summary=self.content_summary,
            keywords=self.keywords,
            tags=self.tags,
            notes=self.notes,
        )

    @classmethod
    def create(
        cls,
        job_id: str,
        input_file: Path,
        video_title: str | None = None,
        *,
        metadata: JobMetadata | None = None,
        title_source: str | None = None,
        source_type: str | None = None,
        source_url: str | None = None,
        source_channel: str | None = None,
        youtube_id: str | None = None,
        auto_title_vi: str | None = None,
        content_summary: str | None = None,
        keywords: tuple[str, ...] = (),
        tags: tuple[str, ...] = (),
        notes: str | None = None,
    ) -> JobState:
        now = utc_now_iso()
        meta = metadata or JobMetadata(
            video_title=video_title,
            title_source=title_source,
            source_type=source_type,
            source_url=source_url,
            source_channel=source_channel,
            youtube_id=youtube_id,
            auto_title_vi=auto_title_vi,
            content_summary=content_summary,
            keywords=tuple(keywords),
            tags=tuple(tags),
            notes=notes,
        )
        return cls(
            schema_version="1.0",
            job_id=job_id,
            status=JobStatus.RUNNING,
            current_stage=StageName.JOB_INIT,
            input_file=input_file,
            stages={stage: StageProgress() for stage in StageName},
            last_error=None,
            created_at=now,
            updated_at=now,
            video_title=meta.video_title,
            title_source=meta.title_source,
            source_type=meta.source_type,
            source_url=meta.source_url,
            source_channel=meta.source_channel,
            youtube_id=meta.youtube_id,
            auto_title_vi=meta.auto_title_vi,
            content_summary=meta.content_summary,
            keywords=meta.keywords,
            tags=meta.tags,
            notes=meta.notes,
        )

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema_version": self.schema_version,
            "job_id": self.job_id,
            "status": self.status.value,
            "current_stage": self.current_stage.value,
            "input_file": str(self.input_file),
            "stages": {stage.value: progress.to_dict() for stage, progress in self.stages.items()},
            "last_error": self.last_error,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }
        payload.update(self.metadata.to_dict())
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> JobState:
        raw_stages = data.get("stages", {})
        if not isinstance(raw_stages, dict):
            raise ValueError("job_state stages must be an object")
        stages = {stage: StageProgress() for stage in StageName}
        for name, progress in raw_stages.items():
            stages[StageName(str(name))] = StageProgress.from_dict(progress)  # type: ignore[arg-type]

        meta = JobMetadata.from_dict(data)
        return cls(
            schema_version=str(data["schema_version"]),
            job_id=str(data["job_id"]),
            status=JobStatus(str(data["status"])),
            current_stage=StageName(str(data["current_stage"])),
            input_file=Path(str(data["input_file"])),
            stages=stages,
            last_error=str(data["last_error"]) if data.get("last_error") is not None else None,
            created_at=str(data["created_at"]),
            updated_at=str(data["updated_at"]),
            video_title=meta.video_title,
            title_source=meta.title_source,
            source_type=meta.source_type,
            source_url=meta.source_url,
            source_channel=meta.source_channel,
            youtube_id=meta.youtube_id,
            auto_title_vi=meta.auto_title_vi,
            content_summary=meta.content_summary,
            keywords=meta.keywords,
            tags=meta.tags,
            notes=meta.notes,
        )

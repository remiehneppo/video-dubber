from __future__ import annotations

from enum import Enum


class JobStatus(str, Enum):
    PAUSE_REQUESTED = "pause_requested"
    PAUSED = "paused"
    PENDING = "pending"
    RUNNING = "running"
    WAITING_REVIEW = "waiting_review"
    COMPLETED = "completed"
    FAILED = "failed"
    PARTIAL_FAILED = "partial_failed"


class StageStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    WAITING_REVIEW = "waiting_review"


class StageName(str, Enum):
    JOB_INIT = "job_init"
    AUDIO_EXTRACT = "audio_extract"
    VAD = "vad"
    ASR = "asr"
    GLOSSARY = "glossary"
    TRANSLATION = "translation"
    TTS = "tts"
    MIXING = "mixing"


class LLMRole(str, Enum):
    GLOSSARY = "glossary"
    SOURCE_NORMALIZATION = "source_normalization"
    BOUNDARY = "boundary"
    TRANSLATION = "translation"
    SEMANTIC_GATE = "semantic_gate"
    SEMANTIC_RETRY = "semantic_retry"
    TTS_REPHRASE = "tts_rephrase"
    TTS_SEMANTIC_GATE = "tts_semantic_gate"


class LLMProviderKind(str, Enum):
    OPENAI_COMPATIBLE = "openai_compatible"
    LLAMA_CPP_SERVER = "llama_cpp_server"


class TranslationMode(str, Enum):
    LLM_JSON = "llm_json"
    MT_PLAIN = "mt_plain"


class JobTitleSource(str, Enum):
    USER = "user"
    YOUTUBE = "youtube"
    UPLOAD = "upload"
    HOST = "host"
    CLI = "cli"
    AUTO = "auto"


class JobSourceType(str, Enum):
    YOUTUBE = "youtube"
    UPLOAD = "upload"
    HOST = "host"
    CLI = "cli"


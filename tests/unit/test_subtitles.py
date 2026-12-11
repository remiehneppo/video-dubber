from __future__ import annotations

import json
from pathlib import Path

from dubber.core.enums import StageName
from dubber.core.models import DubberConfig, SubtitleConfig
from dubber.core.paths import WorkspacePaths
from dubber.orchestrator.artifact_manifest import ArtifactManifest
from dubber.orchestrator.checkpoint_store import CheckpointStore
from dubber.pipeline.stage_context import StageContext
from dubber.pipeline.stages import run_mixing
from dubber.subtitles.ass import SubtitleCue, _balanced_wrap, _clean_hyphen_spacing, build_spoken_subtitle_cues, build_subtitle_cues, render_ass


def test_spoken_cues_use_exact_final_text_read_by_tts() -> None:
    cues = build_spoken_subtitle_cues(
        {"cues": [{
            "cue_id": "cue_1",
            "original_start_ms": 1000,
            "original_end_ms": 5000,
            "source_text": "Original source",
            "final_text": "Bản đã rút gọn thực sự được đọc.",
        }]}
    )

    assert cues[0].translation_text == "Bản đã rút gọn thực sự được đọc."
    assert cues[0].source_text == "Original source"


def test_build_subtitle_cues_splits_long_word_timed_segment() -> None:
    config = SubtitleConfig(max_cue_duration_ms=2_000, min_cue_duration_ms=500)
    transcript = {
        "segments": [
            {
                "segment_id": "seg_000001",
                "start_ms": 0,
                "end_ms": 5_000,
                "source_text": "One two three four five six.",
                "words": [
                    {"text": "One", "start_ms": 0, "end_ms": 500},
                    {"text": "two", "start_ms": 600, "end_ms": 1_100},
                    {"text": "three", "start_ms": 1_200, "end_ms": 1_700},
                    {"text": "four", "start_ms": 2_100, "end_ms": 2_600},
                    {"text": "five", "start_ms": 2_700, "end_ms": 3_300},
                    {"text": "six.", "start_ms": 3_400, "end_ms": 4_000},
                ],
            }
        ]
    }
    translated = {
        "segments": [
            {"segment_id": "seg_000001", "vi_text": "Một hai ba. Bốn năm sáu."},
        ]
    }

    cues = build_subtitle_cues(transcript, translated, config)

    assert len(cues) == 2
    assert cues[0].source_text == "One two three"
    assert cues[0].translation_text == "Một hai ba."
    assert cues[1].source_text == "four five six."
    assert cues[1].translation_text == "Bốn năm sáu."
    assert all(cue.end_ms - cue.start_ms <= 2_000 for cue in cues)


def test_build_subtitle_cues_keeps_source_when_translation_missing() -> None:
    cues = build_subtitle_cues(
        {
            "segments": [
                {"segment_id": "seg_000001", "start_ms": 100, "end_ms": 900, "source_text": "Hello."},
            ]
        },
        {"segments": []},
        SubtitleConfig(min_cue_duration_ms=700),
    )

    assert cues == [SubtitleCue(start_ms=100, end_ms=900, source_text="Hello.", translation_text="")]


def test_render_ass_uses_bottom_center_half_opacity_box_and_escapes_text() -> None:
    ass = render_ass(
        [SubtitleCue(start_ms=0, end_ms=1_500, source_text="A {brace}", translation_text="Xin chào")],
        SubtitleConfig(background_opacity=0.5, max_height_ratio=0.10, max_chars_per_line=20),
        video_width=1920,
        video_height=1080,
    )

    assert "BackColour" in ass
    assert "&H80000000" in ass
    assert "Alignment" in ass
    assert "Style: Bilingual" in ass
    assert r"\an2" in ass
    assert "MaxSubtitleHeight: 108" in ass
    assert "A (brace)" in ass
    assert "Xin chào" in ass
    assert r"\c&H0080E6FF&" in ass
    assert r"\c&H00FFFFFF&" in ass
    assert r"\b1" in ass


def test_spoken_cues_with_words_split_at_punctuation_and_respect_duration() -> None:
    config = SubtitleConfig(min_cue_duration_ms=1_000, max_cue_duration_ms=4_500, max_chars_per_line=64)
    spoken = {
        "cues": [
            {
                "cue_id": "cue_1",
                "original_start_ms": 11_020,
                "original_end_ms": 19_600,
                "target_end_ms": 19_600,
                "source_text": "The fundamental, root -of -it -all building block for linear algebra is the vector. So it's worth making sure we agree.",
                "display_text": "Nền tảng cốt lõi của toàn bộ đại số tuyến tính chính là vectơ. Vì vậy, chúng ta cần thống nhất với nhau.",
            }
        ]
    }
    words = [
        {"text": "The", "start_ms": 11_020, "end_ms": 11_320},
        {"text": "fundamental,", "start_ms": 11_320, "end_ms": 11_720},
        {"text": "root", "start_ms": 11_900, "end_ms": 12_180},
        {"text": "-of", "start_ms": 12_180, "end_ms": 12_380},
        {"text": "-it", "start_ms": 12_380, "end_ms": 12_520},
        {"text": "-all", "start_ms": 12_520, "end_ms": 12_720},
        {"text": "building", "start_ms": 12_720, "end_ms": 13_100},
        {"text": "block", "start_ms": 13_100, "end_ms": 13_420},
        {"text": "for", "start_ms": 13_420, "end_ms": 13_600},
        {"text": "linear", "start_ms": 13_600, "end_ms": 13_980},
        {"text": "algebra", "start_ms": 13_980, "end_ms": 14_420},
        {"text": "is", "start_ms": 14_420, "end_ms": 14_600},
        {"text": "the", "start_ms": 14_600, "end_ms": 14_760},
        {"text": "vector.", "start_ms": 14_760, "end_ms": 15_160},
        {"text": "So", "start_ms": 15_360, "end_ms": 15_620},
        {"text": "it's", "start_ms": 15_620, "end_ms": 15_900},
        {"text": "worth", "start_ms": 15_900, "end_ms": 16_300},
        {"text": "making", "start_ms": 16_300, "end_ms": 16_800},
        {"text": "sure", "start_ms": 16_800, "end_ms": 17_400},
        {"text": "we", "start_ms": 17_400, "end_ms": 18_200},
        {"text": "agree.", "start_ms": 18_200, "end_ms": 19_600},
    ]

    cues = build_spoken_subtitle_cues(spoken, words=words, config=config)

    assert len(cues) == 2
    assert cues[0].source_text == "The fundamental, root-of-it-all building block for linear algebra is the vector."
    assert cues[0].translation_text == "Nền tảng cốt lõi của toàn bộ đại số tuyến tính chính là vectơ."
    assert cues[1].source_text == "So it's worth making sure we agree."
    assert cues[1].translation_text == "Vì vậy, chúng ta cần thống nhất với nhau."
    assert all(1_000 <= (c.end_ms - c.start_ms) <= 4_600 for c in cues)


def test_clean_hyphen_spacing_and_balanced_wrap() -> None:
    assert _clean_hyphen_spacing("root -of -it -all on x -axis with 1 .5") == "root-of-it-all on x-axis with 1.5"

    wrapped = _balanced_wrap(
        "Chi tiết về góc nhìn này khá trừu tượng, và tôi nghĩ tốt nhất là nên tạm bỏ qua nó cho đến cuối chuỗi này.",
        max_chars_per_line=60,
    )
    assert len(wrapped) == 2
    assert all(len(line) <= 60 for line in wrapped)
    assert min(len(line.split()) for line in wrapped) >= 5


def test_render_ass_scales_font_to_fit_max_height_ratio_and_monolingual_modes() -> None:
    long_cue = SubtitleCue(
        start_ms=0,
        end_ms=4_000,
        source_text="This is a sufficiently long English sentence that spans two lines on screen when rendered.",
        translation_text="Đây là một câu tiếng Việt đủ dài để phải ngắt thành hai dòng cân đối trên màn hình video.",
    )
    ass_bi = render_ass(
        [long_cue],
        SubtitleConfig(max_height_ratio=0.10, font_size_ratio=0.026, max_chars_per_line=50),
        video_width=1920,
        video_height=1080,
    )
    # Height budget is 108px; 4 lines at 24/28px (~117px) must scale down below 28px
    assert r"\fs28" not in ass_bi
    assert r"\c&H0080E6FF&" in ass_bi

    ass_mono_tr = render_ass(
        [long_cue],
        SubtitleConfig(source_enabled=False, translation_enabled=True, max_chars_per_line=64),
        video_width=1920,
        video_height=1080,
    )
    assert r"\c&H0080E6FF&" not in ass_mono_tr
    assert "English sentence" not in ass_mono_tr
    assert r"\fs28" in ass_mono_tr

    ass_mono_src = render_ass(
        [long_cue],
        SubtitleConfig(source_enabled=True, translation_enabled=False, max_chars_per_line=64),
        video_width=1920,
        video_height=1080,
    )
    assert r"\c&H0080E6FF&" not in ass_mono_src
    assert "tiếng Việt" not in ass_mono_src
    assert r"\fs28" in ass_mono_src


def test_run_mixing_passes_word_timeline_to_subtitles(tmp_path: Path) -> None:
    config = DubberConfig(
        subtitles=SubtitleConfig(enabled=True, output_sidecar=True, max_cue_duration_ms=2_000, min_cue_duration_ms=800)
    )
    ctx, copied_input, tts_audio, _ = _mixing_context(tmp_path, config)
    _write_json(
        ctx.paths.artifact_path("spoken_cues.v1.json"),
        {
            "cues": [
                {
                    "cue_id": "cue_1",
                    "original_start_ms": 0,
                    "original_end_ms": 3_600,
                    "source_text": "First clause here. Second clause there.",
                    "display_text": "Mệnh đề đầu tiên. Mệnh đề thứ hai.",
                }
            ]
        },
    )
    _write_json(
        ctx.paths.artifact_path("word_timeline.v1.json"),
        {
            "words": [
                {"text": "First", "start_ms": 0, "end_ms": 400},
                {"text": "clause", "start_ms": 420, "end_ms": 900},
                {"text": "here.", "start_ms": 920, "end_ms": 1_500},
                {"text": "Second", "start_ms": 1_800, "end_ms": 2_300},
                {"text": "clause", "start_ms": 2_320, "end_ms": 2_900},
                {"text": "there.", "start_ms": 2_920, "end_ms": 3_600},
            ]
        },
    )

    run_mixing(ctx, copied_input, tts_audio, duration_ms=3_600)
    ass_text = ctx.paths.artifact_path("subtitles.ass").read_text(encoding="utf-8")
    dialogue_lines = [line for line in ass_text.splitlines() if line.startswith("Dialogue:")]
    assert len(dialogue_lines) == 2
    assert "Mệnh đề đầu tiên." in dialogue_lines[0]
    assert "Mệnh đề thứ hai." in dialogue_lines[1]


def test_run_mixing_skips_burn_in_when_subtitles_disabled(tmp_path: Path) -> None:
    ctx, copied_input, tts_audio, ffmpeg = _mixing_context(tmp_path, DubberConfig())

    output = run_mixing(ctx, copied_input, tts_audio, duration_ms=1_000)

    assert output == ctx.paths.output_dir / "input_vi.mp4"
    assert ffmpeg.mux_calls == [(copied_input, ctx.paths.audio_dir / "final_mix.wav", output.with_suffix(".pending.mp4"))]
    assert output.is_file() and not output.with_suffix(".pending.mp4").exists()
    assert ffmpeg.burn_calls == []
    assert not ctx.paths.artifact_path("subtitles.ass").exists()


def test_run_mixing_burns_in_subtitles_and_publishes_sidecar(tmp_path: Path) -> None:
    config = DubberConfig(subtitles=SubtitleConfig(enabled=True, output_sidecar=True))
    ctx, copied_input, tts_audio, ffmpeg = _mixing_context(tmp_path, config)

    output = run_mixing(ctx, copied_input, tts_audio, duration_ms=1_000)

    muxed = ctx.paths.output_dir / "input_vi.mux.mp4"
    ass_path = ctx.paths.artifact_path("subtitles.ass")
    assert output == ctx.paths.output_dir / "input_vi.mp4"
    assert ffmpeg.mux_calls == [(copied_input, ctx.paths.audio_dir / "final_mix.wav", muxed)]
    assert ffmpeg.burn_calls == [(muxed, ass_path, output.with_suffix(".pending.mp4"))]
    assert output.is_file() and not output.with_suffix(".pending.mp4").exists()
    assert ass_path.exists()
    assert "Source line" in ass_path.read_text(encoding="utf-8")
    assert "Dòng dịch" in ass_path.read_text(encoding="utf-8")
    assert ctx.manifest.validate_artifact("subtitle_ass", 1)
    assert ctx.manifest.validate_artifact("output_video", 1)
    assert ctx.store.state.stages[StageName.MIXING].artifact == "output/input_vi.mp4"


def _mixing_context(tmp_path: Path, config: DubberConfig) -> tuple[StageContext, Path, Path, "FakeFFmpeg"]:
    paths = WorkspacePaths.create(tmp_path, "job_subtitles")
    copied_input = paths.input_dir / "input.mp4"
    tts_audio = paths.tts_dir / "mix.wav"
    copied_input.write_bytes(b"video")
    tts_audio.parent.mkdir(parents=True, exist_ok=True)
    tts_audio.write_bytes(b"tts")
    (paths.audio_dir / "original.wav").write_bytes(b"original")
    _write_json(paths.artifact_path("segments.v1.json"), {"segments": [{"segment_id": "seg_000001"}]})
    _write_json(paths.artifact_path("glossary.locked.json"), {"terms": []})
    _write_json(
        paths.artifact_path("transcript.v1.json"),
        {
            "segments": [
                {
                    "segment_id": "seg_000001",
                    "start_ms": 0,
                    "end_ms": 900,
                    "source_text": "Source line",
                }
            ]
        },
    )
    _write_json(
        paths.artifact_path("translated.v2.json"),
        {"segments": [{"segment_id": "seg_000001", "vi_text": "Dòng dịch"}]},
    )
    _write_json(
        paths.artifact_path("spoken_cues.v1.json"),
        {"cues": [{
            "cue_id": "cue_1",
            "original_start_ms": 0,
            "original_end_ms": 900,
            "source_text": "Source line",
            "final_text": "Dòng dịch",
        }]},
    )
    store = CheckpointStore.create(paths.job_state_file, job_id="job_subtitles", input_file=Path("input/input.mp4"))
    manifest = ArtifactManifest.create("job_subtitles", paths.manifest_file)
    ffmpeg = FakeFFmpeg()
    ctx = StageContext(paths=paths, store=store, manifest=manifest, ffmpeg=ffmpeg, config=config)
    return ctx, copied_input, tts_audio, ffmpeg


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


class FakeFFmpeg:
    def __init__(self) -> None:
        self.mux_calls: list[tuple[Path, Path, Path]] = []
        self.burn_calls: list[tuple[Path, Path, Path]] = []

    def mix_commentary_audio(self, original_audio: Path, tts_audio: Path, output_audio: Path, **_: object) -> None:
        output_audio.parent.mkdir(parents=True, exist_ok=True)
        output_audio.write_bytes(b"final audio")

    def mux_video_audio(self, input_video: Path, input_audio: Path, output_video: Path) -> None:
        self.mux_calls.append((input_video, input_audio, output_video))
        output_video.parent.mkdir(parents=True, exist_ok=True)
        output_video.write_bytes(b"muxed")

    def burn_in_subtitles(self, input_video: Path, subtitle_ass: Path, output_video: Path) -> None:
        self.burn_calls.append((input_video, subtitle_ass, output_video))
        output_video.write_bytes(b"burned")

    def duration_ms(self, input_path: Path) -> int:
        return 1_000

    def probe(self, input_path: Path) -> dict[str, object]:
        return {"streams": [{"codec_type": "video", "width": 160, "height": 90}]}

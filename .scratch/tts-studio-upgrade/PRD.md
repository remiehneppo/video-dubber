# VieNeu Studio

Keep script approval, cue-level validation, resume and publication intact while improving
synthesis throughput and in-place voice editing. See README for API contracts.

## Measurements

Local VieNeu v3 Turbo, adam_bua, four short Vietnamese sentences repeated twice,
one warm-up pass and three measured passes per setting. Seconds per eight sentences
including HTTP and WAV checks. Sequential single also wrote individual files.

| Group | Runs | Median |
|---|---|---|
| Single | 1.725, 1.517, 1.594 | 1.594 |
| 4 | 0.973, 0.753, 0.792 | 0.792 |
| 8 | 0.653, 0.454, 0.460 | 0.460 |

These timings do not establish an end-to-end gain. Keep batching opt-in until
matched long video tests cover memory peaks, semantic accuracy, review counts
and current concurrent single performance. Never auto-publish a changed script.

## Follow-up review measurements, 2026-12-12

VieNeu v3 Turbo on loopback port 8004, preset adam_bua. Production default
remains single inference. Results below are separate experiments.

### Matched provider throughput

One warmup, then three runs of 64 short Vietnamese sentences (four distinct
sentences repeated). Single requests in pairs match the configured concurrency
of two. Batch requests ran sequentially. All paths validated and wrote WAVs.
RSS sums server container PID and its children. VRAM is device-wide usage.
Samples about 300 ms apart can miss peaks. Values in MiB.

| Mode | Seconds per run | Median | Max RSS | Max VRAM |
|---|---|---:|---:|---:|
| Single × 2 | 12.051, 11.931, 11.887 | 11.931 | 2377 | 1473 |
| Batch 4 | 6.305, 5.898, 5.990 | 5.990 | 2399 | 1513 |
| Batch 8 | 3.402, 3.472, 3.440 | 3.440 | 2404 | 1522 |
| Batch 16 | 2.460, 2.213, 2.228 | 2.228 | 2428 | 1701 |
| Batch 32 | 1.789, 1.594, 1.571 | 1.594 | 2462 | 2044 |

### TTS stage and resume

One synthetic 600-second timeline per setting with 150 four-second slots
and three distinct phrases. FFmpeg mixing and waveform checks enabled,
ASR semantic gate disabled. Two single workers took 36.677 s. Batch 8 took
23.611 s (35.6% less) and returned batch metadata for all 150 rows.
Rerunning each workspace preserved every raw WAV modification time.
An independent three-cue timing test shifted cue 0 by 100 ms and confirmed
the new start and reused_raw metadata. A regression test simulates pause
between split HTTP 413 requests.

### Independent ASR screen

A separate sample of 16 Vietnamese sentences repeated twice for each mode.
The configured ASR service on port 23334 was unavailable, so this uses cached
Systran faster-whisper-small on CPU int8, Vietnamese, beam 1. Reported mean
character error rate uses the project normalizer. Rejections use max CER
0.25 and minimum token recall 0.85 (stricter than local 0.80).

| Mode | Mean CER | Rejected out of 32 |
|---|---:|---:|
| Single × 2 | 2.50% | 2 |
| Batch 4 | 2.21% | 2 |
| Batch 8 | 2.34% | 2 |
| Batch 16 | 1.93% | 1 |
| Batch 32 | 2.77% | 3 |

The sample is too small for a quality ranking. Batch 32 had one extra rejection.
Keep the release gate open until a representative long recording, the intended
ASR model, human review and repeated end-to-end runs confirm quality and memory.

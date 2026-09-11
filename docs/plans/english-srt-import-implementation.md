# Kế hoạch triển khai nhập SRT tiếng Anh

## 1. Mục tiêu

Cho phép pipeline dùng phụ đề SRT tiếng Anh có sẵn làm nguồn transcript và timing thay cho việc gọi ASR, trong khi giữ nguyên stage graph, tên artifact công khai và khả năng resume hiện tại.

Kết quả mong muốn:

- một video có SRT hợp lệ đi qua đủ tám stage hiện có: `job_init`, `audio_extract`, `vad`, `asr`, `glossary`, `translation`, `tts`, `mixing`;
- nhánh SRT không gọi ASR provider nhưng vẫn xuất các artifact mà những stage sau đang tiêu thụ;
- CLI, batch, Studio, API upload và nguồn file trên host đều có cách chọn, đổi hoặc tắt SRT rõ ràng;
- job video-only và job cũ tiếp tục chạy/resume như trước;
- auto-detect chỉ được bật mặc định sau khi hoàn thành toàn bộ bằng chứng nghiệm thu tại mục 12.

### Số liệu tham chiếu

Fixture nghiệm thu tại `~/Videos/test-video` hiện có:

- video WebM dài `1762.188` giây, xấp xỉ `29:22`;
- SRT tiếng Anh gồm `245` cue;
- text của các cue gồm đúng `4.305` từ theo phép đếm whitespace sau chuẩn hóa;
- cue đầu bắt đầu tại `00:00:08,880`, cue cuối kết thúc tại `00:29:21,920`.

Số liệu ASR lịch sử trên một workload khác, chỉ dùng để định hướng chứ không được coi là baseline của fixture này: bốn clip ngắn mất `25,95s` ở concurrency 1, `22,68s` ở concurrency 2 và `22,88s` ở concurrency 4. Baseline quyết định rollout phải được đo lại trên chính video fixture, cùng máy, model, cấu hình và trạng thái warm-cache.

Mục tiêu hiệu năng cho fixture:

- số lần gọi ASR provider bằng `0` trên nhánh SRT;
- thời gian phần `vad + asr` của nhánh SRT không quá `10%` baseline ASR cùng fixture, đồng thời phần parse/validate/materialize SRT không quá `5s`;
- báo cáo cả thời gian tuyệt đối và hệ số `speedup = baseline_vad_asr / srt_vad_asr`; không suy diễn tăng tốc toàn pipeline từ riêng con số này.

## 2. Phạm vi và ngoài phạm vi

Trong phạm vi:

- parser/validator SRT độc lập;
- chọn nguồn transcript bằng explicit path, auto-discovery hoặc ASR fallback;
- timeline từ/cụm từ được nội suy từ timestamp cấp cue;
- provenance, risk flags, checksum, invalidation và resume;
- CLI run, batch, Studio, API upload và host-local source;
- unit, integration, Web/API, security, resume và acceptance test.

Ngoài phạm vi:

- thêm stage mới hoặc đổi thứ tự `StageName`;
- dùng SRT tiếng Việt làm bản dịch đích;
- đồng bộ lại SRT bằng forced alignment hoặc gọi ASR để “sửa” SRT;
- thay đổi hợp đồng translation/TTS/subtitle đầu ra;
- tự động sửa nội dung SRT ngoài chuẩn hóa biểu diễn vô hại;
- bật auto-detect mặc định ngay trong lát cắt đầu tiên.

## 3. Hiện trạng phải được bảo toàn

`JobManager` hiện đánh giá resume bằng trạng thái stage và checksum trong `manifest.json`. Những artifact bắt buộc của hai stage liên quan là:

- `vad`: `segments.v1.json` (`segments`, version 1);
- `asr`: `asr_segments.v1.json`, `transcript.v1.json`, `source_normalization.v1.json`; stage này còn xuất `word_timeline.v1.json` và có thể xuất `asr_word_chunks.v1.json`.

Batch hiện quét video trong một thư mục, chạy từng job tới hết `asr`, sau đó tạo glossary chung. Studio hiện hỗ trợ raw-body video upload và chọn video trong trusted root. Thiết kế mới phải mở rộng các seam này, không thay thế hợp đồng cũ.

## 4. Hợp đồng SRT

### 4.1 Định dạng được chấp nhận

Parser là module thuần, không phụ thuộc `JobManager`, provider hay filesystem ngoài thao tác đọc do caller thực hiện. Đầu vào là bytes/text; đầu ra canonical gồm:

```json
{
  "schema_version": "1.0",
  "source": {
    "kind": "srt",
    "original_name": "lesson.en.srt",
    "sha256": "...",
    "encoding": "utf-8-sig"
  },
  "cues": [
    {
      "cue_id": "srt_000001",
      "source_index": "1",
      "ordinal": 1,
      "start_ms": 8880,
      "end_ms": 17120,
      "text": "welcome back everyone ...",
      "risk_flags": []
    }
  ],
  "risk_flags": []
}
```

Quy tắc parse:

- hỗ trợ UTF-8 và UTF-8 có BOM; encoding khác phải lỗi rõ ràng, không dùng `errors=replace`;
- chấp nhận CRLF/LF và dấu phân cách millisecond `,` chuẩn SRT; có thể chấp nhận `.` như biến thể có gắn provenance;
- index cue được giữ như metadata nhưng `cue_id` sinh từ ordinal đọc được, vì index nguồn có thể thiếu hoặc không liên tục;
- nối text nhiều dòng bằng một khoảng trắng; chuyển marker YouTube `\h` thành khoảng trắng; chuẩn hóa whitespace và không đổi ký tự/nội dung còn lại;
- bỏ tag định dạng SRT chỉ khi có parser xác định và giữ `raw_text`; không dùng regex rộng có thể làm mất công thức hoặc dấu `<`/`>`;
- không sắp xếp lại cue, không gộp cue, không khử lặp và không tự sửa timestamp.

### 4.2 Lỗi cứng và cảnh báo chất lượng

Fail trước khi chạy provider tốn chi phí khi:

- file rỗng, không có cue hợp lệ, timestamp không parse được;
- `start_ms < 0`, `end_ms <= start_ms`, hoặc cue không theo thứ tự bắt đầu;
- text canonical của cue rỗng;
- số cue/tổng text vượt giới hạn cấu hình chống resource exhaustion;
- cue kết thúc vượt thời lượng video quá tolerance cấu hình;
- explicit SRT không đọc được hoặc checksum thay đổi trong lúc ingest.

Các trường hợp vẫn cho chạy nhưng phải gắn risk flag và hiện trong QA:

- cue chồng lấn: `srt_cue_overlap`;
- cue dài hoặc có quá nhiều từ: `srt_long_cue`;
- tốc độ đọc bất thường: `srt_high_reading_rate`;
- khoảng trống lớn: `srt_large_gap`;
- dấu câu/text đáng ngờ: `srt_text_suspicious`;
- timestamp cấp từ là nội suy: `srt_word_timing_interpolated`;
- dấu `.` được chấp nhận thay dấu `,`: `srt_noncanonical_timestamp_separator`.

Không coi SRT hợp lệ cú pháp là đúng nội dung. Provenance và flags phải tồn tại tới `transcript.v1.json`, `word_timeline.v1.json`, source sentence/cue và QA để reviewer biết timing không đến từ ASR word timestamps.

## 5. Chọn nguồn: override, auto-detect và fallback

Biểu diễn lựa chọn bằng một value object duy nhất, ví dụ `TranscriptSourceSelection`, thay vì rải boolean qua CLI/Web/pipeline. Ba mode:

- `disabled`: luôn dùng VAD + ASR;
- `auto`: tìm SRT cạnh video; nếu không có thì dùng ASR;
- `required`: bắt buộc dùng SRT đã chọn/tìm thấy, nếu không hợp lệ thì fail.

Thứ tự quyết định:

1. `--no-source-srt` hoặc lựa chọn “Không dùng SRT” trong Studio thắng mọi auto-detect.
2. Đường dẫn SRT explicit thắng auto-detect và được xử lý như `required`.
3. Mode `auto` xét đúng các sibling name theo thứ tự `<video-stem>.en.srt`, rồi `<video-stem>.srt`; không glob theo prefix gần đúng.
4. Không có candidate trong `auto` thì fallback ASR và ghi decision `auto_missing_fallback_asr`.
5. Candidate auto không đọc được/không hợp lệ thì hành vi do `srt_invalid_fallback` quyết định. Trong rollout ban đầu giá trị là `error`; chỉ cân nhắc `asr` sau khi UI/log/QA thể hiện cảnh báo đủ rõ.
6. Nhiều candidate cùng mức ưu tiên hoặc explicit path không trùng file thường phải fail deterministic, không chọn ngẫu nhiên.

Discovery chỉ chạy lúc tạo job. Resume job cũ hoặc job đã được tạo không được quét lại thư mục và tự đổi nguồn transcript.

## 6. Thiết kế pipeline không thêm stage

### 6.1 `job_init`

- Resolve lựa chọn nguồn trước khi copy input.
- Copy SRT explicit/discovered vào `input/source.en.srt` bằng temp file + atomic rename; không tham chiếu file ngoài workspace khi job đã khởi tạo.
- Tính SHA-256 trên bytes gốc, parse/validate và publish `artifacts/source_subtitles.v1.json` với artifact name `source_subtitles`, version 1, `created_by_stage=job_init`.
- Ghi decision/provenance vào `input_metadata.v1.json`: requested mode, resolved source (`srt`/`asr`), discovery reason, original filename và SHA-256. Không ghi absolute host path vào API response/log công khai.
- Nếu dùng ASR, không tạo artifact SRT và giữ output hiện tại.

Validation phải xảy ra trước bước gọi provider. `audio_extract` vẫn chạy vì các stage TTS/mixing cần audio gốc/vocals, nhưng không cần thay đổi hợp đồng.

### 6.2 `vad`

Nhánh ASR giữ nguyên. Nhánh SRT không gọi detector VAD mà materialize `segments.v1.json` từ cue canonical:

- một segment cho mỗi cue, ID ổn định bằng `cue_id`;
- `start_ms`/`end_ms` giữ nguyên;
- `split_reason = "srt_cue"`;
- `risk_flags` mang các cảnh báo cue và `srt_timing_source`;
- `source_audio` vẫn là `audio/vocals.wav` để giữ schema hiện tại.

Stage vẫn được mark `running/completed` và artifact vẫn do `StageArtifacts` publish. Với fixture chuẩn, tiến độ là `245/245` hoặc completed không có counter tùy hợp đồng được chọn thống nhất trong test.

### 6.3 `asr`

Nhánh ASR hiện tại không đổi. Nhánh SRT:

- tuyệt đối không khởi tạo/gọi `provider_bundle.asr.transcribe`;
- tạo row provenance theo cue dưới `raw/srt/<cue_id>.json` và `asr_segments.v1.json` để giữ checkpoint/resume cấp segment;
- materialize `transcript.v1.json` theo schema hiện tại, với `provider.type = "srt_import"`, source text/timing/risk flags từ cue;
- publish `source_normalization.v1.json` theo đúng hợp đồng hiện tại nhưng không giả vờ rằng nội dung đã qua ASR;
- publish `word_timeline.v1.json` từ timeline nội suy;
- chỉ tạo `asr_word_chunks.v1.json` nếu downstream/config hiện tại bắt buộc, với `source = "srt_import"`; không tạo raw ASR response giả.

Các hàm normalize transcript, source-normalization deterministic và sentence-first phía sau tiếp tục được tái sử dụng. Mọi logic dành riêng cho SRT phải kết thúc trước hợp đồng `transcript.v1.json` để `glossary` trở đi không cần biết cách ingest.

## 7. Nội suy word timeline và provenance

SRT chỉ có timestamp cấp cue. Timeline word phải deterministic và không tuyên bố chất lượng `word` như ASR thật.

Thuật toán đề xuất:

1. Tokenize bằng đúng tokenizer mà transcript/timeline downstream sử dụng; giữ mapping về substring nguồn.
2. Nếu cue có `n` token, chia độ dài `end_ms - start_ms` theo trọng số số grapheme không-whitespace của token; dấu câu đi cùng token trước đó.
3. Dùng cumulative integer allocation để mọi interval đơn điệu, không âm, token đầu bắt đầu đúng `start_ms`, token cuối kết thúc đúng `end_ms`, và không tích lũy sai số làm vượt cue.
4. Nếu duration ngắn hơn số token, cho phép một số boundary trùng nhau nhưng không cho `end < start`; gắn `srt_dense_word_timing` và route QA.
5. Không kéo word qua gap hoặc qua cue khác. Cue overlap được giữ nguyên và gắn flag, không tự dịch timestamp.

Mỗi transcript segment/word mang tối thiểu:

```json
{
  "timing_source": "srt_cue_interpolation",
  "timing_quality": "cue_interpolated",
  "source_cue_id": "srt_000001",
  "source_srt_sha256": "...",
  "risk_flags": ["srt_word_timing_interpolated"]
}
```

Các validator hiện chỉ chấp nhận ASR word timestamps cần được mở rộng bằng một nhánh quality explicit; không hạ cờ `require_word_timestamps` toàn cục và không gắn nhãn timestamp nội suy là timestamp ASR.

## 8. Checksum, invalidation, resume và job cũ

### 8.1 Checksum

Tách hai checksum:

- `source_srt_sha256`: hash bytes file đã copy, dùng phát hiện thay file;
- `canonical_srt_checksum`: hash JSON canonical gồm parser version, cue ordinal, start/end và text canonical, dùng làm input cho artifact downstream.

`segments`, ASR segment checkpoint, transcript, word timeline, source sentence plan, translation checkpoint và TTS checkpoint phải đưa canonical checksum/provenance vào checksum đầu vào trực tiếp hoặc gián tiếp. Nâng parser/interpolator version cũng phải làm checksum đổi.

Không đưa absolute path, mtime hoặc tên file vào semantic checksum; rename cùng bytes không được làm mất cache một cách vô ích.

### 8.2 Invalidation

- SRT bytes/parser/interpolator hoặc lựa chọn `srt ↔ asr` thay đổi: invalidate từ `vad`, giữ `job_init` và `audio_extract`, xóa/rebuild toàn bộ artifact từ `segments` trở đi.
- Chỉ metadata hiển thị như original filename thay đổi nhưng canonical checksum không đổi: không invalidate nội dung.
- Resume phải kiểm tra manifest checksum của `source_subtitles` trước khi xét `vad/asr` completed.
- Segment checkpoint SRT chỉ reuse khi cue ID, cue checksum, parser version và interpolation version đều khớp; không reuse theo ordinal đơn thuần.
- `--from-stage asr` không được dùng transcript SRT mới với `segments` VAD cũ; dependency mismatch phải kéo start stage về `vad` hoặc fail plan rõ ràng.

### 8.3 Job cũ

- Job không có trường `transcript_source` được hiểu là `legacy_asr`; không auto-discover khi resume.
- Manifest/job state schema cũ vẫn đọc được; field mới là optional với default tương thích.
- Không rewrite artifact/job state cũ chỉ vì đọc status hoặc `resume --dry-run`.
- Nếu người dùng chủ động gắn SRT vào job cũ, thao tác phải copy + validate atomically, preview resume plan, rồi invalidate từ `vad`; không fuzzy-map translation/review locks sang transcript mới.
- Review lock/checkpoint downstream chỉ reuse nếu checksum semantic unit hiện tại khớp chính xác theo cơ chế hiện có.

## 9. Hợp đồng CLI và batch

### 9.1 CLI đơn

Mở rộng `RunOptions` và `dubber run`:

```text
python cli.py run --input lesson.webm --source-srt lesson.en.srt ...
python cli.py run --input lesson.webm --source-srt auto ...
python cli.py run --input lesson.webm --no-source-srt ...
```

Hợp đồng:

- `--source-srt PATH`: explicit/required;
- `--source-srt auto`: opt-in auto discovery trong rollout ban đầu;
- `--no-source-srt`: explicit disabled;
- hai option mâu thuẫn phải bị argparse từ chối;
- JSON summary/status thêm `transcript_source`, `source_srt_name`, `source_srt_sha256` khi phù hợp, không xóa field cũ.

Với job đã tạo, thêm command hoặc option chuyên biệt để attach/replace/disable SRT và in resume plan trước mutation. Không biến `resume` thành nơi tự động discovery.

### 9.2 Batch

Mở rộng `BatchOptions` bằng mode chung và quy tắc sibling discovery theo từng video:

```text
python cli.py batch run --input-dir lessons --source-srt auto ...
python cli.py batch run --input-dir lessons --no-source-srt ...
```

- mỗi video resolve độc lập theo stem;
- `batch_manifest.json` ghi decision/checksum theo job;
- không dùng một SRT cho nhiều video chỉ vì prefix giống nhau;
- policy `required` làm fail/preflight toàn batch trước khi bắt đầu provider nếu bất kỳ video nào thiếu/sai SRT;
- policy `auto` báo riêng số job `srt_selected`, `asr_fallback`, `invalid`;
- resume batch dùng decision đã persist, không scan lại input directory.

## 10. Hợp đồng Studio và API

### 10.1 Studio

Form tạo job có khu vực “Nguồn transcript tiếng Anh” với ba trạng thái:

- “Tự tìm SRT cạnh video”;
- “Chọn/tải SRT”;
- “Không dùng SRT, chạy ASR”.

Sau khi chọn video, UI hiển thị tên SRT, kích thước, trạng thái validation, số cue, khoảng timestamp, checksum rút gọn và cảnh báo. Người dùng có thể đổi hoặc tắt trước khi submit. Trong trang job, hiển thị badge `SRT import` hoặc `ASR`, provenance và risk count; attach/replace/disable sau khi tạo phải có resume-plan preview và xác nhận rằng `vad` trở đi sẽ chạy lại.

Không ghi đè thiết kế Studio hiện hữu: bổ sung control vào upload/source panel và giữ luồng progress/review/output hiện tại.

### 10.2 API video-only tương thích

Giữ nguyên hoàn toàn:

```text
POST /api/jobs?filename=...&provider_mode=...
Content-Type: video/* | application/octet-stream
Body: raw video bytes
```

Request cũ tạo job ASR như trước trong giai đoạn rollout ban đầu. Không đổi sang multipart trên cùng endpoint.

### 10.3 API video + SRT

Thêm endpoint multipart riêng, ví dụ:

```text
POST /api/jobs/import
Content-Type: multipart/form-data
fields: video, source_srt, provider_mode, domain, domain_profile, glossary_review
```

Endpoint phải stream từng file vào `.part`, áp giới hạn riêng cho video và SRT, validate basename/suffix/content, fsync/atomic rename theo convention dự án, và dọn toàn bộ partial file khi một phần thất bại. Chỉ queue background task sau khi cả video và SRT đã được copy, checksum và validate thành công.

Mở rộng `POST /api/jobs/from-source` bằng field optional `source_srt_relative_path` và `source_srt_mode`. Cả video và SRT phải resolve qua `_trusted_path`, nằm trong trusted root, không symlink/escape và đúng loại file. Request cũ không có field mới vẫn hợp lệ.

Các response mới chỉ bổ sung field; lỗi dùng mã ổn định:

- `400`: tên/path/format/timestamp không hợp lệ;
- `413`: quá giới hạn;
- `415`: media type/suffix không hỗ trợ;
- `409`: source/checksum đổi trong lúc tạo hoặc mutation xung đột job đang chạy;
- `422`: mode/field mâu thuẫn.

## 11. Chiến lược test và rollout

### Lát 1 — parser/validator thuần

- Golden tests: CRLF/LF, BOM, multiline, `\h`, dấu câu/công thức, index thiếu/không liên tục.
- Negative tests: malformed timestamp, empty text, reversed duration, out-of-order, encoding lỗi, oversized cue/file.
- Property tests: parse deterministic; serialize canonical rồi hash ổn định; không mất/lặp text.

Gate: không cần pipeline/provider; fixture 245 cue và 4.305 từ parse đúng.

### Lát 2 — timeline và artifact pipeline

- Test invariants nội suy, rounding, cue rất ngắn, overlap và gap.
- Integration đến `stop_after=asr`: đủ artifact hiện tại, schema/provenance đúng, ASR spy có zero calls.
- So sánh downstream input shape giữa ASR và SRT bằng contract tests.

Gate: `glossary` và translation có thể tiêu thụ transcript SRT mà không có nhánh riêng.

### Lát 3 — checksum/resume/job cũ

- Resume không đổi SRT tái sử dụng artifact/checkpoint.
- Đổi một ký tự hoặc timestamp làm invalidate từ `vad` và downstream.
- Rename file cùng bytes không làm đổi canonical checksum.
- SRT bị xóa ngoài workspace không ảnh hưởng job vì đã copy; bản copy bị sửa làm manifest validation fail.
- Job legacy resume byte-for-byte như trước và không auto-discover.
- `resume --dry-run` không mutate state/artifact.

Gate: test checksum, manifest, review lock và resume đều qua.

### Lát 4 — CLI và batch

- Mutual exclusion, explicit/auto/disabled, missing/invalid fallback policy.
- Batch pairing deterministic, collision/ambiguous name, mixed SRT/ASR batch và required preflight.
- JSON summary backward-compatible.

Gate: không provider nào được gọi trước khi batch required preflight hoàn tất.

### Lát 5 — API, Studio và security

- Raw-body video-only regression tests giữ nguyên.
- Multipart success/partial failure/empty/oversize/wrong MIME/unsafe filename.
- Trusted-root traversal, symlink, sibling-root và TOCTOU tests cho video lẫn SRT.
- UI tests cho chọn/đổi/tắt SRT, keyboard/focus/error/progress, mobile layout và resume preview.
- Browser smoke test trên server thật; unit/Web test không thay thế screenshot/interaction QA.

Gate: không orphan `.part`, không lộ absolute host path và API cũ vẫn qua toàn bộ regression.

### Lát 6 — acceptance và enablement

1. Merge dưới feature flag/config, mặc định `disabled`.
2. Bật opt-in explicit SRT.
3. Bật opt-in `auto` cho CLI/Studio sau khi acceptance fixture qua.
4. Theo dõi tỷ lệ selected/fallback/invalid, risk flags, review và failure.
5. Chỉ đề xuất đổi default sang `auto` khi toàn bộ gate mục 12 có evidence và có rollback một cấu hình về `disabled`.

## 12. Bằng chứng nghiệm thu bắt buộc trước khi bật mặc định

Lưu evidence có timestamp, commit SHA, cấu hình resolved, Python/dependency version và machine/GPU/provider identity. Không dùng kết quả của workload khác thay thế.

- [ ] `git status --short` trước/sau được lưu; mọi thay đổi có sẵn ngoài scope được bảo toàn.
- [ ] Parser fixture trả đúng `245` cue và đúng `4.305` từ canonical.
- [ ] Chuỗi canonical `" ".join(cue.text)` khớp nguồn đã normalize whitespace; sequence/hash chứng minh không mất, không thêm và không lặp nội dung.
- [ ] Cue đầu/cuối và toàn bộ timestamp khớp SRT; timeline word nằm trong cue, đơn điệu và mang provenance nội suy.
- [ ] Pipeline SRT hoàn tất ít nhất tới `asr`; ASR provider spy/counter/log chứng minh đúng `0` call.
- [ ] `segments.v1.json`, `asr_segments.v1.json`, `transcript.v1.json`, `word_timeline.v1.json`, `source_normalization.v1.json` và manifest checksum đều hợp lệ.
- [ ] Một run đầy đủ tạo video, subtitle/QA và đi qua translation/TTS/mixing mà không cần nhánh downstream riêng.
- [ ] A/B cùng fixture, cùng commit/config/máy: ghi `vad`, `asr`, `vad+asr`, tổng pipeline, số provider call; đạt ngưỡng hiệu năng mục 1.
- [ ] Explicit, auto, disabled, missing, invalid, ambiguous và fallback policy đều có test/evidence.
- [ ] Replace/disable SRT invalidate đúng từ `vad`; unchanged resume reuse đúng; dry-run và job legacy không mutate.
- [ ] CLI single, batch mixed, host-local Studio, multipart upload và raw video-only API đều qua.
- [ ] Security tests traversal/symlink/oversize/partial cleanup/unsafe filename đều qua.
- [ ] Focused tests và toàn bộ test suite qua; nếu có lỗi nền, lưu command, exact failure, bằng chứng tái hiện trên base commit và phân loại rõ, không gọi là “pass”.
- [ ] Browser QA desktop/mobile và accessibility cơ bản hoàn tất; đính kèm screenshot hoặc trace tương tác.
- [ ] Rollback về `disabled` được thử và không cần migration phá hủy artifact/job cũ.

## 13. Checklist thực thi

- [ ] Ghi nhận `git status` và bảo toàn toàn bộ thay đổi đang có.
- [ ] Viết parser và validator SRT độc lập.
- [ ] Tạo word timeline nội suy, provenance và risk flags.
- [ ] Tích hợp nhánh SRT vào `vad`/`asr` mà không thêm stage.
- [ ] Hoàn thiện checksum, invalidation và resume.
- [ ] Thêm auto-discovery và tùy chọn CLI/batch.
- [ ] Thêm chọn/đổi/tắt SRT trong Studio.
- [ ] Thêm upload video + SRT, giữ API video-only tương thích.
- [ ] Viết unit, integration, Web/API, security và resume tests.
- [ ] Chạy nghiệm thu với `~/Videos/test-video`.
- [ ] Xác nhận 245 cue, 4.305 từ, không mất/lặp nội dung và không gọi ASR.
- [ ] So sánh thời gian với baseline ASR hiện tại.
- [ ] Chạy toàn bộ test suite và ghi rõ mọi lỗi nền có sẵn.
- [ ] Chỉ bật auto-detect mặc định sau khi toàn bộ tiêu chí đạt.

## 14. Điểm cần giữ khi triển khai

- Không dùng file JSONL do script thử nghiệm cạnh fixture làm contract production; acceptance phải đọc trực tiếp `.srt` bằng parser mới.
- Không đánh đồng “không gọi ASR” với “không cần audio extraction”; pipeline vẫn cần audio cho mixing và có thể cần vocals/BGM theo cấu hình.
- Không làm yếu validation timestamp ASR toàn cục để nhét timing nội suy; model hóa quality/provenance riêng.
- Không tự reuse translation/TTS/review sau khi source SRT đổi chỉ vì cue count giống nhau.
- Không báo speedup nếu chưa đo cùng fixture và cùng điều kiện; luôn tách thời gian ingest, `vad+asr` và end-to-end.

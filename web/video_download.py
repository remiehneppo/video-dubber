"""Download a single YouTube video for the existing local-file pipeline."""
from pathlib import Path
import re
import subprocess
from urllib.parse import parse_qs, urlsplit


def normalize_youtube_url(value: str) -> str:
    parsed = urlsplit(value.strip())
    host = parsed.netloc.lower()
    parts = parsed.path.strip("/").split("/")
    video_id = ""
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("Hãy nhập link video YouTube bắt đầu bằng https://")
    if host in {"youtu.be", "www.youtu.be"} and len(parts) == 1:
        video_id = parts[0]
    elif host in {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"}:
        if parsed.path == "/watch":
            video_id = parse_qs(parsed.query).get("v", [""])[0]
        elif len(parts) == 2 and parts[0] in {"shorts", "embed", "live"}:
            video_id = parts[1]
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise ValueError("Hãy nhập link một video YouTube hợp lệ, không phải playlist hoặc kênh")
    return f"https://www.youtube.com/watch?v={video_id}"


def download_youtube(url: str, directory: Path, max_bytes: int) -> Path:
    url = normalize_youtube_url(url)
    filename = f"youtube_{parse_qs(urlsplit(url).query)['v'][0]}"
    output = directory / f"{filename}.mp4"
    try:
        result = subprocess.run([
            "yt-dlp", "--ignore-config", "--no-plugin-dirs", "--no-playlist",
            "--quiet", "--no-warnings", "--no-progress", "--no-cache-dir",
            "--js-runtimes", "node", "--socket-timeout", "30", "--retries", "3",
            "--match-filters", "!is_live & !is_upcoming",
            "--max-filesize", str(max_bytes),
            "--format", "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/b",
            "--merge-output-format", "mp4", "--remux-video", "mp4",
            "--output", str(directory / f"{filename}.%(ext)s"), "--", url,
        ], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=3600)
    except FileNotFoundError as exc:
        raise RuntimeError("Chưa cài yt-dlp trên máy chủ") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Tải video YouTube quá thời gian cho phép (60 phút)") from exc
    if result.returncode:
        raise RuntimeError(f"Không tải được video YouTube: {result.stderr.strip()[-1000:]}")
    if output.is_symlink() or not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError("yt-dlp không tạo được video; video có thể đang phát trực tiếp hoặc không khả dụng")
    if output.stat().st_size > max_bytes:
        raise ValueError("Video YouTube vượt giới hạn dung lượng cho phép")
    return output

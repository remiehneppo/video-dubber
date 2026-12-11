"""Download a single YouTube video for the existing local-file pipeline."""
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import re
import subprocess
from urllib.parse import parse_qs, quote, urlsplit
from urllib.request import Request, urlopen

from dubber.core.job_metadata import sanitize_job_title

logger = logging.getLogger(__name__)


YOUTUBE_FILENAME_PATTERN = re.compile(r"^youtube_([A-Za-z0-9_-]{11})(?:\.[A-Za-z0-9]+)?$")
_EMPTY_META_VALUES = {"", "na", "n/a", "none", "null"}


@dataclass(frozen=True)
class YouTubeMetadata:
    video_id: str
    url: str
    title: str | None = None
    channel: str | None = None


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


def extract_youtube_video_id(value: str) -> str:
    normalized = normalize_youtube_url(value)
    return parse_qs(urlsplit(normalized).query)["v"][0]


def sanitize_video_title(value: object) -> str | None:
    return sanitize_job_title(value)


def _clean_meta_field(value: object) -> str | None:
    cleaned = sanitize_video_title(value)
    if not cleaned or cleaned.casefold() in _EMPTY_META_VALUES:
        return None
    return cleaned


def _parse_title_channel_line(line: str) -> tuple[str | None, str | None]:
    if "\t" in line:
        raw_title, raw_channel = line.split("\t", 1)
        return _clean_meta_field(raw_title), _clean_meta_field(raw_channel)
    return _clean_meta_field(line), None


def youtube_title_sidecar(video_path: Path) -> Path:
    return video_path.with_suffix(".title.txt")


def youtube_meta_sidecar(video_path: Path) -> Path:
    return video_path.with_suffix(".meta.json")


def read_youtube_title_sidecar(video_path: Path) -> str | None:
    sidecar = youtube_title_sidecar(video_path)
    if sidecar.is_symlink() or not sidecar.is_file():
        return None
    try:
        return sanitize_video_title(sidecar.read_text(encoding="utf-8"))
    except OSError:
        return None


def read_youtube_meta_sidecar(video_path: Path) -> dict[str, str | None] | None:
    sidecar = youtube_meta_sidecar(video_path)
    if sidecar.is_symlink() or not sidecar.is_file():
        return None
    try:
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    return {
        "video_id": _clean_meta_field(payload.get("video_id")),
        "url": _clean_meta_field(payload.get("url")),
        "title": _clean_meta_field(payload.get("title")),
        "channel": _clean_meta_field(payload.get("channel")),
    }


def fetch_youtube_metadata(url: str, timeout: int = 5) -> YouTubeMetadata:
    normalized = normalize_youtube_url(url)
    video_id = parse_qs(urlsplit(normalized).query)["v"][0]
    oembed_url = f"https://www.youtube.com/oembed?url={quote(normalized, safe=':/?=&')}&format=json"
    req = Request(oembed_url, headers={"User-Agent": "Mozilla/5.0 (compatible; VideoDubber/2.0)"})
    try:
        with urlopen(req, timeout=min(timeout, 4)) as response:
            if getattr(response, "status", 200) == 200:
                payload = json.loads(response.read().decode("utf-8"))
                if isinstance(payload, dict):
                    title = _clean_meta_field(payload.get("title"))
                    channel = _clean_meta_field(payload.get("author_name"))
                    if title:
                        return YouTubeMetadata(
                            video_id=video_id,
                            url=normalized,
                            title=title,
                            channel=channel,
                        )
    except Exception as exc:
        logger.debug("youtube oEmbed lookup failed for %s: %s", normalized, exc)
    try:
        result = subprocess.run([
            "yt-dlp", "--ignore-config", "--no-plugin-dirs", "--no-playlist",
            "--quiet", "--no-warnings", "--no-progress", "--no-cache-dir",
            "--js-runtimes", "node", "--socket-timeout", str(min(timeout, 15)),
            "--print", "%(title)s\t%(channel,uploader)s", "--", normalized,
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout)
        if result.returncode == 0:
            lines = [line.strip() for line in (getattr(result, "stdout", "") or "").splitlines() if line.strip()]
            if lines:
                title, channel = _parse_title_channel_line(lines[-1])
                if title or channel:
                    return YouTubeMetadata(
                        video_id=video_id,
                        url=normalized,
                        title=title,
                        channel=channel,
                    )
    except Exception as exc:
        logger.debug("yt-dlp metadata lookup failed for %s: %s", normalized, exc)
    return YouTubeMetadata(video_id=video_id, url=normalized)


def fetch_youtube_title(url: str, timeout: int = 5) -> str | None:
    return fetch_youtube_metadata(url, timeout=timeout).title


def download_youtube(url: str, directory: Path, max_bytes: int) -> Path:
    url = normalize_youtube_url(url)
    video_id = parse_qs(urlsplit(url).query)["v"][0]
    filename = f"youtube_{video_id}"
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
            "--no-simulate", "--print", "after_move:%(title)s\t%(channel,uploader)s",
            "--output", str(directory / f"{filename}.%(ext)s"), "--", url,
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=3600)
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
    stdout_lines = [line.strip() for line in (getattr(result, "stdout", "") or "").splitlines() if line.strip()]
    if stdout_lines:
        title, channel = _parse_title_channel_line(stdout_lines[-1])
        if title:
            youtube_title_sidecar(output).write_text(title, encoding="utf-8")
        if title or channel:
            youtube_meta_sidecar(output).write_text(
                json.dumps(
                    {
                        "video_id": video_id,
                        "url": url,
                        "title": title,
                        "channel": channel,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
    return output

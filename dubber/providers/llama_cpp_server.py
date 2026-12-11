from __future__ import annotations

import atexit
import os
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import weakref
from pathlib import Path
from typing import Any

import httpx

from dubber.core.models import LLMSamplingParams
from dubber.providers.llm_openai_compatible import (
    LLMTextResult,
    OpenAICompatibleLLMProvider,
)


def resolve_gguf_model_path(model_path: str, preferred_model: str = "") -> Path:
    """Resolve a GGUF file path from either a file path or a model directory."""
    raw = model_path.strip()
    if not raw:
        raise ValueError("llama_cpp_server requires a non-empty model_path")
    target = Path(raw).expanduser()
    if not target.exists():
        raise ValueError(f"GGUF model_path does not exist: {target}")
    if target.is_file():
        if target.suffix.lower() != ".gguf":
            raise ValueError(f"GGUF model_path must be a .gguf file: {target}")
        if preferred_model and target.name != preferred_model and target.stem != preferred_model:
            raise ValueError(
                f"Configured model {preferred_model!r} does not match GGUF file {target.name!r}"
            )
        return target
    if not target.is_dir():
        raise ValueError(f"GGUF model_path must be a .gguf file or directory: {target}")

    candidates = sorted(path for path in target.iterdir() if path.is_file() and path.suffix.lower() == ".gguf")
    if not candidates:
        raise ValueError(f"No .gguf files found in directory: {target}")
    if preferred_model:
        for candidate in candidates:
            if candidate.name == preferred_model or candidate.stem == preferred_model:
                return candidate
        names = ", ".join(candidate.name for candidate in candidates)
        raise ValueError(
            f"GGUF model {preferred_model!r} not found in {target} (available: {names})"
        )
    if len(candidates) == 1:
        return candidates[0]
    names = ", ".join(candidate.name for candidate in candidates)
    raise ValueError(
        f"Multiple .gguf files found in {target}; set 'model' to pick one of: {names}"
    )


def list_gguf_models(model_path: str) -> list[str]:
    """Return sorted GGUF basenames without exposing full filesystem paths."""
    raw = model_path.strip()
    if not raw:
        return []
    target = Path(raw).expanduser()
    if not target.exists():
        return []
    if target.is_file():
        return [target.name] if target.suffix.lower() == ".gguf" else []
    if target.is_dir():
        return sorted(
            path.name
            for path in target.iterdir()
            if path.is_file() and path.suffix.lower() == ".gguf"
        )
    return []


def resolve_llama_server_binary(server_binary: str = "llama-server") -> str:
    """Locate the llama-server executable in PATH or ~/.local/bin."""
    candidate = server_binary.strip() or "llama-server"
    found = shutil.which(candidate)
    if found:
        return found
    explicit = Path(candidate).expanduser()
    if explicit.is_file() and os.access(explicit, os.X_OK):
        return str(explicit)
    if candidate == "llama-server":
        local_bin = Path.home() / ".local" / "bin" / "llama-server"
        if local_bin.is_file() and os.access(local_bin, os.X_OK):
            return str(local_bin)
    raise ValueError(
        f"Could not find executable {candidate!r}; install llama.cpp server or set server_binary"
    )


def _find_free_port(host: str) -> int:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.bind((host.strip("[]"), 0))
        return int(sock.getsockname()[1])


def _format_url_host(host: str) -> str:
    clean = host.strip()
    if ":" in clean and not (clean.startswith("[") and clean.endswith("]")):
        return f"[{clean}]"
    return clean


_ACTIVE_MANAGERS_LOCK = threading.Lock()
_ACTIVE_MANAGERS: weakref.WeakSet[LlamaCppServerManager] = weakref.WeakSet()
_ATEXIT_REGISTERED = False


def _cleanup_all_managers() -> None:
    with _ACTIVE_MANAGERS_LOCK:
        managers = list(_ACTIVE_MANAGERS)
    for manager in managers:
        try:
            manager.close()
        except Exception:
            pass


class LlamaCppServerManager:
    """Thread-safe lazy lifecycle manager for a local llama-server child process."""

    def __init__(
        self,
        *,
        gguf_path: Path,
        server_binary: str = "llama-server",
        host: str = "127.0.0.1",
        port: int = 0,
        ctx_size: int = 4096,
        gpu_layers: str = "auto",
        parallel: int = 2,
        startup_timeout_sec: int = 120,
        extra_args: tuple[str, ...] = (),
    ) -> None:
        self.gguf_path = gguf_path
        self.server_binary = server_binary
        self.host = host
        self.port = port
        self.ctx_size = ctx_size
        self.gpu_layers = gpu_layers
        self.parallel = parallel
        self.startup_timeout_sec = startup_timeout_sec
        self.extra_args = tuple(extra_args)

        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._base_url: str = ""
        self._stderr_file: Any = None
        self._stderr_path: Path | None = None

    def ensure_started(self) -> str:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None and self._base_url:
                return self._base_url
            self._cleanup_locked()
            binary = resolve_llama_server_binary(self.server_binary)
            bound_port = self.port if self.port > 0 else _find_free_port(self.host)
            tmp = tempfile.NamedTemporaryFile(
                prefix="dubber_llama_server_",
                suffix=".log",
                delete=False,
            )
            self._stderr_file = tmp
            self._stderr_path = Path(tmp.name)
            cmd = [
                binary,
                "-m",
                str(self.gguf_path),
                "--host",
                self.host,
                "--port",
                str(bound_port),
                "-c",
                str(self.ctx_size),
                "-ngl",
                str(self.gpu_layers),
                "-np",
                str(self.parallel),
                "--jinja",
                *self.extra_args,
            ]
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=self._stderr_file,
            )
            global _ATEXIT_REGISTERED
            with _ACTIVE_MANAGERS_LOCK:
                _ACTIVE_MANAGERS.add(self)
                if not _ATEXIT_REGISTERED:
                    atexit.register(_cleanup_all_managers)
                    _ATEXIT_REGISTERED = True

            root_url = f"http://{_format_url_host(self.host)}:{bound_port}"
            try:
                self._wait_until_ready_locked(root_url)
            except Exception:
                self._cleanup_locked()
                raise
            self._base_url = f"{root_url}/v1"
            return self._base_url

    def _wait_until_ready_locked(self, root_url: str) -> None:
        assert self._proc is not None
        deadline = time.monotonic() + max(1, int(self.startup_timeout_sec))
        last_error = ""
        with httpx.Client(timeout=2.0) as client:
            while time.monotonic() < deadline:
                exit_code = self._proc.poll()
                if exit_code is not None:
                    tail = self._read_stderr_tail()
                    raise RuntimeError(
                        f"llama-server exited early with code {exit_code}: {tail}"
                    )
                for endpoint in ("/health", "/v1/models"):
                    try:
                        response = client.get(f"{root_url}{endpoint}")
                        if response.status_code == 200:
                            return
                        last_error = f"{endpoint} returned HTTP {response.status_code}"
                    except httpx.HTTPError as exc:
                        last_error = str(exc)
                time.sleep(0.25)
        tail = self._read_stderr_tail()
        raise TimeoutError(
            f"llama-server did not become ready within {self.startup_timeout_sec}s "
            f"(last={last_error}): {tail}"
        )

    def _read_stderr_tail(self, max_chars: int = 1200) -> str:
        if self._stderr_file is not None:
            try:
                self._stderr_file.flush()
            except OSError:
                pass
        if self._stderr_path is None or not self._stderr_path.exists():
            return ""
        try:
            text = self._stderr_path.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            return ""
        if len(text) <= max_chars:
            return text
        return text[-max_chars:]

    def close(self) -> None:
        with self._lock:
            self._cleanup_locked()

    def _cleanup_locked(self) -> None:
        proc = self._proc
        self._proc = None
        self._base_url = ""
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
        if self._stderr_file is not None:
            try:
                self._stderr_file.close()
            except OSError:
                pass
            self._stderr_file = None
        if self._stderr_path is not None:
            try:
                self._stderr_path.unlink(missing_ok=True)
            except OSError:
                pass
            self._stderr_path = None
        with _ACTIVE_MANAGERS_LOCK:
            _ACTIVE_MANAGERS.discard(self)


class LlamaCppServerLLMProvider:
    """LLM provider backed by a lazily managed local llama-server instance."""

    def __init__(
        self,
        *,
        model: str,
        manager: LlamaCppServerManager,
        max_attempts: int = 5,
        retry_delay_sec: float = 0.5,
        request_timeout_sec: float = 120,
    ) -> None:
        self.model = model
        self.manager = manager
        self.client = None
        self.max_attempts = max_attempts
        self.retry_delay_sec = retry_delay_sec
        self.request_timeout_sec = request_timeout_sec
        self._delegate_lock = threading.Lock()
        self._cached_delegate: tuple[str, OpenAICompatibleLLMProvider] | None = None

    def _delegate(self) -> OpenAICompatibleLLMProvider:
        base_url = self.manager.ensure_started()
        with self._delegate_lock:
            if self._cached_delegate is not None and self._cached_delegate[0] == base_url:
                return self._cached_delegate[1]
            provider = OpenAICompatibleLLMProvider(
                base_url=base_url,
                api_key="local-llama",
                model=self.model,
                max_attempts=self.max_attempts,
                retry_delay_sec=self.retry_delay_sec,
                request_timeout_sec=self.request_timeout_sec,
            )
            self._cached_delegate = (base_url, provider)
            return provider

    async def complete_text(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        repeat_penalty: float | None = None,
        max_tokens: int | None = None,
        sampling: LLMSamplingParams | None = None,
    ) -> LLMTextResult:
        return await self._delegate().complete_text(
            messages,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repeat_penalty=repeat_penalty,
            max_tokens=max_tokens,
            sampling=sampling,
        )

    async def complete_structured_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any],
        *,
        response_name: str,
        response_description: str,
        max_tokens: int | None = None,
        schema_mode: str = "lean_fallback",
        sampling: LLMSamplingParams | None = None,
    ) -> dict[str, Any]:
        return await self._delegate().complete_structured_json(
            system_prompt,
            user_prompt,
            schema,
            response_name=response_name,
            response_description=response_description,
            max_tokens=max_tokens,
            schema_mode=schema_mode,
            sampling=sampling,
        )

    async def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any],
    ) -> dict[str, Any]:
        return await self._delegate().complete_json(system_prompt, user_prompt, schema)

    def close(self) -> None:
        with self._delegate_lock:
            self._cached_delegate = None
        self.manager.close()

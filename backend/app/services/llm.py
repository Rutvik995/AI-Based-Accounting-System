from __future__ import annotations

import base64
import hashlib
import json
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Generic, TypeVar

import groq
from pydantic import BaseModel, ValidationError

from app.core.config import settings
from app.services.preprocess import MAX_PAGES_PER_LLM_REQUEST

T = TypeVar("T", bound=BaseModel)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


class LLMError(RuntimeError):
    """Base error for LLM client wrapper failures."""


class LLMConfigurationError(LLMError):
    """Raised when required Groq configuration (API key or model name) is missing."""


class LLMValidationError(LLMError):
    """Raised when LLM output fails JSON parsing or Pydantic validation after retries."""

    def __init__(
        self,
        message: str,
        *,
        raw_outputs: list[str] | None = None,
        tokens_in: int = 0,
        tokens_out: int = 0,
        latency_ms: int = 0,
        retries: int = 0,
    ) -> None:
        super().__init__(message)
        self.raw_outputs = raw_outputs or []
        self.tokens_in = tokens_in
        self.tokens_out = tokens_out
        self.latency_ms = latency_ms
        self.retries = retries


@dataclass(frozen=True)
class LLMResult(Generic[T]):
    parsed: T
    raw_json: dict[str, Any]
    model_name: str
    prompt_version: str
    tokens_in: int
    tokens_out: int
    latency_ms: int
    retries: int
    cache_hit: bool = False


class LLMCache:
    """In-memory + filesystem cache keyed by (file_sha256, prompt_version, model_name)."""

    def __init__(self, cache_dir: Path | None = None) -> None:
        self._memory: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.cache_dir = cache_dir

    @staticmethod
    def _disk_path(cache_dir: Path, file_sha256: str, prompt_version: str, model: str) -> Path:
        digest = hashlib.sha256(f"{file_sha256}|{prompt_version}|{model}".encode("utf-8")).hexdigest()
        return cache_dir / f"{digest}.json"

    def get(self, file_sha256: str, prompt_version: str, model: str) -> dict[str, Any] | None:
        key = (file_sha256, prompt_version, model)
        if key in self._memory:
            return self._memory[key]
        if self.cache_dir is not None:
            path = self._disk_path(self.cache_dir, file_sha256, prompt_version, model)
            if path.exists():
                payload = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
                self._memory[key] = payload
                return payload
        return None

    def set(
        self,
        file_sha256: str,
        prompt_version: str,
        model: str,
        raw_json: dict[str, Any],
    ) -> None:
        key = (file_sha256, prompt_version, model)
        serializable = json.loads(json.dumps(raw_json, default=str))
        self._memory[key] = serializable
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            path = self._disk_path(self.cache_dir, file_sha256, prompt_version, model)
            path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")


def encode_image_base64(image_path: Path) -> str:
    """Encode a PNG/JPEG image file into a base64 data URI."""
    path = Path(image_path)
    suffix = path.suffix.lower()
    mime = "image/png" if suffix == ".png" else "image/jpeg"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _strip_code_fences(raw_text: str) -> str:
    stripped = raw_text.strip()
    match = _CODE_FENCE_RE.match(stripped)
    if match:
        return match.group(1).strip()
    return stripped


def _is_rate_limit_error(exc: Exception) -> bool:
    if isinstance(exc, groq.RateLimitError):
        return True
    status_code = getattr(exc, "status_code", None)
    if status_code == 429:
        return True
    return False


class GroqLLMService:
    """Groq API wrapper supporting base64 vision calls, Pydantic retries, backoff, and caching."""

    def __init__(
        self,
        *,
        client: Any | None = None,
        cache: LLMCache | None = None,
        max_json_retries: int = 2,
        max_rate_limit_retries: int = 3,
        base_backoff_seconds: float = 1.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        temperature: float = 0.0,
    ) -> None:
        self._client = client
        self.cache = (
            cache
            if cache is not None
            else LLMCache(cache_dir=Path(settings.STORAGE_DIR) / ".llm_cache")
        )
        self.max_json_retries = max_json_retries
        self.max_rate_limit_retries = max_rate_limit_retries
        self.base_backoff_seconds = base_backoff_seconds
        self.sleep_fn = sleep_fn
        self.temperature = temperature

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not settings.GROQ_API_KEY:
            raise LLMConfigurationError("GROQ_API_KEY is not configured")
        self._client = groq.Groq(api_key=settings.GROQ_API_KEY)
        return self._client

    @staticmethod
    def resolve_model(*, has_images: bool, model_override: str | None = None) -> str:
        if model_override:
            return model_override
        model = settings.GROQ_VISION_MODEL if has_images else settings.GROQ_TEXT_MODEL
        env_name = "GROQ_VISION_MODEL" if has_images else "GROQ_TEXT_MODEL"
        if not model:
            raise LLMConfigurationError(f"{env_name} is not configured")
        return model

    def _call_with_rate_limit_backoff(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
    ) -> tuple[str, int, int, int]:
        client = self._get_client()
        for attempt in range(self.max_rate_limit_retries + 1):
            start = time.perf_counter()
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=self.temperature,
                    response_format={"type": "json_object"},
                )
                elapsed_ms = int((time.perf_counter() - start) * 1000)
                content = response.choices[0].message.content or ""
                usage = getattr(response, "usage", None)
                tokens_in = int(getattr(usage, "prompt_tokens", 0) or 0)
                tokens_out = int(getattr(usage, "completion_tokens", 0) or 0)
                return content, tokens_in, tokens_out, elapsed_ms
            except Exception as exc:
                if _is_rate_limit_error(exc) and attempt < self.max_rate_limit_retries:
                    delay = self.base_backoff_seconds * (2**attempt)
                    self.sleep_fn(delay)
                    continue
                raise

        raise LLMError("Exhausted rate-limit retries")

    def call_json(
        self,
        *,
        prompt: str,
        prompt_version: str,
        schema: type[T],
        file_sha256: str,
        image_paths: Sequence[Path] | None = None,
        system_prompt: str | None = None,
        model_override: str | None = None,
    ) -> LLMResult[T]:
        """Call Groq chat completions and validate JSON output against ``schema``."""
        images = [Path(p) for p in (image_paths or [])]
        if len(images) > MAX_PAGES_PER_LLM_REQUEST:
            raise ValueError(
                f"At most {MAX_PAGES_PER_LLM_REQUEST} images are allowed per LLM request, got {len(images)}"
            )

        model = self.resolve_model(has_images=bool(images), model_override=model_override)

        cached = self.cache.get(file_sha256, prompt_version, model)
        if cached is not None:
            parsed = schema.model_validate(cached)
            return LLMResult(
                parsed=parsed,
                raw_json=cached,
                model_name=model,
                prompt_version=prompt_version,
                tokens_in=0,
                tokens_out=0,
                latency_ms=0,
                retries=0,
                cache_hit=True,
            )

        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        if images:
            user_content: list[dict[str, Any]] | str = [{"type": "text", "text": prompt}]
            for img_path in images:
                user_content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": encode_image_base64(img_path)},
                    }
                )
        else:
            user_content = prompt

        messages.append({"role": "user", "content": user_content})

        total_tokens_in = 0
        total_tokens_out = 0
        total_latency_ms = 0
        raw_outputs: list[str] = []

        for attempt in range(self.max_json_retries + 1):
            raw_text, t_in, t_out, latency = self._call_with_rate_limit_backoff(
                model=model,
                messages=messages,
            )
            total_tokens_in += t_in
            total_tokens_out += t_out
            total_latency_ms += latency
            raw_outputs.append(raw_text)

            cleaned = _strip_code_fences(raw_text)
            try:
                data = json.loads(cleaned, parse_float=Decimal)
                if not isinstance(data, dict):
                    raise ValueError("Expected top-level JSON object")
                parsed = schema.model_validate(data)
                self.cache.set(file_sha256, prompt_version, model, data)
                return LLMResult(
                    parsed=parsed,
                    raw_json=data,
                    model_name=model,
                    prompt_version=prompt_version,
                    tokens_in=total_tokens_in,
                    tokens_out=total_tokens_out,
                    latency_ms=total_latency_ms,
                    retries=attempt,
                    cache_hit=False,
                )
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                if attempt < self.max_json_retries:
                    messages.append({"role": "assistant", "content": raw_text})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"Invalid JSON or schema validation error: {exc}. "
                                "Return ONLY a valid JSON object matching the exact schema."
                            ),
                        }
                    )
                    continue

                raise LLMValidationError(
                    f"Failed to validate LLM output against {schema.__name__} after "
                    f"{self.max_json_retries} retries: {exc}",
                    raw_outputs=raw_outputs,
                    tokens_in=total_tokens_in,
                    tokens_out=total_tokens_out,
                    latency_ms=total_latency_ms,
                    retries=attempt,
                ) from exc

        raise LLMError("Unexpected termination of JSON validation loop")

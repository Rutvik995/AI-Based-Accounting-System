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
from typing import Any, TypeVar

import groq
from pydantic import BaseModel, ValidationError

from app.core.config import settings
from app.core.scrubber import scrub_data, scrub_text

T = TypeVar("T", bound=BaseModel)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


def _strip_code_fences(raw_text: str) -> str:
    stripped = raw_text.strip()
    m = _CODE_FENCE_RE.match(stripped)
    return m.group(1).strip() if m else stripped


def _encode_image_b64(image_path: Path) -> str:
    path = Path(image_path)
    suffix = path.suffix.lower()
    mime = "image/png" if suffix == ".png" else "image/jpeg"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _is_rate_limit(exc: Exception) -> bool:
    if isinstance(exc, groq.RateLimitError):
        return True
    return getattr(exc, "status_code", None) == 429


def _extract_json_fallback(text: str) -> dict[str, Any] | None:
    """When JSON mode is off or thinking text precedes JSON, try locating top-level braces."""
    cleaned = _strip_code_fences(text)
    try:
        obj = json.loads(cleaned, parse_float=Decimal)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(cleaned[start : end + 1], parse_float=Decimal)
                return obj if isinstance(obj, dict) else None
            except json.JSONDecodeError:
                return None
        return None


@dataclass
class TracedLLMCall:
    prompt_text: str
    prompt_version: str
    model_name: str
    temperature: float
    response_format: dict[str, Any] | None
    max_tokens: int | None
    raw_response: str | None
    parsed_json: dict[str, Any] | None
    parsed_model: Any | None
    schema_errors: list[str]
    retries: int
    tokens_in: int
    tokens_out: int
    reasoning_tokens: int
    finish_reason: str | None
    latency_ms: int
    cache_hit: bool
    api_error: str | None
    hit_429: bool = False


class DiagnosticLLMRunner:
    """Traced, cacheable Groq wrapper preserving original latency & tokens on cache hits."""

    def __init__(
        self,
        *,
        cache_dir: Path,
        client: Any | None = None,
        temperature: float = 0.0,
        max_json_retries: int = 2,
        max_rate_limit_retries: int = 3,
        base_backoff_seconds: float = 2.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._client = client
        self.temperature = temperature
        self.max_json_retries = max_json_retries
        self.max_rate_limit_retries = max_rate_limit_retries
        self.base_backoff_seconds = base_backoff_seconds
        self.sleep_fn = sleep_fn

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not settings.GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY is not configured")
        self._client = groq.Groq(api_key=settings.GROQ_API_KEY)
        return self._client

    def _cache_path(self, key_parts: dict[str, Any]) -> Path:
        raw = json.dumps(key_parts, sort_keys=True, default=str)
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def call_traced(
        self,
        *,
        cache_key_id: str,
        prompt_text: str,
        prompt_version: str,
        schema: type[T],
        model_name: str,
        image_paths: Sequence[Path] | None = None,
        use_json_mode: bool = True,
        max_tokens: int | None = None,
        experiment_tag: str = "baseline",
        max_retries_override: int | None = None,
    ) -> TracedLLMCall:
        resp_fmt = {"type": "json_object"} if use_json_mode else None
        key_parts = {
            "id": cache_key_id,
            "prompt_version": prompt_version,
            "prompt_hash": hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()[:16],
            "model": model_name,
            "temperature": self.temperature,
            "response_format": resp_fmt,
            "max_tokens": max_tokens,
            "experiment_tag": experiment_tag,
        }
        cache_path = self._cache_path(key_parts)

        if cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"), parse_float=Decimal)
            parsed_model = None
            schema_errors = list(cached.get("schema_errors") or [])
            if cached.get("parsed_json") is not None and not schema_errors:
                try:
                    parsed_model = schema.model_validate(cached["parsed_json"])
                except ValidationError as exc:
                    schema_errors.append(str(exc))
            return TracedLLMCall(
                prompt_text=scrub_text(prompt_text),
                prompt_version=prompt_version,
                model_name=model_name,
                temperature=self.temperature,
                response_format=resp_fmt,
                max_tokens=max_tokens,
                raw_response=cached.get("raw_response"),
                parsed_json=cached.get("parsed_json"),
                parsed_model=parsed_model,
                schema_errors=schema_errors,
                retries=int(cached.get("retries", 0)),
                tokens_in=int(cached.get("tokens_in", 0)),
                tokens_out=int(cached.get("tokens_out", 0)),
                reasoning_tokens=int(cached.get("reasoning_tokens", 0)),
                finish_reason=cached.get("finish_reason"),
                latency_ms=int(cached.get("latency_ms", 0)),
                cache_hit=True,
                api_error=cached.get("api_error"),
                hit_429=bool(cached.get("hit_429", False)),
            )

        images = [Path(p) for p in (image_paths or [])]
        if images:
            content: list[dict[str, Any]] | str = [{"type": "text", "text": prompt_text}]
            for p in images:
                content.append({"type": "image_url", "image_url": {"url": _encode_image_b64(p)}})
        else:
            content = prompt_text

        messages: list[dict[str, Any]] = [{"role": "user", "content": content}]
        retries_allowed = self.max_json_retries if max_retries_override is None else max_retries_override

        total_in = 0
        total_out = 0
        total_reasoning = 0
        last_finish_reason: str | None = None
        total_ms = 0
        retries_used = 0
        raw_response: str | None = None
        parsed_json: dict[str, Any] | None = None
        parsed_model: Any | None = None
        schema_errors: list[str] = []
        api_error: str | None = None
        hit_429 = False

        client = self._get_client()

        for attempt in range(retries_allowed + 1):
            req_kwargs: dict[str, Any] = {
                "model": model_name,
                "messages": messages,
                "temperature": self.temperature,
            }
            if resp_fmt is not None:
                req_kwargs["response_format"] = resp_fmt
            if max_tokens is not None:
                req_kwargs["max_tokens"] = max_tokens

            raw_text = ""
            call_exc: Exception | None = None
            for rl_attempt in range(self.max_rate_limit_retries + 1):
                t0 = time.perf_counter()
                try:
                    resp = client.chat.completions.create(**req_kwargs)
                    total_ms += int((time.perf_counter() - t0) * 1000)
                    last_finish_reason = getattr(resp.choices[0], "finish_reason", None)
                    raw_text = resp.choices[0].message.content or ""
                    usage = getattr(resp, "usage", None)
                    total_in += int(getattr(usage, "prompt_tokens", 0) or 0)
                    total_out += int(getattr(usage, "completion_tokens", 0) or 0)
                    details = getattr(usage, "completion_tokens_details", None)
                    if details is not None:
                        total_reasoning += int(getattr(details, "reasoning_tokens", 0) or 0)
                    call_exc = None
                    break
                except Exception as exc:
                    total_ms += int((time.perf_counter() - t0) * 1000)
                    if _is_rate_limit(exc):
                        hit_429 = True
                        if rl_attempt < self.max_rate_limit_retries:
                            self.sleep_fn(self.base_backoff_seconds * (2**rl_attempt))
                            continue
                    call_exc = exc
                    break

            if call_exc is not None:
                api_error = scrub_text(str(call_exc))
                break

            raw_response = scrub_text(raw_text)
            obj = _extract_json_fallback(raw_text)
            if obj is None:
                err_msg = "JSON decode failed: response did not contain a valid JSON object"
                schema_errors.append(err_msg)
            else:
                try:
                    parsed_model = schema.model_validate(obj)
                    parsed_json = scrub_data(json.loads(json.dumps(obj, default=str)))
                    break
                except ValidationError as exc:
                    err_msg = f"Pydantic validation error: {exc}"
                    schema_errors.append(scrub_text(err_msg))

            if attempt < retries_allowed:
                retries_used += 1
                messages.append({"role": "assistant", "content": raw_text})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"{schema_errors[-1]}. Return ONLY a valid JSON object matching the exact schema."
                        ),
                    }
                )
            else:
                break

        record = scrub_data(
            {
                "prompt_text": scrub_text(prompt_text),
                "prompt_version": prompt_version,
                "model_name": model_name,
                "temperature": self.temperature,
                "response_format": resp_fmt,
                "max_tokens": max_tokens,
                "raw_response": raw_response,
                "parsed_json": parsed_json,
                "schema_errors": schema_errors,
                "retries": retries_used,
                "tokens_in": total_in,
                "tokens_out": total_out,
                "reasoning_tokens": total_reasoning,
                "finish_reason": last_finish_reason,
                "latency_ms": total_ms,
                "api_error": api_error,
                "hit_429": hit_429,
            }
        )
        # Do not poison persistent cache with transient rate-limit errors unless exhausted intentionally
        if not hit_429 or parsed_model is not None:
            cache_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

        return TracedLLMCall(
            prompt_text=record["prompt_text"],
            prompt_version=prompt_version,
            model_name=model_name,
            temperature=self.temperature,
            response_format=resp_fmt,
            max_tokens=max_tokens,
            raw_response=record["raw_response"],
            parsed_json=record["parsed_json"],
            parsed_model=parsed_model,
            schema_errors=record["schema_errors"],
            retries=retries_used,
            tokens_in=total_in,
            tokens_out=total_out,
            reasoning_tokens=total_reasoning,
            finish_reason=last_finish_reason,
            latency_ms=total_ms,
            cache_hit=False,
            api_error=record["api_error"],
            hit_429=hit_429,
        )

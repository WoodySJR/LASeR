"""
OpenAI-compatible LLM client wrapper for LASeR.

Reads credentials safely from explicit arguments or standard environment variables
(`OPENAI_API_KEY`, optional `OPENAI_BASE_URL`) without overwriting user environments,
initializes lazily, and handles transient API errors with exponential backoff.
"""

import os
import time
from typing import Any, Dict, List, Optional


_PLACEHOLDER_MARKERS = (
    "enter your api key",
    "enter the base url",
    "your_api_key",
    "your-api-key",
)


def _clean_credential(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    lower = stripped.lower()
    for marker in _PLACEHOLDER_MARKERS:
        if marker in lower:
            return None
    return stripped


class LLMClient(object):
    """Thin, resilient wrapper around the OpenAI Chat Completions client."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        max_retries: int = 3,
        retry_backoff: float = 1.5,
        timeout: float = 120.0,
    ) -> None:
        self.model = model
        self.api_key = _clean_credential(api_key) or _clean_credential(
            os.environ.get("OPENAI_API_KEY")
        )
        self.base_url = _clean_credential(base_url) or _clean_credential(
            os.environ.get("OPENAI_BASE_URL")
        )
        self.max_retries = max(1, int(max_retries))
        self.retry_backoff = float(retry_backoff)
        self.timeout = float(timeout)
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client

        if not self.api_key:
            raise RuntimeError(
                "Missing OpenAI API key. Please export OPENAI_API_KEY (and optionally "
                "OPENAI_BASE_URL for OpenAI-compatible endpoints) or pass --api-key."
            )

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "The `openai` Python package (>=1.0.0) is required. "
                "Install it via `pip install openai`."
            ) from exc

        kwargs: Dict[str, Any] = {
            "api_key": self.api_key,
            "timeout": self.timeout,
        }
        if self.base_url:
            kwargs["base_url"] = self.base_url
        self._client = OpenAI(**kwargs)
        return self._client

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 1024,
        top_p: Optional[float] = 0.8,
        presence_penalty: Optional[float] = 1.1,
    ) -> str:
        """
        Execute a chat completion call with transient-error retries.

        Automatically falls back to omitting `presence_penalty` / `top_p` if an
        OpenAI-compatible local/proxy server does not support penalty parameters.
        """
        client = self._get_client()

        req_kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
        }
        if top_p is not None:
            req_kwargs["top_p"] = float(top_p)
        if presence_penalty is not None:
            req_kwargs["presence_penalty"] = float(presence_penalty)

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                response = client.chat.completions.create(**req_kwargs)
                content = response.choices[0].message.content
                return content or ""
            except Exception as exc:
                last_err = exc
                err_msg = str(exc).lower()
                # Graceful fallback for OpenAI-compatible endpoints that reject presence_penalty
                if "presence_penalty" in req_kwargs and "presence_penalty" in err_msg:
                    req_kwargs.pop("presence_penalty", None)
                    continue
                if attempt + 1 < self.max_retries:
                    sleep_s = self.retry_backoff * (2 ** attempt)
                    time.sleep(sleep_s)

        raise RuntimeError(
            "LLM chat completion failed after {} attempts: {}".format(
                self.max_retries, last_err
            )
        )

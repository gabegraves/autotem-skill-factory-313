"""Portable Harbor 0.28 Terminus-2 adapter for local $0 Codex OAuth / vLLM proxies."""
from __future__ import annotations

from harbor.agents.terminus_2.terminus_2 import Terminus2
from litellm.exceptions import BadRequestError
from tenacity import retry_if_not_exception_type


def _without_refusals(method):
    """Stop Harbor Tenacity retries on final HTTP 400 proxy refusals."""
    retry = method.retry.retry & retry_if_not_exception_type(BadRequestError)
    return method.retry_with(retry=retry).__get__(method.__self__)


class CodexTerminus(Terminus2):
    """Terminus-2 configured for local loopback Codex OAuth / OpenAI-compatible proxies."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._llm_call_kwargs.setdefault("timeout", 1800)
        self._llm.call = _without_refusals(self._llm.call)
        self._query_llm = _without_refusals(self._query_llm)

"""Abstract BaseLLMClient protocol for provider-agnostic structured & text generation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class BaseLLMClient(ABC):
    """Provider-agnostic interface for structured JSON and plain-text LLM calls."""

    @abstractmethod
    def complete_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        metadata: dict[str, Any] | None = None,
    ) -> T:
        """Invoke LLM and parse/validate output into response_model."""

    @abstractmethod
    def complete_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Invoke LLM and return plain text."""

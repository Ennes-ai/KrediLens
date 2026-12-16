"""Portlar: ajanın dış dünyadan beklediği arayüzler (Ports & Adapters).

`Protocol` = yapısal tip (structural typing / duck typing): bir sınıf bu metotlara
sahipse kalıtım olmadan da bu portu "takılabilir" sayılır.

Mesaj biçimi (sağlayıcıdan bağımsız; adaptör kendi API'sine çevirir):
    {"role": "system" | "user", "content": str}
    {"role": "assistant", "content": str | None, "tool_calls": [{"name": str, "args": dict}]}
    {"role": "tool", "name": str, "content": dict}
"""

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from kredilens.domain import Chunk


@dataclass
class ToolCall:
    """LLM'in çağırmak istediği araç."""

    name: str
    args: dict
    signature: str | None = None  # Gemini 3 "thought signature" (base64); aynen geri gönderilir


@dataclass
class LLMResponse:
    """LLM'in bir turdaki cevabı: ya metin ya araç çağrıları."""

    text: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    source: str = "gemini"  # cevabı hangi adaptör üretti: "gemini" | "offline"


class LLMUnavailable(Exception):  # noqa: N818 - mimari dokümanındaki adı koruyoruz
    """LLM'e ulaşılamadı. Adaptörler tüm dış hataları buna çevirir."""


@runtime_checkable
class LLMClient(Protocol):
    """Dil modeli portu."""

    def generate(self, messages: list[dict], tools: list[dict]) -> LLMResponse:
        """Mesajlara ve araç tanımlarına göre bir cevap üretir."""
        ...


@runtime_checkable
class Retriever(Protocol):
    """Bilgi tabanı arama portu."""

    def search(self, query: str, k: int = 3) -> list[Chunk]:
        """Sorguya en yakın en fazla k parçayı döndürür."""
        ...

"""Test dublörleri (test doubles): internete ve Gemini'ye gitmeden ajanı test etmek için.

FakeClient, LLMClient portuna takılan senaryolu bir sahte LLM'dir: önceden yazılmış
cevapları sırayla döndürür ve kendisine gönderilen her şeyi kaydeder. Böylece
"ajan araç çağrısını işledi mi, düzeltme turu oldu mu?" sorularını kesin cevaplarız.
"""

from kredilens.agent.ports import LLMResponse, ToolCall
from kredilens.domain import Chunk


class FakeClient:
    """Senaryolu sahte LLM."""

    def __init__(self, script: list[LLMResponse]) -> None:
        self.script = list(script)
        self.calls: list[dict] = []

    def generate(self, messages: list[dict], tools: list[dict]) -> LLMResponse:
        self.calls.append({"messages": [dict(m) for m in messages], "tools": tools})
        if not self.script:
            raise AssertionError("FakeClient: senaryodaki cevaplar bitti")
        return self.script.pop(0)


class FakeRetriever:
    """Hep aynı parçaları döndüren sahte arama."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.queries: list[str] = []

    def search(self, query: str, k: int = 3) -> list[Chunk]:
        self.queries.append(query)
        return self.chunks[:k]


def tool(name: str, **args) -> LLMResponse:
    """Kısayol: tek araç çağrısı yapan LLM cevabı."""
    return LLMResponse(text=None, tool_calls=[ToolCall(name=name, args=args)])


def say(text: str) -> LLMResponse:
    """Kısayol: metin cevabı."""
    return LLMResponse(text=text)

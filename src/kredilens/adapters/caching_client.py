"""CachingClient: aynı isteğe aynı cevabı diskten verir (Decorator kalıbı).

İçteki istemciyi sarar ve aynı arayüzü sunar; ajan farkı bilmez. Önce önbelleğe
bakılır, yoksa içteki istemci çağrılır ve cevap yazılır. Hata önbelleğe yazılmaz.
Faydası: demo ve değerlendirme tekrarlarında kota harcanmaz, cevaplar tekrarlanabilir.
"""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from kredilens.agent.ports import LLMClient, LLMResponse, ToolCall


class CachingClient:
    """Disk önbellekli LLM istemcisi."""

    def __init__(self, inner: LLMClient, cache_dir: Path, namespace: str) -> None:
        """Args: inner: sarılan istemci; cache_dir: klasör; namespace: model adı (anahtarda)."""
        self.inner = inner
        self.cache_dir = cache_dir
        self.namespace = namespace

    def generate(self, messages: list[dict], tools: list[dict]) -> LLMResponse:
        """Önbellekte varsa oradan, yoksa içteki istemciden."""
        path = self.cache_dir / f"{self._key(messages, tools)}.json"
        if path.exists():
            return _load(path)
        response = self.inner.generate(messages, tools)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(response), ensure_ascii=False), encoding="utf-8")
        return response

    def _key(self, messages: list[dict], tools: list[dict]) -> str:
        payload = json.dumps(
            {"model": self.namespace, "messages": messages, "tools": tools},
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _load(path: Path) -> LLMResponse:
    data = json.loads(path.read_text(encoding="utf-8"))
    calls = [ToolCall(**c) for c in data.pop("tool_calls")]
    return LLMResponse(tool_calls=calls, **data)

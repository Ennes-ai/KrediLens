"""FallbackClient: istemcileri sırayla dener (Chain of Responsibility).

Yalnız `LLMUnavailable` bir sonrakine geçmek için sebeptir. Başka bir hata
bizim kodumuzdaki bir bugdır; saklanmaz, patlar ve görünür.
"""

import logging

from kredilens.agent.ports import LLMClient, LLMResponse, LLMUnavailable

log = logging.getLogger(__name__)


class FallbackClient:
    """[Gemini, Offline] gibi bir listeyi sırayla dener."""

    def __init__(self, clients: list[LLMClient]) -> None:
        """Args: clients: öncelik sırasıyla istemciler."""
        self.clients = clients
        self.last_used: LLMClient | None = None

    def generate(self, messages: list[dict], tools: list[dict]) -> LLMResponse:
        """İlk çalışan istemcinin cevabını döndürür."""
        for client in self.clients:
            try:
                response = client.generate(messages, tools)
            except LLMUnavailable as exc:
                log.warning(
                    "%s kullanılamıyor (%s); sıradakine geçiliyor", type(client).__name__, exc
                )
                continue
            self.last_used = client
            return response
        raise LLMUnavailable("Hiçbir LLM istemcisi cevap vermedi")

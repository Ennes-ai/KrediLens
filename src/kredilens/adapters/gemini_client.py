"""GeminiClient: gerçek Gemini API'si (google-genai) için adaptör.

Görevleri:
1. Çeviri: bizim sağlayıcıdan bağımsız mesaj biçimimiz ↔ Gemini'nin Content/Part tipleri.
2. Retry: geçici hatalarda (5xx, zaman aşımı) 1, 2, 4 sn bekleyip tekrar dene
   (üstel geri çekilme / exponential backoff). 429 (kota) tekrar denenmez: ücretsiz
   kota dakikalıktır ve ~40 sn sonra açılır; beklemek yerine hemen B planına geçilir.
3. Hata çevirisi: Google'ın hataları porttan içeri sızmaz, hepsi `LLMUnavailable` olur.
"""

import base64
import logging
import time
from collections.abc import Callable
from typing import Any

import httpx2
from google import genai
from google.genai import errors, types

from kredilens import config
from kredilens.agent.ports import LLMResponse, LLMUnavailable, ToolCall

log = logging.getLogger(__name__)
SOURCE = "gemini"
# Modelin üretmediği (ör. OfflineClient'ın) araç çağrıları için Google'ın belgelediği
# "doğrulamayı atla" imzası; yoksa Gemini 3 imzasız çağrıyı 400 ile reddeder.
SKIP_SIGNATURE = b"skip_thought_signature_validator"


class GeminiClient:
    """Gemini'ye istek atan `LLMClient`."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        sdk: Any = None,
        retry_delays: tuple[float, ...] = config.RETRY_DELAYS,
        timeout_s: float = config.LLM_TIMEOUT_S,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Gemini istemcisini kurar.

        Args:
        model: Model adı (ör. gemini-3.5-flash).
        api_key: Anahtar; `sdk` verilmezse gerekir.
        sdk: Hazır bir `genai.Client` (testte sahtesi verilir).
        retry_delays: Tekrar denemeler arası bekleme süreleri (sn).
        timeout_s: Tek isteğin zaman aşımı (sn).
        sleep: Bekleme fonksiyonu (testte beklememek için değiştirilir).
        """
        self.model = model
        self.sdk = sdk or genai.Client(api_key=api_key)
        self.retry_delays = retry_delays
        self.timeout_ms = int(timeout_s * 1000)
        self.sleep = sleep

    def generate(self, messages: list[dict], tools: list[dict]) -> LLMResponse:
        """Mesajları Gemini'ye gönderir; geçici hatalarda tekrar dener."""
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        contents = [_to_content(m) for m in messages if m["role"] != "system"]
        cfg = types.GenerateContentConfig(
            system_instruction=system or None,
            temperature=0,
            tools=[types.Tool(function_declarations=[_declaration(t) for t in tools])]
            if tools
            else None,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            # SDK'nın kendi gizli retry'ı kapalı: tek retry merdiveni bizimki olsun (1-2-4 sn).
            http_options=types.HttpOptions(
                timeout=self.timeout_ms, retry_options=types.HttpRetryOptions(attempts=1)
            ),
        )
        delays = list(self.retry_delays)
        while True:
            try:
                raw = self.sdk.models.generate_content(
                    model=self.model, contents=contents, config=cfg
                )
            except errors.APIError as exc:
                transient = isinstance(exc, errors.ServerError)
                if not transient or not delays:
                    raise LLMUnavailable(f"Gemini hatası {exc.code}: {exc.message}") from exc
                log.warning("Gemini %s; %s sn sonra tekrar denenecek", exc.code, delays[0])
            except httpx2.TransportError as exc:  # zaman aşımı, bağlantı kopması
                if not delays:
                    raise LLMUnavailable(f"Gemini'ye ulaşılamadı: {exc!r}") from exc
                log.warning("Gemini bağlantı hatası; %s sn sonra tekrar", delays[0])
            else:
                return _from_response(raw)
            self.sleep(delays.pop(0))


def _declaration(tool: dict) -> types.FunctionDeclaration:
    return types.FunctionDeclaration(
        name=tool["name"],
        description=tool["description"],
        parameters_json_schema=tool["parameters"],
    )


def _to_content(message: dict) -> types.Content:
    """Bizim mesaj biçimimizden Gemini Content'ine."""
    role = message["role"]
    if role == "user":
        return types.Content(role="user", parts=[types.Part.from_text(text=message["content"])])
    if role == "tool":
        part = types.Part.from_function_response(name=message["name"], response=message["content"])
        return types.Content(role="user", parts=[part])
    parts = [types.Part.from_text(text=message["content"])] if message.get("content") else []
    for call in message.get("tool_calls", []):
        signature = base64.b64decode(call["signature"]) if call.get("signature") else SKIP_SIGNATURE
        parts.append(
            types.Part(
                function_call=types.FunctionCall(name=call["name"], args=call["args"]),
                thought_signature=signature,
            )
        )
    return types.Content(role="model", parts=parts)


def _from_response(raw: types.GenerateContentResponse) -> LLMResponse:
    """Gemini cevabından bizim LLMResponse'umuza."""
    if not raw.candidates or not raw.candidates[0].content or not raw.candidates[0].content.parts:
        return LLMResponse(text="", source=SOURCE)
    texts, calls = [], []
    for part in raw.candidates[0].content.parts:
        if part.function_call:
            sig = (
                base64.b64encode(part.thought_signature).decode()
                if part.thought_signature
                else None
            )
            calls.append(
                ToolCall(part.function_call.name, dict(part.function_call.args or {}), sig)
            )
        elif part.text and not part.thought:
            texts.append(part.text)
    return LLMResponse(text="".join(texts) if not calls else None, tool_calls=calls, source=SOURCE)

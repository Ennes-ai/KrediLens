"""E7: GeminiClient testleri: sahte SDK istemcisiyle (internetsiz)."""

import base64

import httpx2
import pytest
from google.genai import errors, types

from kredilens.adapters.gemini_client import GeminiClient
from kredilens.agent.ports import LLMClient, LLMUnavailable

SIG = b"\x01\x02imza"
MSGS = [
    {"role": "system", "content": "kurallar"},
    {"role": "user", "content": "Neden riskliyim?"},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"name": "get_risk_score", "args": {}, "signature": base64.b64encode(SIG).decode()}
        ],
    },
    {"role": "tool", "name": "get_risk_score", "content": {"risk_percent": 56.1}},
]
TOOLS = [
    {
        "name": "get_risk_score",
        "description": "risk",
        "parameters": {"type": "object", "properties": {}},
    }
]


def text_response(text: str) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(role="model", parts=[types.Part.from_text(text=text)])
            )
        ]
    )


def call_response(name: str, args: dict) -> types.GenerateContentResponse:
    part = types.Part(function_call=types.FunctionCall(name=name, args=args), thought_signature=SIG)
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=[part]))]
    )


class StubModels:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.requests = []

    def generate_content(self, *, model, contents, config):
        self.requests.append({"model": model, "contents": contents, "config": config})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class StubSdk:
    def __init__(self, outcomes):
        self.models = StubModels(outcomes)


def make(outcomes):
    sleeps = []
    sdk = StubSdk(outcomes)
    client = GeminiClient(model="gemini-test", sdk=sdk, sleep=sleeps.append)
    return client, sdk.models, sleeps


def server_error(code=503):
    return errors.ServerError(
        code, {"error": {"code": code, "message": "meşgul", "status": "UNAVAILABLE"}}
    )


def client_error(code):
    return errors.ClientError(code, {"error": {"code": code, "message": "hata", "status": "X"}})


def test_satisfies_port():
    assert isinstance(make([])[0], LLMClient)


def test_converts_messages_and_config():
    client, models, _ = make([text_response("Riskin %56,1.")])
    assert client.generate(MSGS, TOOLS).text == "Riskin %56,1."
    req = models.requests[0]
    assert req["model"] == "gemini-test"
    cfg = req["config"]
    assert cfg.system_instruction == "kurallar"
    assert cfg.temperature == 0
    assert cfg.automatic_function_calling.disable is True
    assert cfg.tools[0].function_declarations[0].name == "get_risk_score"
    roles = [c.role for c in req["contents"]]
    assert roles == ["user", "model", "user"]
    call_part = req["contents"][1].parts[0]
    assert call_part.function_call.name == "get_risk_score"
    assert call_part.thought_signature == SIG  # imza geri gönderildi
    assert req["contents"][2].parts[0].function_response.response == {"risk_percent": 56.1}


def test_parses_function_call_with_signature():
    client, _, _ = make([call_response("compute_changes", {"fixed_fields": ["person_income"]})])
    resp = client.generate(MSGS[:2], TOOLS)
    assert resp.text is None and resp.source == "gemini"
    call = resp.tool_calls[0]
    assert (call.name, call.args) == ("compute_changes", {"fixed_fields": ["person_income"]})
    assert base64.b64decode(call.signature) == SIG


def test_no_tools_means_no_tool_config():
    client, models, _ = make([text_response("tamam")])
    client.generate(MSGS[:2], [])
    assert not models.requests[0]["config"].tools


def test_retries_transient_errors_with_backoff():
    client, models, sleeps = make([server_error(503), server_error(504), text_response("ok")])
    assert client.generate(MSGS[:2], TOOLS).text == "ok"
    assert len(models.requests) == 3
    assert sleeps == [1, 2]


def test_retries_timeouts():
    client, _, sleeps = make([httpx2.ReadTimeout("yavaş"), text_response("ok")])
    assert client.generate(MSGS[:2], TOOLS).text == "ok"
    assert sleeps == [1]


def test_gives_up_after_all_delays():
    client, models, sleeps = make([server_error()] * 4)
    with pytest.raises(LLMUnavailable):
        client.generate(MSGS[:2], TOOLS)
    assert sleeps == [1, 2, 4]
    assert len(models.requests) == 4


@pytest.mark.parametrize("code", [400, 401, 403, 404, 429])
def test_permanent_errors_fail_fast_as_unavailable(code):
    client, models, sleeps = make([client_error(code)])
    with pytest.raises(LLMUnavailable, match=str(code)):
        client.generate(MSGS[:2], TOOLS)
    assert sleeps == [] and len(models.requests) == 1


def test_empty_candidates_give_empty_text():
    client, _, _ = make([types.GenerateContentResponse(candidates=[])])
    assert client.generate(MSGS[:2], TOOLS).text == ""


def test_sdk_internal_retry_is_disabled():
    client, models, _ = make([text_response("ok")])
    client.generate(MSGS[:2], TOOLS)
    assert models.requests[0]["config"].http_options.retry_options.attempts == 1


def test_unsigned_tool_call_gets_skip_signature():
    """Offline'ın ürettiği (imzasız) çağrı Gemini'ye giderse 400 verir; atlama imzası konur."""
    client, models, _ = make([text_response("ok")])
    unsigned = [
        *MSGS[:2],
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"name": "get_risk_score", "args": {}, "signature": None}],
        },
        MSGS[3],
    ]
    client.generate(unsigned, TOOLS)
    part = models.requests[0]["contents"][1].parts[0]
    assert part.thought_signature == b"skip_thought_signature_validator"

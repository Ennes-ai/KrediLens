"""Ajan döngüsü (ReAct: düşün → araç çağır → sonucu gör → cevapla).

Ajan LLM'in hangisi olduğunu bilmez; `LLMClient` portuna takılan her şeyle çalışır
(Gemini, Offline, testte FakeClient). Fişi `bootstrap.py` takar.
"""

from kredilens import config
from kredilens.agent.ports import LLMClient
from kredilens.agent.prompts import REPAIR_PROMPT, build_system_prompt
from kredilens.agent.templates import render_answer
from kredilens.agent.tools import Toolbox
from kredilens.agent.validator import validate
from kredilens.domain import AgentReply

HUMAN_CHECK = "⚠️ Bu cevap otomatik doğrulamadan geçemedi; insan kontrolü önerilir."


class Agent:
    """Kullanıcı sorusunu araçlar ve LLM ile doğrulanmış bir cevaba çevirir."""

    def __init__(self, toolbox: Toolbox, llm: LLMClient) -> None:
        """Args: toolbox: başvuruya bağlı araçlar; llm: dil modeli portu."""
        self.toolbox = toolbox
        self.llm = llm

    def ask(self, message: str, history: list[dict] | None = None) -> AgentReply:
        """Bir soruyu cevaplar.

        Döngü: LLM araç isterse çalıştır ve sonucu geri ver (en fazla MAX_TOOL_CALLS);
        metin verirse doğrula. Reddedilirse bir kez düzelttir; yine olmazsa şablon.
        """
        messages: list[dict] = [
            {"role": "system", "content": build_system_prompt(self.toolbox.applicant)},
            *(history or [])[-config.HISTORY_TURNS :],
            {"role": "user", "content": message},
        ]
        trace: list[dict] = []
        repaired = False

        while True:
            budget = config.MAX_TOOL_CALLS - len(trace)
            # Araç hakkı bittiyse araç listesi boş gönderilir: LLM metinle cevaplamak zorunda.
            response = self.llm.generate(messages, self.toolbox.declarations() if budget else [])

            if response.tool_calls:
                if not budget:
                    return self._template(trace)
                calls = response.tool_calls[:budget]
                messages.append(
                    {
                        "role": "assistant",
                        "content": response.text,
                        "tool_calls": [
                            {"name": c.name, "args": c.args, "signature": c.signature}
                            for c in calls
                        ],
                    }
                )
                for call in calls:
                    result = self.toolbox.call(call.name, call.args)
                    trace.append({"tool": call.name, "args": call.args, "result": result})
                    messages.append({"role": "tool", "name": call.name, "content": result})
                continue

            text = (response.text or "").strip()
            outputs = [step["result"] for step in trace] + [self.toolbox.context()]
            ok, issues = validate(text, outputs, message) if text else (False, ["Boş cevap."])
            if ok:
                mode = "offline" if response.source == "offline" else "gemini"
                return AgentReply(text=text, trace=trace, verified=True, mode=mode)
            if repaired:
                return self._template(trace)
            repaired = True
            messages.append({"role": "assistant", "content": text})
            messages.append(
                {
                    "role": "user",
                    "content": REPAIR_PROMPT.format(issues="\n".join(f"- {i}" for i in issues)),
                }
            )

    def _template(self, trace: list[dict]) -> AgentReply:
        text = f"{render_answer(trace)}\n\n{HUMAN_CHECK}"
        return AgentReply(text=text, trace=trace, verified=False, mode="template")

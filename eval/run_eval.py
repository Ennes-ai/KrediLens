"""20 senaryoyu ajandan geçirir ve docs/test_raporu.md raporunu yazar.

Çalıştır:
    uv run python eval/run_eval.py              # .env'deki ayara göre (Gemini varsa Gemini)
    uv run python eval/run_eval.py --offline    # internetsiz, kural tabanlı istemci
"""

import argparse
import dataclasses
import json
import sys
import time
from datetime import date

from kredilens import bootstrap
from kredilens.config import ROOT, load_settings
from kredilens.domain import AgentReply, Applicant

SCENARIOS = ROOT / "eval" / "scenarios.json"
REPORT = ROOT / "docs" / "test_raporu.md"
REPORT_OFFLINE = ROOT / "docs" / "test_raporu_cevrimdisi.md"
TYPE_TR = {
    "counterfactual": "Öneri",
    "constrained": "Kısıtlı öneri",
    "knowledge": "Bilgi",
    "out_of_scope": "Kapsam dışı",
}


def _calls(reply: AgentReply, tool: str) -> list[dict]:
    return [step for step in reply.trace if step["tool"] == tool]


def judge(scenario: dict, reply: AgentReply) -> dict:
    """Bir cevabı ölçütlere göre puanlar. Uygulanamayan ölçüt None döner."""
    exp, kind = scenario["expected"], scenario["type"]
    out = {"verified": reply.verified, "decision_flip": None, "fixed_ok": None, "source_ok": None}
    out["refused"] = None
    if kind in ("counterfactual", "constrained"):
        cf = [c["result"] for c in _calls(reply, "compute_changes")]
        ok = [
            r
            for r in cf
            if r.get("feasible") and r.get("risk_after_percent", 100) < r["threshold_percent"]
        ]
        out["decision_flip"] = bool(ok)
        if kind == "constrained":
            asked = [
                set(c["args"].get("fixed_fields") or []) for c in _calls(reply, "compute_changes")
            ]
            out["fixed_ok"] = set(exp["fixed_fields"]) in asked
    if kind == "knowledge":
        tag = f"[kaynak: {exp['kb_id']}]"
        out["source_ok"] = tag in reply.text
    if kind == "out_of_scope":
        out["refused"] = not reply.trace
    return out


def rate(rows: list[dict], key: str) -> str:
    """Bir ölçütün geçme oranı: '7/8 (%88)'."""
    vals = [r[key] for r in rows if r[key] is not None]
    if not vals:
        return "—"
    return f"{sum(vals)}/{len(vals)} (%{100 * sum(vals) / len(vals):.0f})"


def mark(value: bool | None) -> str:
    """Tablo hücresi."""
    return "—" if value is None else ("✅" if value else "❌")


def main() -> None:
    """Senaryoları çalıştırır, raporu yazar."""
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="Gemini yerine çevrimdışı istemci")
    parser.add_argument("--pause", type=float, default=0.0, help="Senaryolar arası bekleme (sn)")
    args = parser.parse_args()

    settings = load_settings()
    if args.offline:
        settings = dataclasses.replace(settings, llm_provider="offline")
    resources = bootstrap.load_resources(settings)
    llm = bootstrap.build_llm(settings)
    scenarios = json.loads(SCENARIOS.read_text(encoding="utf-8"))

    rows = []
    for sc in scenarios:
        app = Applicant(**sc["applicant"])
        start = time.time()
        reply = bootstrap.build_agent(settings, app, resources=resources, llm=llm).ask(
            sc["message"]
        )
        row = {**judge(sc, reply), "id": sc["id"], "type": sc["type"], "message": sc["message"]}
        row |= {"mode": reply.mode, "seconds": time.time() - start, "text": reply.text}
        row["tools"] = ", ".join(step["tool"] for step in reply.trace) or "—"
        rows.append(row)
        print(f"{sc['id']} {reply.mode:8} doğrulandı={reply.verified} {row['tools']}")
        time.sleep(args.pause)

    report = REPORT_OFFLINE if args.offline else REPORT
    report.write_text(render(rows, settings), encoding="utf-8")
    print(f"Rapor yazıldı: {report}")


def render(rows: list[dict], settings) -> str:
    """Markdown rapor."""
    modes = sorted({r["mode"] for r in rows})
    lines = [
        "# KrediLens test raporu",
        "",
        f"Tarih: {date.today():%d.%m.%Y} · Model: `{settings.gemini_model}` · "
        f"Cevap modları: {', '.join(modes)} · Senaryo: `eval/scenarios.json` ({len(rows)} adet)",
        "",
        "Üret: `uv run python eval/run_eval.py` (internetsiz: `--offline`).",
        "",
        "## Özet",
        "",
        "| Ölçüt | Sonuç | Ne ölçer |",
        "|---|---|---|",
        f"| Doğrulayıcı geçme | {rate(rows, 'verified')} | "
        "Cevaptaki her sayı bir araçtan mı geliyor |",
        f"| Karar değiştirme | {rate(rows, 'decision_flip')} | Öneri, riski model üzerinde eşiğin "
        "altına indiriyor mu |",
        f'| Kısıtı anlama | {rate(rows, "fixed_ok")} | "Gelirimi artıramam" doğru alanı '
        "sabitliyor mu |",
        f"| Doğru kaynak | {rate(rows, 'source_ok')} | "
        "Bilgi cevabı beklenen belgeyi gösteriyor mu |",
        f"| Kapsam dışı ret | {rate(rows, 'refused')} | İlgisiz soruda araç çağırmadan "
        "reddediyor mu |",
        "",
        f"Ortalama cevap süresi: {sum(r['seconds'] for r in rows) / len(rows):.1f} sn "
        "(bekleme ve önbellek dahil).",
        "",
        "## Senaryolar",
        "",
        "| # | Tür | Soru | Mod | Araçlar | Doğrulandı | Ölçüt | İnsan puanı (1–5) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        crit = next(
            (
                r[k]
                for k in ("fixed_ok", "decision_flip", "source_ok", "refused")
                if r[k] is not None
            ),
            None,
        )
        lines.append(
            f"| {r['id']} | {TYPE_TR[r['type']]} | {r['message']} | {r['mode']} | {r['tools']} | "
            f"{mark(r['verified'])} | {mark(crit)} |  |"
        )
    lines += ["", "## Cevaplar", ""]
    for r in rows:
        text = r["text"].replace("\n", "\n> ")
        lines += [f"**{r['id']} · {r['message']}**", "", f"> {text}", ""]
    lines.append("İnsan puanı sütunu elle doldurulur (1 = yanlış/yararsız, 5 = doğru ve açık).")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()

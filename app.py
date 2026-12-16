"""KrediLens arayüzü (Streamlit). Çalıştırmak için: uv run streamlit run app.py.

Streamlit her tıklamada bu betiği baştan çalıştırır; model ve bilgi tabanı
@st.cache_resource ile bir kez yüklenir.
"""

import dataclasses

import pandas as pd
import streamlit as st

from kredilens import bootstrap, plots
from kredilens.adapters.offline_client import OfflineClient
from kredilens.config import load_settings
from kredilens.core.counterfactual import ACTIONABLE, counterfactual
from kredilens.domain import Applicant, CFResult

DISCLAIMER = "AI üretimidir, banka kararı değildir."
HOME = {"RENT": "Kirada", "OWN": "Ev sahibi", "MORTGAGE": "Konut kredili", "OTHER": "Diğer"}
INTENT = {
    "PERSONAL": "Kişisel",
    "EDUCATION": "Eğitim",
    "MEDICAL": "Sağlık",
    "VENTURE": "Girişim",
    "DEBTCONSOLIDATION": "Borç birleştirme",
    "HOMEIMPROVEMENT": "Ev tadilatı",
}
EXAMPLES = [
    "Neden riskliyim?",
    "Gelirimi artıramam, ne yapabilirim?",
    "Kredi tutarını 8000 yaparsam ne olur?",
    "Borç gelir oranı nedir?",
]

st.set_page_config(page_title="KrediLens", page_icon="🔍", layout="wide")


@st.cache_resource
def get_settings():
    """Ayarlar (.env + ortam)."""
    return load_settings()


@st.cache_resource
def get_resources():
    """Model paketi ve bilgi tabanı araması: uygulama ömrü boyunca bir kez."""
    return bootstrap.load_resources(get_settings())


@st.cache_resource
def get_llm():
    """LLM zinciri (Gemini → önbellek → çevrimdışı)."""
    return bootstrap.build_llm(get_settings())


def applicant_form() -> Applicant:
    """Kenar çubuğundaki başvuru formu."""
    sb = st.sidebar
    sb.header("📝 Başvuru bilgileri")
    age = sb.number_input("Yaş", 18, 100, 23)
    income = sb.number_input("Yıllık gelir ($)", 1000, 2_000_000, 30_000, step=1000)
    home = sb.selectbox("Ev durumu", list(HOME), format_func=HOME.get)
    emp = sb.number_input("Çalışma süresi (yıl)", 0.0, 60.0, 1.0, step=0.5)
    intent = sb.selectbox("Kredi amacı", list(INTENT), format_func=INTENT.get)
    amount = sb.number_input("Kredi tutarı ($)", 500, 100_000, 12_000, step=500)
    default = sb.radio(
        "Geçmişte temerrüt kaydı", ["N", "Y"], format_func={"N": "Yok", "Y": "Var"}.get
    )
    hist = sb.number_input("Kredi geçmişi (yıl)", 0, 60, 2)
    sb.caption("Veri seti ABD kaynaklıdır; tutarlar dolardır.")
    return Applicant(
        person_age=int(age),
        person_income=float(income),
        person_home_ownership=home,
        person_emp_length=float(emp),
        loan_intent=intent,
        loan_amnt=float(amount),
        cb_person_default_on_file=default,
        cb_person_cred_hist_length=int(hist),
    )


def fmt(value: float, unit: str) -> str:
    """Türkçe sayı biçimi: 12.000$ / 1,5 yıl."""
    text = f"{value:,.0f}" if unit == "$" else f"{value:,.1f}".rstrip("0").rstrip(",.")
    text = text.replace(",", "X").replace(".", ",").replace("X", ".")
    return f"{text}$" if unit == "$" else f"{text} {unit}"


def pct(p: float) -> str:
    """Olasılığı Türkçe yüzdeye çevirir: 0.561 → %56,1."""
    return f"%{p * 100:.1f}".replace(".", ",")


def points(delta: float) -> str:
    """Olasılık farkını puan olarak yazar: -0.192 → -19,2 puan."""
    return f"{delta * 100:+.1f} puan".replace(".", ",")


def changes_table(cf: CFResult) -> pd.DataFrame:
    """Önerilen değişiklikler tablosu."""
    return pd.DataFrame(
        [
            {
                "Alan": c["label"],
                "Şu an": fmt(c["from"], c["unit"]),
                "Öneri": fmt(c["to"], c["unit"]),
            }
            for c in cf.changes
        ]
    )


def analysis_tab(app: Applicant) -> None:
    """Risk, etkenler, en küçük değişiklik ve 'ya şöyle olursa' senaryosu."""
    bundle = get_resources().bundle
    risk = bundle.score(app)
    left, right = st.columns([1, 1])
    with left:
        st.plotly_chart(
            plots.risk_gauge(risk.probability, risk.threshold), use_container_width=True
        )
        if risk.is_risky:
            st.error(f"Model bu başvuruyu **riskli** görüyor ({pct(risk.probability)}).")
        else:
            st.success(f"Risk eşiğin altında ({pct(risk.probability)}).")
    with right:
        st.plotly_chart(plots.factor_bars(bundle, app), use_container_width=True)

    st.subheader("🎯 Ne yapabilirim? (en küçük değişiklik)")
    labels = {field: spec[2] for field, spec in ACTIONABLE.items()}
    fixed = st.multiselect(
        "Değiştiremeyeceğim alanlar",
        list(labels),
        format_func=labels.get,
        placeholder="Hepsi değiştirilebilir",
        help="Ör. gelirini artıramıyorsan 'Yıllık gelir'i seç; öneri diğer alanlardan gelir.",
    )
    cf = counterfactual(bundle, app, fixed=fixed)
    if not cf.needed:
        st.info("Risk zaten eşiğin altında; değişiklik gerekmiyor.")
    elif not cf.feasible:
        st.warning(
            "Bu kısıtlarla riski eşiğin altına indirmek mümkün olmadı. "
            "Bir alanın kilidini açmayı dene."
        )
    else:
        c1, c2 = st.columns([1, 1])
        c1.dataframe(changes_table(cf), hide_index=True, use_container_width=True)
        c2.metric(
            "Öneriden sonra risk",
            pct(cf.p_after),
            points(cf.p_after - cf.p_before),
            delta_color="inverse",
        )
        c2.caption("Lagrange/KKT ile bulunan, eşiğe giden en kısa yol; model ile doğrulandı.")
    st.plotly_chart(
        plots.decision_plane(bundle, app, cf if cf.feasible else None), use_container_width=True
    )

    st.subheader("🧪 Ya şöyle olursa?")
    s1, s2, s3 = st.columns(3)
    new_amount = s1.slider(
        "Kredi tutarı ($)", 500, int(max(app.loan_amnt * 2, 1000)), int(app.loan_amnt), 500
    )
    new_income = s2.slider(
        "Yıllık gelir ($)",
        1000,
        int(max(app.person_income * 2, 2000)),
        int(app.person_income),
        1000,
    )
    new_emp = s3.slider("Çalışma süresi (yıl)", 0.0, 40.0, float(app.person_emp_length), 0.5)
    trial = dataclasses.replace(
        app, loan_amnt=float(new_amount), person_income=float(new_income), person_emp_length=new_emp
    )
    after = bundle.score(trial)
    st.metric(
        "Senaryodaki risk",
        pct(after.probability),
        points(after.probability - risk.probability),
        delta_color="inverse",
    )


def chat_tab(app: Applicant) -> None:
    """Gemini ajanıyla sohbet; her cevap doğrulanır. Soru kutusu üstte, mesajlar altta."""
    key = repr(app)
    if st.session_state.get("chat_for") != key:  # başvuru değişti → sohbet sıfırlanır
        st.session_state.chat_for, st.session_state.chat = key, []
    chat = st.session_state.chat

    st.caption("Örnek sorular:")
    clicked = None
    for row in (EXAMPLES[:2], EXAMPLES[2:]):
        for question, col in zip(row, st.columns(2), strict=True):
            if col.button(question, use_container_width=True):
                clicked = question
    question = st.chat_input("Başvurun hakkında bir soru sor...") or clicked
    if question:
        history = [{"role": m["role"], "content": m["content"]} for m in chat]
        with st.spinner("Düşünüyor, araçları çağırıyor..."):
            agent = bootstrap.build_agent(
                get_settings(), app, resources=get_resources(), llm=get_llm()
            )
            reply = agent.ask(question, history)
        chat += [
            {"role": "user", "content": question},
            {"role": "assistant", "content": reply.text, "reply": reply},
        ]
    for i in range(len(chat) - 2, -1, -2):  # en yeni soru-cevap çifti üstte
        render_message(chat[i])
        render_message(chat[i + 1])


def render_message(msg: dict) -> None:
    """Tek sohbet mesajı; AI cevabının altında uyarı, doğrulama rozeti ve araç izi."""
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"].replace("$", r"\$"))  # $ işareti LaTeX sanılmasın
        reply = msg.get("reply")
        if reply is None:
            return
        badges = {"gemini": "🤖 Gemini", "offline": "📴 Çevrimdışı mod", "template": "📄 Şablon"}
        check = "✅ sayılar doğrulandı" if reply.verified else "⚠️ insan kontrolü önerilir"
        st.caption(f"{badges.get(reply.mode, reply.mode)} · {check} · {DISCLAIMER}")
        if reply.trace:
            with st.expander(f"Araç izi ({len(reply.trace)} çağrı)"):
                for step in reply.trace:
                    st.markdown(f"**{step['tool']}** `{step['args']}`")
                    st.json(step["result"], expanded=False)


def model_tab() -> None:
    """Modelin nasıl eğitildiği ve ne kadar başarılı olduğu."""
    bundle = get_resources().bundle
    m = bundle.metrics
    c = st.columns(4)
    c[0].metric("AUC", f"{m['auc']:.3f}".replace(".", ","))
    c[1].metric("Doğruluk", pct(m["accuracy"]))
    c[2].metric("Yakalama (recall)", pct(m["recall"]))
    c[3].metric("Eşik τ", pct(bundle.tau))
    st.plotly_chart(
        plots.loss_curves(bundle.gd_history, bundle.newton_history), use_container_width=True
    )
    st.markdown(
        f"""
**Elle yazılmış lojistik regresyon** (numpy): risk = σ(wᵀx + b).
- Kayıp: log-loss + (λ/2)‖w‖², λ = {m.get("lambda", 0):g} (doğrulama kümesinde seçildi).
- Gradyan inişi {len(bundle.gd_history)} adım, Newton {len(bundle.newton_history)} adım;
  scikit-learn ile katsayı farkı {bundle.sk_coef_diff:.1e}.
- Eğitim {fmt(m.get("n_train", 0), "$")[:-1]} başvuru,
  test {fmt(m.get("n_test", 0), "$")[:-1]} başvuru.

| Model | Test AUC |
|---|---|
| **Lojistik regresyon (KrediLens)** | **{m["auc"]:.3f}** |
| Random Forest | {m.get("auc_random_forest", float("nan")):.3f} |
| HistGradientBoosting | {m.get("auc_hist_gb", float("nan")):.3f} |

Ağaç modelleri biraz daha isabetli; ama doğrusal modelin karar sınırı bir düzlem olduğu için
"en küçük değişiklik" Lagrange/KKT ile **kesin** hesaplanabiliyor.
KrediLens açıklanabilirliği seçti.
"""
    )


def main() -> None:
    """Sayfa düzeni."""
    st.title("🔍 KrediLens")
    st.caption("Kredi başvurusu öz-değerlendirme asistanı · MVP · " + DISCLAIMER)
    if isinstance(get_llm(), OfflineClient):
        st.info("📴 Çevrimdışı mod: Gemini anahtarı yok; cevaplar şablonla üretiliyor.")
    app = applicant_form()
    analysis, chat, model = st.tabs(["📊 Analiz", "💬 Sohbet", "🧠 Model"])
    with analysis:
        analysis_tab(app)
    with chat:
        chat_tab(app)
    with model:
        model_tab()


main()

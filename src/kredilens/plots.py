"""Arayüz grafikleri (plotly). Hesap yapmaz; modelin ve önerinin sonuçlarını çizer."""

import dataclasses
import math

import numpy as np
import plotly.graph_objects as go

from kredilens.agent.tools import FEATURE_LABELS
from kredilens.core.counterfactual import ACTIONABLE
from kredilens.core.model import RiskBundle, sigmoid
from kredilens.domain import Applicant, CFResult

RED, GREEN, GREY = "#d64545", "#2e9d5b", "#8a8f98"
X_FIELD, Y_FIELD = "loan_amnt", "person_income"


def risk_gauge(probability: float, threshold: float) -> go.Figure:
    """Risk göstergesi: ibre risk yüzdesi, çizgi eşik."""
    pct, tau = probability * 100, threshold * 100
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"prefix": "%", "valueformat": ".1f"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": RED if probability >= threshold else GREEN},
                "steps": [
                    {"range": [0, tau], "color": "#e8f5ec"},
                    {"range": [tau, 100], "color": "#fbe9e9"},
                ],
                "threshold": {"line": {"color": "black", "width": 3}, "value": tau},
            },
            title={"text": f"Tahmini temerrüt riski (eşik %{tau:.1f})".replace(".", ",")},
        )
    )
    fig.update_layout(separators=",.", height=260, margin={"t": 60, "b": 10, "l": 30, "r": 30})
    return fig


def factor_bars(bundle: RiskBundle, applicant: Applicant) -> go.Figure:
    """Her özelliğin logit'e katkısı wⱼ·xⱼ (sağa = riski artırır)."""
    contrib = bundle.model.w * bundle.features(applicant)
    order = np.argsort(contrib)
    names = [FEATURE_LABELS.get(bundle.fs.names[i], bundle.fs.names[i]) for i in order]
    values = [float(contrib[i]) for i in order]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=names,
            orientation="h",
            marker_color=[RED if v > 0 else GREEN for v in values],
        )
    )
    fig.update_layout(
        separators=",.",  # Türkçe: ondalık virgül, binlik nokta
        title="Riski artıran (kırmızı) ve azaltan (yeşil) etkenler",
        xaxis_title="Logit'e katkı (wⱼ·xⱼ)",
        height=420,
        margin={"t": 50, "b": 40, "l": 10, "r": 10},
    )
    return fig


def _grid_values(applicant: Applicant, field: str, n: int, cf: CFResult | None) -> np.ndarray:
    """Alanın mevcut değeri (ve öneri) etrafında logaritmik ızgara."""
    values = [float(getattr(applicant, field))]
    if cf is not None:
        values += [float(c["to"]) for c in cf.changes if c["field"] == field]
    lo, hi = min(values) / 3, max(values) * 2
    return np.geomspace(max(lo, 1.0), hi, n)


def decision_plane(
    bundle: RiskBundle, applicant: Applicant, cf: CFResult | None = None, n: int = 60
) -> go.Figure:
    """Tutar × gelir düzleminde risk haritası ve eşik çizgisi (karar sınırı).

    Diğer alanlar sabit tutulur. Logit doğrusal olduğu için eşik çizgisi bu
    eksenlerde (log ölçek) bir doğrudur; öneri o doğruya giden en kısa yoldur.
    """
    xs = _grid_values(applicant, X_FIELD, n, cf)
    ys = _grid_values(applicant, Y_FIELD, n, cf)
    base = bundle.features(applicant)
    ix = bundle.fs.index(ACTIONABLE[X_FIELD][0])
    iy = bundle.fs.index(ACTIONABLE[Y_FIELD][0])
    fx, fy = ACTIONABLE[X_FIELD][0], ACTIONABLE[Y_FIELD][0]
    zx = (np.log(xs) - bundle.fs.mean[fx]) / bundle.fs.std[fx]
    zy = (np.log(ys) - bundle.fs.mean[fy]) / bundle.fs.std[fy]
    w = bundle.model.w
    logit0 = float(base @ w + bundle.model.b) - w[ix] * base[ix] - w[iy] * base[iy]
    z = sigmoid(logit0 + w[ix] * zx[None, :] + w[iy] * zy[:, None]) * 100

    fig = go.Figure(
        go.Contour(
            x=xs,
            y=ys,
            z=z,
            colorscale=[[0, GREEN], [bundle.tau, "#f3e9b0"], [1, RED]],
            zmin=0,
            zmax=100,
            contours={"start": 0, "end": 100, "size": 10},
            colorbar={"title": "Risk %"},
            name="Risk",
        )
    )
    fig.add_trace(
        go.Contour(
            x=xs,
            y=ys,
            z=z,
            contours={
                "start": bundle.tau * 100,
                "end": bundle.tau * 100,
                "coloring": "none",
                "showlabels": False,
            },
            line={"color": "black", "width": 3, "dash": "dash"},
            showscale=False,
            name="Eşik",
        )
    )
    now = (float(applicant.loan_amnt), float(applicant.person_income))
    fig.add_trace(_point(now, "Şu an", "black", "circle"))
    if cf is not None and cf.changes:
        new = dataclasses.replace(applicant, **{c["field"]: c["to"] for c in cf.changes})
        target = (float(new.loan_amnt), float(new.person_income))
        fig.add_trace(_point(target, "Öneri", GREEN, "star"))
        fig.add_annotation(
            x=math.log10(target[0]),
            y=math.log10(target[1]),
            ax=math.log10(now[0]),
            ay=math.log10(now[1]),
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=3,
            arrowwidth=2,
        )
    fig.update_layout(
        separators=",.",  # Türkçe: ondalık virgül, binlik nokta
        title="Karar düzlemi: kesikli çizgi eşik, yeşil taraf eşiğin altı",
        xaxis={"type": "log", "title": "Kredi tutarı ($)"},
        yaxis={"type": "log", "title": "Yıllık gelir ($)"},
        height=480,
        legend={"orientation": "h", "y": -0.2},
        margin={"t": 50, "b": 40, "l": 10, "r": 10},
    )
    return fig


def _point(xy: tuple[float, float], name: str, color: str, symbol: str) -> go.Scatter:
    return go.Scatter(
        x=[xy[0]],
        y=[xy[1]],
        mode="markers",
        name=name,
        marker={
            "size": 16,
            "color": color,
            "symbol": symbol,
            "line": {"width": 2, "color": "white"},
        },
    )


def loss_curves(gd_history: list[float], newton_history: list[float]) -> go.Figure:
    """Eğitim kaybı: gradyan inişi yüzlerce adım, Newton birkaç adım."""
    fig = go.Figure()
    for name, hist in (("Gradyan inişi", gd_history), ("Newton", newton_history)):
        fig.add_trace(
            go.Scatter(x=list(range(1, len(hist) + 1)), y=hist, mode="lines+markers", name=name)
        )
    fig.update_layout(
        separators=",.",  # Türkçe: ondalık virgül, binlik nokta
        title="Eğitim kaybı (log-loss + L2)",
        xaxis={"type": "log", "title": "Adım (log ölçek)"},
        yaxis_title="Kayıp",
        height=380,
        margin={"t": 50, "b": 40, "l": 10, "r": 10},
    )
    return fig

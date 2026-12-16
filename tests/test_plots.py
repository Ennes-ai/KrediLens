import dataclasses

import pytest

from kredilens import plots
from kredilens.core.counterfactual import counterfactual


def test_risk_gauge_shows_percent_and_threshold():
    fig = plots.risk_gauge(0.561, 0.382)
    ind = fig.data[0]
    assert ind.value == pytest.approx(56.1)
    assert ind.gauge.threshold.value == pytest.approx(38.2)


def test_decision_plane_grid_matches_model(toy_bundle, risky_applicant):
    fig = plots.decision_plane(toy_bundle, risky_applicant, n=15)
    contour = fig.data[0]
    i, j = 7, 4  # rastgele bir ızgara noktası: z[i][j] -> (x=tutar[j], y=gelir[i])
    app = dataclasses.replace(
        risky_applicant, loan_amnt=float(contour.x[j]), person_income=float(contour.y[i])
    )
    assert contour.z[i][j] == pytest.approx(toy_bundle.score(app).probability * 100, abs=1e-6)


def test_decision_plane_marks_counterfactual_point(toy_bundle, risky_applicant):
    cf = counterfactual(toy_bundle, risky_applicant)
    fig = plots.decision_plane(toy_bundle, risky_applicant, cf=cf)
    names = [t.name for t in fig.data]
    assert "Şu an" in names and "Öneri" in names


def test_factor_bars_sorted_by_contribution(toy_bundle, risky_applicant):
    fig = plots.factor_bars(toy_bundle, risky_applicant)
    xs = list(fig.data[0].x)
    assert xs == sorted(xs)  # yatay çubuk: en büyük katkı en üstte
    assert len(xs) == len(toy_bundle.fs.names)


def test_loss_curves_two_lines():
    fig = plots.loss_curves([0.7, 0.6, 0.55], [0.7, 0.5])
    assert [t.name for t in fig.data] == ["Gradyan inişi", "Newton"]

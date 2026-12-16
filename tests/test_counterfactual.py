"""E4: Lagrange kapalı form + KKT aktif küme karşı-olgusal testleri."""

import dataclasses

import numpy as np
import pytest

from kredilens import config
from kredilens.core.counterfactual import (
    ACTIONABLE,
    counterfactual,
    min_norm_to_hyperplane,
    solve_box,
)

needs_model = pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="artifacts/model.pkl yok")


# --- Saf matematik ---


def test_homework_plane():
    """Ödev: wᵀΔ = 5 düzlemine en kısa yol, w = (2, 1, −1)."""
    delta = min_norm_to_hyperplane(np.array([2.0, 1, -1]), 5.0)
    assert np.allclose(delta, [5 / 3, 5 / 6, -5 / 6])


def test_weighted_plane_prefers_cheap_directions():
    """W = diag(1, 4): ikinci yön 4 kat pahalı → çözüm ilk yöne yaslanır."""
    w = np.array([1.0, 1.0])
    delta = min_norm_to_hyperplane(w, 2.0, W_diag=np.array([1.0, 4.0]))
    assert w @ delta == pytest.approx(2.0)
    assert np.allclose(delta, [1.6, 0.4])  # d·W⁻¹w / (wᵀW⁻¹w) = 2·(1, ¼)/(5/4)


def test_box_clips_and_redistributes():
    """Serbest çözüm (−1.5, −1.5); ilki −1 sınırına takılır, açığı ikincisi kapatır."""
    delta, ok = solve_box(
        np.array([1.0, 1.0]), -3.0, lower=np.array([-1.0, -5.0]), upper=np.array([0.0, 0.0])
    )
    assert ok
    assert np.allclose(delta, [-1.0, -2.0])


def test_box_sign_constraint_blocks_wrong_direction():
    """İkinci alan yalnız artabilir (Δ ≥ 0) ama logit'i düşürmek için azalması gerekirdi → 0 kalır."""
    delta, ok = solve_box(
        np.array([1.0, 1.0]), -2.0, lower=np.array([-5.0, 0.0]), upper=np.array([0.0, 5.0])
    )
    assert ok
    assert np.allclose(delta, [-2.0, 0.0])


def test_box_infeasible_returns_best_effort():
    delta, ok = solve_box(
        np.array([1.0, 1.0]), -10.0, lower=np.array([-1.0, -5.0]), upper=np.array([0.0, 0.0])
    )
    assert not ok
    assert np.allclose(delta, [-1.0, -5.0])


def test_box_solution_satisfies_kkt():
    """KKT: serbest kalan her j için Δⱼ / (wⱼ/Wⱼ) aynı sabit μ'dür (Lagrange çarpanı)."""
    w = np.array([0.8, -1.2, 0.3, 0.02])
    lower, upper = np.array([-1.0, 0.0, -2.0, 0.0]), np.array([0.0, 0.5, 0.0, 2.0])
    delta, ok = solve_box(w, -1.0, lower, upper)
    assert ok
    assert w @ delta == pytest.approx(-1.0)
    assert delta[1] == pytest.approx(0.5)  # üst sınıra takıldı (aktif kısıt)
    assert delta[3] == pytest.approx(0.0)  # yanlış yön: alt sınırda kaldı
    free = (delta > lower + 1e-9) & (delta < upper - 1e-9)
    ratios = delta[free] / w[free]
    assert free.sum() == 2
    assert np.allclose(ratios, ratios[0])


# --- Başvuru düzeyi (oyuncak model) ---


def test_low_risk_needs_nothing(toy_bundle, safe_applicant):
    r = counterfactual(toy_bundle, safe_applicant)
    assert r.needed is False
    assert r.changes == []


def test_flip_verified_by_model(toy_bundle, risky_applicant):
    r = counterfactual(toy_bundle, risky_applicant)
    assert r.needed and r.feasible
    assert r.p_before >= toy_bundle.tau > r.p_after
    assert r.changes


def test_kkt_respects_directions(toy_bundle, risky_applicant):
    r = counterfactual(toy_bundle, risky_applicant)
    for c in r.changes:
        if c["field"] == "loan_amnt":
            assert c["to"] < c["from"]
        else:
            assert c["to"] > c["from"]


def test_changes_respect_limits(toy_bundle, risky_applicant):
    r = counterfactual(toy_bundle, risky_applicant)
    by_field = {c["field"]: c for c in r.changes}
    if "loan_amnt" in by_field:
        assert by_field["loan_amnt"]["to"] >= 0.2 * risky_applicant.loan_amnt
    if "person_income" in by_field:
        assert by_field["person_income"]["to"] <= 1.5 * risky_applicant.person_income


def test_change_records_are_display_ready(toy_bundle, risky_applicant):
    r = counterfactual(toy_bundle, risky_applicant)
    for c in r.changes:
        assert set(c) == {"field", "label", "from", "to", "unit"}
        assert c["field"] in ACTIONABLE


def test_fixed_field_unchanged(toy_bundle, risky_applicant):
    r = counterfactual(toy_bundle, risky_applicant, fixed=["person_income"])
    assert "person_income" not in {c["field"] for c in r.changes}
    assert r.fixed == ["person_income"]


def test_all_fixed_infeasible(toy_bundle, risky_applicant):
    r = counterfactual(toy_bundle, risky_applicant, fixed=list(ACTIONABLE))
    assert r.needed and not r.feasible
    assert r.changes == []
    assert r.p_after == pytest.approx(r.p_before)


def test_unknown_fixed_field_rejected(toy_bundle, risky_applicant):
    with pytest.raises(ValueError, match="person_height"):
        counterfactual(toy_bundle, risky_applicant, fixed=["person_height"])


# --- Gerçek model ---


@needs_model
def test_real_model_risky_applicant():
    from kredilens.adapters.model_store import load_bundle
    from kredilens.domain import Applicant

    bundle = load_bundle()
    app = Applicant(
        person_age=23,
        person_income=30000.0,
        person_home_ownership="RENT",
        person_emp_length=1.0,
        loan_intent="PERSONAL",
        loan_amnt=12000.0,
        cb_person_default_on_file="N",
        cb_person_cred_hist_length=2,
    )
    r = counterfactual(bundle, app)
    assert r.needed
    if r.feasible:
        assert r.p_after < bundle.tau
        new = dataclasses.replace(app, **{c["field"]: c["to"] for c in r.changes})
        assert bundle.score(new).probability == pytest.approx(r.p_after)


def test_every_change_carries_meaningful_share(toy_bundle, risky_applicant):
    """Her önerilen değişiklik gereken logit düşüşünün en az CF_MIN_SHARE'ini taşımalı."""
    from kredilens.core.counterfactual import ACTIONABLE as A

    r = counterfactual(toy_bundle, risky_applicant)
    fs, w = toy_bundle.fs, toy_bundle.model.w
    x_old = toy_bundle.features(risky_applicant)
    new = dataclasses.replace(risky_applicant, **{c["field"]: c["to"] for c in r.changes})
    x_new = toy_bundle.features(new)
    total = w @ (x_new - x_old)
    for c in r.changes:
        j = fs.index(A[c["field"]][0])
        assert w[j] * (x_new[j] - x_old[j]) / total >= config.CF_MIN_SHARE


@needs_model
def test_real_model_skips_negligible_fields():
    from kredilens.adapters.model_store import load_bundle
    from kredilens.domain import Applicant

    app = Applicant(
        person_age=23,
        person_income=30000.0,
        person_home_ownership="RENT",
        person_emp_length=1.0,
        loan_intent="PERSONAL",
        loan_amnt=12000.0,
        cb_person_default_on_file="N",
        cb_person_cred_hist_length=2,
    )
    r = counterfactual(load_bundle(), app)
    assert r.feasible
    assert {c["field"] for c in r.changes} == {"loan_amnt", "person_income"}

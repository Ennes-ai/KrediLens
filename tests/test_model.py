"""E3: elle lojistik regresyon testleri (gradyan, Hessian, GD, Newton, sklearn)."""

import dataclasses

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from kredilens.adapters.model_store import load_bundle, save_bundle
from kredilens.core.data import FeatureSpace, add_log_features
from kredilens.core.model import LogReg, RiskBundle, best_threshold, loss_grad_hess, sigmoid
from kredilens.domain import Applicant

LAM = 1e-2


@pytest.fixture(scope="module")
def data():
    """Bilinen ağırlıklarla üretilmiş sahte sınıflandırma verisi."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 4))
    true_w, true_b = np.array([1.5, -2.0, 0.5, 0.0]), -0.3
    y = (rng.random(600) < sigmoid(X @ true_w + true_b)).astype(float)
    return X, y


def numeric_grad(f, theta, h=1e-6):
    """Merkezi fark: (f(θ+h) − f(θ−h)) / 2h."""
    g = np.zeros_like(theta)
    for i in range(theta.size):
        e = np.zeros_like(theta)
        e[i] = h
        g[i] = (f(theta + e) - f(theta - e)) / (2 * h)
    return g


def test_sigmoid_is_stable_for_large_inputs():
    assert sigmoid(np.array([-1000.0, 0.0, 1000.0])) == pytest.approx([0.0, 0.5, 1.0])


def test_gradient_matches_finite_difference(data):
    X, y = data
    theta = np.array([0.3, -0.2, 0.1, 0.4, 0.05])  # [w..., b]

    def f(t):
        return loss_grad_hess(t[:-1], t[-1], X, y, LAM)[0]

    _, grad, _ = loss_grad_hess(theta[:-1], theta[-1], X, y, LAM)
    assert np.abs(grad - numeric_grad(f, theta)).max() < 1e-5


def test_hessian_matches_finite_difference_of_gradient(data):
    X, y = data
    theta = np.array([0.3, -0.2, 0.1, 0.4, 0.05])
    _, _, H = loss_grad_hess(theta[:-1], theta[-1], X, y, LAM)
    for i in range(theta.size):

        def gi(t, i=i):
            return loss_grad_hess(t[:-1], t[-1], X, y, LAM)[1][i]

        assert np.abs(H[i] - numeric_grad(gi, theta)).max() < 1e-5


def test_hessian_is_positive_semidefinite(data):
    X, y = data
    _, _, H = loss_grad_hess(np.ones(4), 0.0, X, y, LAM)
    assert np.allclose(H, H.T)
    assert np.linalg.eigvalsh(H).min() >= -1e-10  # konvekslik


def test_bias_is_not_penalized(data):
    X, y = data
    _, g_small, _ = loss_grad_hess(np.zeros(4), 0.0, X, y, lam=0.0)
    _, g_big, _ = loss_grad_hess(np.zeros(4), 0.0, X, y, lam=10.0)
    assert g_small[-1] == pytest.approx(g_big[-1])


def test_newton_converges_fast(data):
    X, y = data
    m = LogReg(LAM).fit_newton(X, y)
    assert len(m.history) <= 15
    assert np.linalg.norm(loss_grad_hess(m.w, m.b, X, y, LAM)[1]) < 1e-8


def test_gd_loss_never_increases(data):
    X, y = data
    m = LogReg(LAM).fit_gd(X, y)
    assert all(b <= a + 1e-12 for a, b in zip(m.history, m.history[1:], strict=False))


def test_gd_matches_newton_and_sklearn(data):
    X, y = data
    gd = LogReg(LAM).fit_gd(X, y)
    nt = LogReg(LAM).fit_newton(X, y)
    sk = LogisticRegression(alpha=LAM * len(y), tol=1e-10, max_iter=1000).fit(
        X, y
    )  # alpha = 1/C = λn
    assert np.allclose(gd.w, nt.w, atol=1e-2)
    assert np.allclose(nt.w, sk.coef_[0], atol=1e-3)
    assert nt.b == pytest.approx(sk.intercept_[0], abs=1e-3)


def test_best_threshold_maximizes_f1():
    p = np.array([0.1, 0.2, 0.35, 0.6, 0.8, 0.9])
    y = np.array([0, 0, 1, 1, 1, 1])
    assert 0.2 < best_threshold(p, y) <= 0.35


def make_bundle(tmp_path=None) -> RiskBundle:
    rows = [
        (22, 15000, "RENT", 0.0, "PERSONAL", 15000, "Y", 2, 1),
        (24, 20000, "RENT", 1.0, "VENTURE", 12000, "Y", 3, 1),
        (26, 25000, "OTHER", 2.0, "MEDICAL", 14000, "N", 3, 1),
        (35, 90000, "MORTGAGE", 10.0, "EDUCATION", 5000, "N", 9, 0),
        (45, 120000, "OWN", 15.0, "HOMEIMPROVEMENT", 6000, "N", 15, 0),
        (38, 70000, "MORTGAGE", 8.0, "DEBTCONSOLIDATION", 4000, "N", 12, 0),
    ]
    cols = [
        "person_age",
        "person_income",
        "person_home_ownership",
        "person_emp_length",
        "loan_intent",
        "loan_amnt",
        "cb_person_default_on_file",
        "cb_person_cred_hist_length",
        "loan_status",
    ]
    df = add_log_features(pd.DataFrame(rows, columns=cols))
    fs = FeatureSpace().fit(df)
    model = LogReg(0.1).fit_newton(fs.transform(df), df.loan_status.to_numpy(float))
    return RiskBundle(fs=fs, model=model, tau=0.5, metrics={"auc": 1.0})


APPLICANT = Applicant(
    person_age=23,
    person_income=18000.0,
    person_home_ownership="RENT",
    person_emp_length=1.0,
    loan_intent="VENTURE",
    loan_amnt=14000.0,
    cb_person_default_on_file="Y",
    cb_person_cred_hist_length=2,
)


def test_bundle_score_flags_risky_applicant_with_factors():
    r = make_bundle().score(APPLICANT)
    assert 0.0 < r.probability < 1.0
    assert r.is_risky == (r.probability >= r.threshold)
    assert r.is_risky
    assert len(r.top_factors) == 3
    assert all(c > 0 for _, c in r.top_factors)  # riski artıran etkenler


def test_bundle_score_lower_for_safer_applicant():
    b = make_bundle()
    safe = dataclasses.replace(
        APPLICANT, person_income=100000.0, loan_amnt=4000.0, cb_person_default_on_file="N"
    )
    assert b.score(safe).probability < b.score(APPLICANT).probability


def test_bundle_round_trips_through_store(tmp_path):
    b = make_bundle()
    path = tmp_path / "model.pkl"
    save_bundle(b, path)
    assert load_bundle(path).score(APPLICANT).probability == pytest.approx(
        b.score(APPLICANT).probability
    )


def test_load_bundle_fails_fast_with_hint(tmp_path):
    with pytest.raises(FileNotFoundError, match="train.py"):
        load_bundle(tmp_path / "yok.pkl")

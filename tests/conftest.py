"""Testler arası ortak fikstürler: CSV ve model.pkl gerektirmeyen küçük bir risk paketi."""

import pandas as pd
import pytest

from kredilens.core.data import FeatureSpace, add_log_features
from kredilens.core.model import LogReg, RiskBundle
from kredilens.domain import Applicant

COLUMNS = [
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
TOY_ROWS = [
    (22, 15000, "RENT", 0.0, "PERSONAL", 15000, "Y", 2, 1),
    (24, 20000, "RENT", 1.0, "VENTURE", 12000, "Y", 3, 1),
    (26, 25000, "OTHER", 2.0, "MEDICAL", 14000, "N", 3, 1),
    (35, 90000, "MORTGAGE", 10.0, "EDUCATION", 5000, "N", 9, 0),
    (45, 120000, "OWN", 15.0, "HOMEIMPROVEMENT", 6000, "N", 15, 0),
    (38, 70000, "MORTGAGE", 8.0, "DEBTCONSOLIDATION", 4000, "N", 12, 0),
]


@pytest.fixture(scope="session")
def toy_bundle() -> RiskBundle:
    """6 satırla eğitilmiş oyuncak model: düşük gelir + yüksek tutar = riskli."""
    df = add_log_features(pd.DataFrame(TOY_ROWS, columns=COLUMNS))
    fs = FeatureSpace().fit(df)
    model = LogReg(0.1).fit_newton(fs.transform(df), df.loan_status.to_numpy(float))
    return RiskBundle(fs=fs, model=model, tau=0.5, metrics={"auc": 1.0})


@pytest.fixture
def risky_applicant() -> Applicant:
    return Applicant(
        person_age=23,
        person_income=18000.0,
        person_home_ownership="RENT",
        person_emp_length=1.0,
        loan_intent="VENTURE",
        loan_amnt=14000.0,
        cb_person_default_on_file="Y",
        cb_person_cred_hist_length=2,
    )


@pytest.fixture
def safe_applicant() -> Applicant:
    return Applicant(
        person_age=40,
        person_income=110000.0,
        person_home_ownership="OWN",
        person_emp_length=12.0,
        loan_intent="EDUCATION",
        loan_amnt=5000.0,
        cb_person_default_on_file="N",
        cb_person_cred_hist_length=12,
    )

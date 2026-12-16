"""E2: veri temizliği, özellik uzayı ve bölme testleri."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from kredilens import config
from kredilens.core.data import (
    CATEGORICAL,
    NUMERIC,
    FeatureSpace,
    add_log_features,
    load_clean,
    split,
)
from kredilens.domain import Applicant

needs_csv = pytest.mark.skipif(
    not config.DATA_PATH.exists(), reason="data/credit_risk_dataset.csv yok"
)


def tiny_frame() -> pd.DataFrame:
    """İnternetsiz, CSV'siz birim testleri için 6 satırlık sahte veri."""
    rows = [
        (22, 20000, "RENT", 1.0, "PERSONAL", 5000, "N", 2, 1),
        (35, 80000, "MORTGAGE", 10.0, "EDUCATION", 10000, "N", 9, 0),
        (41, 55000, "OWN", np.nan, "MEDICAL", 7000, "Y", 12, 0),
        (28, 30000, "RENT", 3.0, "VENTURE", 15000, "Y", 4, 1),
        (50, 120000, "OTHER", 20.0, "DEBTCONSOLIDATION", 20000, "N", 20, 0),
        (30, 45000, "MORTGAGE", 5.0, "HOMEIMPROVEMENT", 8000, "N", 6, 0),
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
    return add_log_features(pd.DataFrame(rows, columns=cols))


def applicant(**changes) -> Applicant:
    base = Applicant(
        person_age=23,
        person_income=30000.0,
        person_home_ownership="RENT",
        person_emp_length=1.0,
        loan_intent="PERSONAL",
        loan_amnt=12000.0,
        cb_person_default_on_file="N",
        cb_person_cred_hist_length=2,
    )
    return dataclasses.replace(base, **changes)


# --- Birim testleri (CSV gerekmez) ---


def test_log_features_clip_zero_to_one():
    df = add_log_features(pd.DataFrame({"person_income": [0, 1, np.e], "loan_amnt": [0, 10, 1]}))
    assert np.allclose(df.log_income, [0.0, 0.0, 1.0])
    assert np.isfinite(df.log_loan_amnt).all()


def test_transform_standardizes_numeric_columns():
    df = tiny_frame()
    fs = FeatureSpace().fit(df)
    X = fs.transform(df)
    col = X[:, fs.index("log_income")]
    assert abs(col.mean()) < 1e-9
    assert abs(col.std() - 1.0) < 1e-9


def test_missing_emp_length_filled_with_train_median():
    df = tiny_frame()
    fs = FeatureSpace().fit(df)
    X = fs.transform(df)
    assert np.isfinite(X).all()
    expected = (df.person_emp_length.median() - fs.mean["person_emp_length"]) / fs.std[
        "person_emp_length"
    ]
    assert X[2, fs.index("person_emp_length")] == pytest.approx(expected)


def test_one_hot_drops_reference_category():
    fs = FeatureSpace().fit(tiny_frame())
    assert "person_home_ownership=MORTGAGE" not in fs.names  # alfabetik ilk = referans
    assert "person_home_ownership=RENT" in fs.names
    assert len(fs.names) == len(NUMERIC) + (4 - 1) + (6 - 1) + (2 - 1)


def test_names_exclude_leaky_and_target_columns():
    names = " ".join(FeatureSpace().fit(tiny_frame()).names)
    for col in (*config.LEAKY_COLUMNS, config.TARGET):
        assert col not in names


def test_applicant_with_zero_income_and_amount_is_finite():
    fs = FeatureSpace().fit(tiny_frame())
    X = fs.transform(fs.applicant_to_row(applicant(person_income=0.0, loan_amnt=0.0)))
    assert X.shape == (1, len(fs.names))
    assert np.isfinite(X).all()


def test_transform_rejects_unseen_category():
    fs = FeatureSpace().fit(tiny_frame())
    df = tiny_frame()
    df.loc[0, "loan_intent"] = "WEDDING"
    with pytest.raises(ValueError, match="loan_intent"):
        fs.transform(df)


def test_categorical_list_matches_domain():
    assert set(CATEGORICAL) == {"person_home_ownership", "loan_intent", "cb_person_default_on_file"}


# --- Gerçek veri testleri ---


@needs_csv
def test_clean_drops_outliers_duplicates_and_leaky_columns():
    df = load_clean(config.DATA_PATH)
    assert df.person_age.max() <= config.MAX_AGE
    assert df.person_emp_length.max() <= config.MAX_EMP_LENGTH
    assert not df.duplicated().any()
    assert not set(config.LEAKY_COLUMNS) & set(df.columns)
    assert len(df) > 32000


@needs_csv
def test_split_is_70_15_15_stratified_and_reproducible():
    df = load_clean(config.DATA_PATH)
    tr, va, te = split(df)
    assert len(tr) + len(va) + len(te) == len(df)
    assert abs(len(tr) / len(df) - 0.70) < 0.01
    assert abs(len(va) / len(df) - 0.15) < 0.01
    rate = df[config.TARGET].mean()
    for part in (tr, va, te):
        assert abs(part[config.TARGET].mean() - rate) < 0.01
    assert split(df)[2].index.equals(te.index)
    assert not set(tr.index) & set(te.index)

"""Veri temizliği ve özellik uzayı: ham CSV → modelin gördüğü sayı matrisi X."""

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from kredilens import config
from kredilens.domain import Applicant

NUMERIC = [
    "log_income",
    "log_loan_amnt",
    "person_emp_length",
    "cb_person_cred_hist_length",
    "person_age",
]
CATEGORICAL = ["person_home_ownership", "loan_intent", "cb_person_default_on_file"]


def add_log_features(df: pd.DataFrame) -> pd.DataFrame:
    """Gelir ve tutarın logaritmasını ekler.

    Para çarpık dağılır (birkaç çok zengin kişi ortalamayı çeker). Log bunu
    sıkıştırır ve "gelir %10 artarsa" gibi oransal etkiyi doğrusal yapar.
    0'ın logu tanımsız olduğundan değer önce en az 1'e kırpılır.
    """
    out = df.copy()
    out["log_income"] = np.log(np.maximum(out["person_income"].astype(float), 1.0))
    out["log_loan_amnt"] = np.log(np.maximum(out["loan_amnt"].astype(float), 1.0))
    return out


def load_clean(path: str | Path) -> pd.DataFrame:
    """CSV'yi okur ve temizler: sızıntı sütunları, kopyalar ve aykırı satırlar atılır.

    Args:
        path: Ham veri dosyası.

    Returns:
        Temiz tablo; log sütunları eklenmiş. Eksik çalışma süresi burada değil,
        `FeatureSpace` içinde eğitim medyanıyla doldurulur (test verisi sızmasın).
    """
    df = pd.read_csv(path).drop(columns=list(config.LEAKY_COLUMNS))
    df = df.drop_duplicates()
    too_old = df["person_age"] > config.MAX_AGE
    too_long = df["person_emp_length"] > config.MAX_EMP_LENGTH  # NaN karşılaştırması False döner
    df = df[~too_old & ~too_long].reset_index(drop=True)
    return add_log_features(df)


def split(
    df: pd.DataFrame, seed: int = config.SEED
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Tabakalı (stratified) 70/15/15 bölme: her parçada temerrüt oranı aynı kalır.

    Returns:
        (eğitim, doğrulama, test)
    """
    train_frac, val_frac, _ = config.SPLIT
    y = df[config.TARGET]
    train, rest = train_test_split(df, train_size=train_frac, stratify=y, random_state=seed)
    val_share = val_frac / (1 - train_frac)
    val, test = train_test_split(
        rest, train_size=val_share, stratify=rest[config.TARGET], random_state=seed
    )
    return train, val, test


class FeatureSpace:
    """Tabloyu sayı matrisine çeviren ve bu çeviriyi hatırlayan nesne.

    `fit` yalnız eğitim verisinde çağrılır; ortalama, standart sapma, medyan ve
    kategori listesi oradan öğrenilir. `transform` her yerde (doğrulama, test,
    formdaki başvuru) aynı kuralı uygular. Bu ayrım veri sızıntısını önler.
    """

    def __init__(self) -> None:
        """Boş özellik uzayı; kullanmadan önce `fit` çağrılmalı."""
        self.mean: dict[str, float] = {}
        self.std: dict[str, float] = {}
        self.median_emp_length: float = 0.0
        self.categories: dict[str, list[str]] = {}
        self.names: list[str] = []

    def fit(self, df: pd.DataFrame) -> "FeatureSpace":
        """Eğitim verisinden dönüşüm parametrelerini öğrenir."""
        self.median_emp_length = float(df["person_emp_length"].median())
        filled = self._fill_missing(df)
        for col in NUMERIC:
            self.mean[col] = float(filled[col].mean())
            self.std[col] = float(filled[col].std(ddof=0)) or 1.0
        # One-hot'ta alfabetik ilk kategori "referans" olur ve sütunu atılır:
        # aksi halde sütunların toplamı hep 1 olur ve sabit terimle çakışır (dummy variable trap).
        self.categories = {col: sorted(df[col].unique()) for col in CATEGORICAL}
        one_hot = [f"{col}={cat}" for col in CATEGORICAL for cat in self.categories[col][1:]]
        self.names = NUMERIC + one_hot
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Tabloyu (n, d) boyutlu matrise çevirir: z-skor sayısallar + one-hot kategoriler."""
        filled = self._fill_missing(df)
        parts = [((filled[col] - self.mean[col]) / self.std[col]).to_numpy() for col in NUMERIC]
        for col in CATEGORICAL:
            unseen = set(df[col]) - set(self.categories[col])
            if unseen:
                raise ValueError(f"{col} için bilinmeyen değer: {sorted(unseen)}")
            parts += [(df[col] == cat).to_numpy(float) for cat in self.categories[col][1:]]
        return np.column_stack(parts).astype(float)

    def applicant_to_row(self, applicant: Applicant) -> pd.DataFrame:
        """Formdaki tek başvuruyu `transform`'un beklediği tek satırlık tabloya çevirir."""
        return add_log_features(pd.DataFrame([asdict(applicant)]))

    def index(self, name: str) -> int:
        """Özellik adının X içindeki sütun numarası."""
        return self.names.index(name)

    def _fill_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.assign(person_emp_length=df["person_emp_length"].fillna(self.median_emp_length))

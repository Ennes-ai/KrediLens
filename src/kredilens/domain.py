"""Katmanlar arası ortak veri tipleri (sözleşme): herkes bunu import eder."""

from dataclasses import dataclass, field
from typing import Literal

HOME_OWNERSHIP = ("RENT", "OWN", "MORTGAGE", "OTHER")
LOAN_INTENT = (
    "EDUCATION",
    "MEDICAL",
    "VENTURE",
    "PERSONAL",
    "DEBTCONSOLIDATION",
    "HOMEIMPROVEMENT",
)
DEFAULT_ON_FILE = ("Y", "N")


@dataclass(frozen=True)
class Applicant:
    """Bir kredi başvurusu. Alan adları veri setindeki sütun adlarıyla aynıdır.

    `frozen=True`: nesne değiştirilemez (immutable). Senaryo denemek için
    `dataclasses.replace(a, loan_amnt=...)` ile yeni bir kopya üretilir.
    """

    person_age: int
    person_income: float
    person_home_ownership: str
    person_emp_length: float
    loan_intent: str
    loan_amnt: float
    cb_person_default_on_file: str
    cb_person_cred_hist_length: int

    def __post_init__(self) -> None:
        """Geçersiz başvuruyu daha oluşurken reddeder (fail fast)."""
        choices = {
            "person_home_ownership": HOME_OWNERSHIP,
            "loan_intent": LOAN_INTENT,
            "cb_person_default_on_file": DEFAULT_ON_FILE,
        }
        for name, allowed in choices.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} şunlardan biri olmalı: {allowed}")
        for name in (
            "person_age",
            "person_income",
            "person_emp_length",
            "loan_amnt",
            "cb_person_cred_hist_length",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} negatif olamaz")


@dataclass
class RiskResult:
    """Risk modelinin çıktısı."""

    probability: float
    threshold: float
    is_risky: bool
    top_factors: list[tuple[str, float]] = field(default_factory=list)  # (alan, katkı)


@dataclass
class CFResult:
    """Karşı-olgusal çözümün çıktısı: "ne değişirse onaya yaklaşırım?"."""

    needed: bool  # zaten düşük riskliyse False
    feasible: bool  # sınırlar içinde çözüm bulunduysa True
    p_before: float
    p_after: float
    # her değişiklik: {"field", "label", "from", "to", "unit"} (ekrana ve doğrulayıcıya hazır)
    changes: list[dict] = field(default_factory=list)
    fixed: list[str] = field(default_factory=list)  # kullanıcının değiştiremediği alanlar


@dataclass
class Chunk:
    """Bilgi tabanından bir parça."""

    id: str
    title: str
    source: str
    text: str
    score: float = 0.0


@dataclass
class AgentReply:
    """Ajanın kullanıcıya dönen cevabı."""

    text: str
    trace: list[dict] = field(default_factory=list)  # araç çağrıları ve sonuçları
    verified: bool = False
    mode: Literal["gemini", "offline", "template"] = "gemini"

"""Karşı-olgusal açıklama: "riskli çıkmamak için en az ne değişmeli?".

Model doğrusal olduğundan karar sınırı bir düzlemdir: wᵀx + b = logit(τ).
Soru, x noktasından bu düzleme en kısa yolu bulmaktır:

    min ½ ΔᵀWΔ   öyle ki   wᵀΔ = d,   d = hedef logit − mevcut logit

Lagrange: L = ½ΔᵀWΔ − μ(wᵀΔ − d)  →  ∇_Δ L = WΔ − μw = 0  →  Δ = μW⁻¹w.
Kısıtta yerine koyunca μ = d / (wᵀW⁻¹w), yani Δ = d·W⁻¹w / (wᵀW⁻¹w).

Gerçek hayatta yön ve sınır kısıtları da var (tutar yalnız azalır, gelir yalnız
artar, ...). Bunlar eşitsizlik kısıtıdır → KKT koşulları. Aktif küme yöntemiyle
çözülür: sınırı aşan değişkeni sınıra sabitle, kalanlarla Lagrange'ı tekrar çöz.

Tüm hesap z-skor uzayında yapılır; model orada doğrusaldır. Log alanlarda
(gelir, tutar) Δz = log(yeni/eski)/σ olduğundan çeviri birebirdir.
"""

import dataclasses
import math

import numpy as np

from kredilens import config
from kredilens.core.model import RiskBundle
from kredilens.domain import Applicant, CFResult

# alan → (özellik adı, ölçek, etiket, birim). "log": özellik log(değer); "linear": özellik değer.
ACTIONABLE: dict[str, tuple[str, str, str, str]] = {
    "loan_amnt": ("log_loan_amnt", "log", "Kredi tutarı", "$"),
    "person_income": ("log_income", "log", "Yıllık gelir", "$"),
    "person_emp_length": ("person_emp_length", "linear", "Çalışma süresi", "yıl"),
    "cb_person_cred_hist_length": ("cb_person_cred_hist_length", "linear", "Kredi geçmişi", "yıl"),
}


def min_norm_to_hyperplane(w: np.ndarray, d: float, W_diag: np.ndarray | None = None) -> np.ndarray:
    """wᵀΔ = d düzlemine W-ağırlıklı en kısa adım: Δ = d·W⁻¹w / (wᵀW⁻¹w).

    Args:
        w: Düzlemin normal vektörü.
        d: Sağ taraf.
        W_diag: Köşegen maliyet matrisinin köşegeni; yoksa birim matris (Öklid uzaklığı).
    """
    w_inv = w if W_diag is None else w / W_diag  # W⁻¹w (köşegen olduğu için bölme yeter)
    return d * w_inv / (w @ w_inv)


def solve_box(
    w: np.ndarray,
    d: float,
    lower: np.ndarray,
    upper: np.ndarray,
    W_diag: np.ndarray | None = None,
) -> tuple[np.ndarray, bool]:
    """Kutu kısıtlı en kısa adım: min ½ΔᵀWΔ, wᵀΔ = d, lower ≤ Δ ≤ upper (aktif küme).

    Her turda serbest değişkenlerle Lagrange çözülür; sınırı aşanlar sınıra
    sabitlenir ve kalan açık ötekilere dağıtılır. Sabitlenen bir değişken bir daha
    serbest kalmaz: kalan değişken azaldıkça μ'nün büyüklüğü yalnız artar.

    Returns:
        (Δ, ulaşıldı_mı). Ulaşılamazsa Δ tüm sınırların izin verdiği en iyi çabadır.
    """
    W_diag = np.ones_like(w) if W_diag is None else W_diag
    delta = np.zeros_like(w, dtype=float)
    free = np.abs(w) > config.CF_TOL  # ağırlığı sıfır olan alan logit'i değiştiremez
    while True:
        remaining = d - w[~free] @ delta[~free]
        if not free.any():
            return delta, abs(remaining) <= config.CF_TOL
        step = min_norm_to_hyperplane(w[free], remaining, W_diag[free])
        clipped = np.clip(step, lower[free], upper[free])
        idx = np.flatnonzero(free)
        delta[idx] = clipped
        violated = ~np.isclose(step, clipped)
        if not violated.any():
            return delta, True
        free[idx[violated]] = False


def counterfactual(
    bundle: RiskBundle,
    applicant: Applicant,
    fixed: list[str] | tuple[str, ...] = (),
    weights: dict[str, float] | None = None,
    eps: float = config.CF_EPS,
) -> CFResult:
    """Başvuruyu eşiğin altına indiren en küçük değişikliği bulur ve modelle doğrular.

    Args:
        bundle: Eğitilmiş risk paketi.
        applicant: Başvuru.
        fixed: Kullanıcının değiştiremeyeceği alanlar (ör. "gelirimi artıramam").
        weights: Alan başına maliyet (W köşegeni); yüksek = o alanı değiştirmek zor.
        eps: Hedef logit'in eşiğin ne kadar altında olacağı (yuvarlama payı).

    Raises:
        ValueError: `fixed` içinde değiştirilebilir olmayan bir alan varsa.
    """
    unknown = sorted(set(fixed) - set(ACTIONABLE))
    if unknown:
        raise ValueError(f"Değiştirilebilir alan değil: {unknown}. Geçerli: {list(ACTIONABLE)}")
    fixed = list(fixed)

    p_before = bundle.score(applicant).probability
    if p_before < bundle.tau:
        return CFResult(
            needed=False, feasible=True, p_before=p_before, p_after=p_before, fixed=fixed
        )

    fs, model = bundle.fs, bundle.model
    x = bundle.features(applicant)
    target = math.log(bundle.tau / (1 - bundle.tau)) - eps  # logit(τ) − ε
    d = target - float(model.logit(x[None, :])[0])

    fields = [f for f in ACTIONABLE if f not in fixed]
    delta = _solve(bundle, fields, d, weights)
    # Gereken düşüşe katkısı çok küçük alanları çıkar ve kalanlarla yeniden çöz:
    # "çalışma süresini 1 → 1,5 yıl yap" gibi neredeyse etkisiz öneriler gürültüdür.
    while fields:
        w = np.array([model.w[fs.index(ACTIONABLE[f][0])] for f in fields])
        share = w * delta / d
        keep = [f for f, s in zip(fields, share, strict=True) if s >= config.CF_MIN_SHARE]
        if len(keep) == len(fields):
            break
        fields = keep
        delta = _solve(bundle, fields, d, weights)

    new_values = {
        f: _to_original(fs, applicant, f, dz) for f, dz in zip(fields, delta, strict=True)
    }
    new_app = dataclasses.replace(applicant, **new_values)
    p_after = bundle.score(new_app).probability  # çözümü modelin kendisiyle doğrula
    changes = [
        {
            "field": f,
            "label": ACTIONABLE[f][2],
            "from": getattr(applicant, f),
            "to": v,
            "unit": ACTIONABLE[f][3],
        }
        for f, v in new_values.items()
        if v != getattr(applicant, f)
    ]
    return CFResult(
        needed=True,
        feasible=p_after < bundle.tau,
        p_before=p_before,
        p_after=p_after,
        changes=changes,
        fixed=fixed,
    )


def _solve(
    bundle: RiskBundle, fields: list[str], d: float, weights: dict[str, float] | None
) -> np.ndarray:
    """Verilen alanlar için z-skor uzayında kutu kısıtlı Lagrange/KKT adımı."""
    if not fields:
        return np.zeros(0)
    fs, model = bundle.fs, bundle.model
    w = np.array([model.w[fs.index(ACTIONABLE[f][0])] for f in fields])
    lower, upper = _bounds(fs, fields)
    cost = np.array([(weights or {}).get(f, 1.0) for f in fields])
    return solve_box(w, d, lower, upper, cost)[0]


def _bounds(fs, fields: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Alan sınırlarını z-skor uzayına çevirir: Δz = log(oran)/σ ya da Δyıl/σ."""
    limits = {
        "loan_amnt": (math.log(config.CF_AMOUNT_MIN_RATIO), 0.0),
        "person_income": (0.0, math.log(config.CF_INCOME_MAX_RATIO)),
        "person_emp_length": (0.0, config.CF_MAX_EXTRA_YEARS),
        "cb_person_cred_hist_length": (0.0, config.CF_MAX_EXTRA_YEARS),
    }
    std = np.array([fs.std[ACTIONABLE[f][0]] for f in fields])
    lower = np.array([limits[f][0] for f in fields]) / std
    upper = np.array([limits[f][1] for f in fields]) / std
    return lower, upper


def _to_original(fs, applicant: Applicant, field: str, dz: float) -> float | int:
    """z-skor adımını gerçek birime çevirir ve iyileştiren yönde yuvarlar.

    Yuvarlama iyileşme yönünde (tutar aşağı, gelir/yıl yukarı) yapılır ki
    yuvarlanan değer hesaplanan riski bozmasın.
    """
    old = getattr(applicant, field)
    if abs(dz) <= config.CF_TOL:
        return old
    feature, scale, _, _ = ACTIONABLE[field]
    change = dz * fs.std[feature]
    if scale == "log":
        new = max(old, 1.0) * math.exp(change)
        return float(math.floor(new) if dz < 0 else math.ceil(new))
    new = old + change
    if isinstance(old, int):
        return math.ceil(new)
    return math.ceil(new * 2) / 2  # yarım yıla yukarı yuvarla

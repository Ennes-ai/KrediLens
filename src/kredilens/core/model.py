"""Elle yazılmış L2-cezalı lojistik regresyon: gradyan inişi (GD) ve Newton yöntemi.

Kayıp:   J(w, b) = (1/n) Σ log-loss(yᵢ, σ(wᵀxᵢ + b)) + (λ/2)‖w‖²   (b cezasız)
Gradyan: ∇J = [Xᵀ(p − y)/n + λw ,  mean(p − y)]
Hessian: H = X̃ᵀ S X̃ / n + λ·diag(1,…,1,0),  S = diag(pᵢ(1 − pᵢ)),  X̃ = [X | 1]

S'nin köşegeni ≥ 0 olduğundan H pozitif yarı-tanımlıdır → J konvekstir →
bulunan yerel minimum aynı zamanda global minimumdur.
"""

from dataclasses import dataclass, field

import numpy as np

from kredilens import config
from kredilens.core.data import FeatureSpace
from kredilens.domain import Applicant, RiskResult


def sigmoid(z: np.ndarray) -> np.ndarray:
    """σ(z) = 1 / (1 + e⁻ᶻ); büyük |z| için taşmayan (sayısal kararlı) biçim."""
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def loss_grad_hess(
    w: np.ndarray, b: float, X: np.ndarray, y: np.ndarray, lam: float
) -> tuple[float, np.ndarray, np.ndarray]:
    """Kayıp, gradyan ve Hessian'ı birlikte hesaplar.

    Args:
        w: Ağırlıklar, boyut d.
        b: Sabit terim (bias).
        X: Özellik matrisi, boyut (n, d).
        y: 0/1 etiketler, boyut n.
        lam: L2 ceza katsayısı λ.

    Returns:
        (kayıp, gradyan[d+1], Hessian[(d+1)×(d+1)]); son bileşen b'ye aittir.
    """
    n = len(y)
    z = X @ w + b
    p = sigmoid(z)
    # log(1 + eᶻ) − y·z  = log-loss'un taşmayan yazımı
    loss = float(np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * lam * w @ w)

    r = p - y
    grad = np.append(X.T @ r / n + lam * w, r.mean())

    Xa = np.column_stack([X, np.ones(n)])
    s = p * (1 - p)
    penalty = np.diag(np.append(np.full(len(w), lam), 0.0))
    hess = (Xa * s[:, None]).T @ Xa / n + penalty
    return loss, grad, hess


class LogReg:
    """L2-cezalı lojistik regresyon. `history` her adımdaki kaybı tutar (grafik için)."""

    def __init__(self, lam: float = 1e-3) -> None:
        """Args: lam: L2 ceza katsayısı λ."""
        self.lam = lam
        self.w = np.zeros(0)
        self.b = 0.0
        self.history: list[float] = []

    def fit_gd(
        self, X: np.ndarray, y: np.ndarray, max_iter: int = 2000, tol: float = 1e-7
    ) -> "LogReg":
        """Gradyan inişi, sabit adım η = 1/L.

        L, gradyanın Lipschitz sabitidir (eğriliğin üst sınırı):
        σ' ≤ 1/4 olduğundan L = 0.25·λ_max(X̃ᵀX̃)/n + λ. Bu adımla kayıp hiç artmaz.
        """
        n, d = X.shape
        Xa = np.column_stack([X, np.ones(n)])
        lipschitz = 0.25 * np.linalg.eigvalsh(Xa.T @ Xa).max() / n + self.lam
        theta = np.zeros(d + 1)
        self.history = []
        for _ in range(max_iter):
            loss, grad, _ = loss_grad_hess(theta[:-1], theta[-1], X, y, self.lam)
            self.history.append(loss)
            if np.linalg.norm(grad) < tol:
                break
            theta -= grad / lipschitz
        self.w, self.b = theta[:-1], float(theta[-1])
        return self

    def fit_newton(
        self, X: np.ndarray, y: np.ndarray, max_iter: int = 25, tol: float = 1e-10
    ) -> "LogReg":
        """Newton yöntemi: θ ← θ − H⁻¹∇J.

        Kaybı ikinci dereceden Taylor açılımıyla yaklaşıklayıp o parabolün tepe
        noktasına zıplar; minimuma yakınken hata her adımda karesel küçülür.
        H⁻¹ hesaplanmaz, H·Δ = ∇J doğrusal sistemi çözülür (daha hızlı ve kararlı).
        """
        theta = np.zeros(X.shape[1] + 1)
        self.history = []
        for _ in range(max_iter):
            loss, grad, hess = loss_grad_hess(theta[:-1], theta[-1], X, y, self.lam)
            self.history.append(loss)
            if np.linalg.norm(grad) < tol:
                break
            theta -= np.linalg.solve(hess, grad)
        self.w, self.b = theta[:-1], float(theta[-1])
        return self

    def logit(self, X: np.ndarray) -> np.ndarray:
        """wᵀx + b: karar düzlemine işaretli uzaklık (ölçeklenmiş)."""
        return X @ self.w + self.b

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Temerrüt olasılığı σ(wᵀx + b)."""
        return sigmoid(self.logit(X))


def best_threshold(p: np.ndarray, y: np.ndarray) -> float:
    """F1'i en büyük yapan eşik τ.

    Veri dengesiz (%22 temerrüt) olduğundan 0,5 eşiği riskli başvuruların çoğunu
    kaçırır; F1 hem kesinliği (precision) hem duyarlılığı (recall) dengeler.
    """
    best_tau, best_f1 = 0.5, -1.0
    for tau in np.unique(p):
        pred = p >= tau
        tp = np.sum(pred & (y == 1))
        if tp == 0:
            continue
        f1 = 2 * tp / (pred.sum() + (y == 1).sum())
        if f1 > best_f1:
            best_tau, best_f1 = float(tau), float(f1)
    return best_tau


@dataclass
class RiskBundle:
    """Eğitilmiş her şey tek pakette: dönüşüm + model + eşik + metrikler."""

    fs: FeatureSpace
    model: LogReg
    tau: float
    metrics: dict = field(default_factory=dict)
    gd_history: list[float] = field(default_factory=list)
    newton_history: list[float] = field(default_factory=list)
    sk_coef_diff: float = 0.0

    def features(self, applicant: Applicant) -> np.ndarray:
        """Başvurunun özellik vektörü x (boyut d)."""
        return self.fs.transform(self.fs.applicant_to_row(applicant))[0]

    def score(self, applicant: Applicant) -> RiskResult:
        """Başvurunun riskini ve riski en çok artıran etkenleri döndürür.

        Etkenin katkısı wⱼ·xⱼ: logit'e (dolayısıyla riske) eklediği pay.
        """
        x = self.features(applicant)
        prob = float(self.model.predict_proba(x[None, :])[0])
        contrib = self.model.w * x
        order = np.argsort(contrib)[::-1][: config.TOP_FACTORS]
        factors = [(self.fs.names[i], float(contrib[i])) for i in order if contrib[i] > 0]
        return RiskResult(
            probability=prob, threshold=self.tau, is_risky=prob >= self.tau, top_factors=factors
        )

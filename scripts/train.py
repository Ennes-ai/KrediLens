"""Modeli eğitir ve artifacts/model.pkl'ye kaydeder.

Akış: temizle → böl → özellik uzayı (yalnız eğitimden) → λ seçimi (doğrulama
log-loss) → GD ve Newton ile eğit → sklearn ile karşılaştır → τ seçimi
(doğrulama F1) → test metrikleri → kaydet.
"""

import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, recall_score, roc_auc_score

from kredilens import config
from kredilens.adapters.model_store import save_bundle
from kredilens.core.data import FeatureSpace, load_clean, split
from kredilens.core.model import LogReg, RiskBundle, best_threshold


def main() -> None:
    """Eğitimi çalıştırır ve özet tabloyu yazdırır."""
    sys.stdout.reconfigure(encoding="utf-8")  # Windows konsolu (cp1254) λ, ‖ gibi harfleri bilmez
    df = load_clean(config.DATA_PATH)
    train, val, test = split(df)
    fs = FeatureSpace().fit(train)
    X_tr, X_va, X_te = (fs.transform(part) for part in (train, val, test))
    y_tr, y_va, y_te = (part[config.TARGET].to_numpy(float) for part in (train, val, test))

    # 1) λ seçimi: doğrulama kaybı en düşük olan
    val_losses = {
        lam: log_loss(y_va, LogReg(lam).fit_newton(X_tr, y_tr).predict_proba(X_va))
        for lam in config.LAMBDA_GRID
    }
    lam = min(val_losses, key=val_losses.get)

    # 2) Aynı problemi iki yöntemle çöz
    gd = LogReg(lam).fit_gd(X_tr, y_tr)
    newton = LogReg(lam).fit_newton(X_tr, y_tr)
    sk = LogisticRegression(alpha=lam * len(y_tr), tol=1e-10, max_iter=2000).fit(X_tr, y_tr)
    sk_diff = float(np.abs(newton.w - sk.coef_[0]).max())

    # 3) Eşik doğrulamada, metrikler testte
    tau = best_threshold(newton.predict_proba(X_va), y_va)
    p_te = newton.predict_proba(X_te)
    pred = p_te >= tau
    metrics = {
        "lambda": lam,
        "tau": tau,
        "auc": roc_auc_score(y_te, p_te),
        "f1": f1_score(y_te, pred),
        "accuracy": accuracy_score(y_te, pred),
        "recall": recall_score(y_te, pred),
        "n_train": len(y_tr),
        "n_test": len(y_te),
    }

    # 4) Kıyas: ağaç tabanlı modeller (açıklanabilirlikten vazgeçersek ne kazanırız?)
    rf = RandomForestClassifier(n_estimators=300, random_state=config.SEED, n_jobs=-1)
    hgb = HistGradientBoostingClassifier(random_state=config.SEED)
    metrics["auc_random_forest"] = roc_auc_score(y_te, rf.fit(X_tr, y_tr).predict_proba(X_te)[:, 1])
    metrics["auc_hist_gb"] = roc_auc_score(y_te, hgb.fit(X_tr, y_tr).predict_proba(X_te)[:, 1])

    bundle = RiskBundle(
        fs=fs,
        model=newton,
        tau=tau,
        metrics=metrics,
        gd_history=gd.history,
        newton_history=newton.history,
        sk_coef_diff=sk_diff,
    )
    save_bundle(bundle)

    print(f"λ adayları (doğrulama log-loss): { {k: round(v, 4) for k, v in val_losses.items()} }")
    print(f"Seçilen λ = {lam}")
    print(f"GD: {len(gd.history)} adım, Newton: {len(newton.history)} adım")
    print(f"|w_GD − w_Newton|max = {np.abs(gd.w - newton.w).max():.2e}")
    print(f"|w_Newton − w_sklearn|max = {sk_diff:.2e}")
    for key in ("tau", "auc", "f1", "accuracy", "recall", "auc_random_forest", "auc_hist_gb"):
        print(f"{key:>18}: {metrics[key]:.4f}")
    print("\nAğırlıklar (z-skor ölçeğinde, + riski artırır):")
    for name, w in sorted(zip(fs.names, newton.w, strict=True), key=lambda t: -abs(t[1])):
        print(f"  {name:<34} {w:+.3f}")
    print(f"\nKaydedildi: {config.MODEL_PATH}")


if __name__ == "__main__":
    main()

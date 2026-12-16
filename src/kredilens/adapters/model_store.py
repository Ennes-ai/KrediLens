"""Eğitilmiş modeli diske yazar / okur (pickle).

Uyarı: pickle yalnız kendi ürettiğimiz dosyalar için güvenlidir; yüklenirken kod
çalıştırabilir. Başkasından gelen .pkl dosyasını yükleme.
"""

import pickle
from pathlib import Path

from kredilens import config
from kredilens.core.model import RiskBundle


def save_bundle(bundle: RiskBundle, path: Path = config.MODEL_PATH) -> None:
    """Paketi diske yazar; klasör yoksa oluşturur."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(bundle, f)


def load_bundle(path: Path = config.MODEL_PATH) -> RiskBundle:
    """Paketi okur. Dosya yoksa ne yapılacağını söyleyerek hemen durur (fail fast)."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} bulunamadı. Önce modeli eğit: uv run python scripts/train.py"
        )
    with path.open("rb") as f:
        return pickle.load(f)  # noqa: S301 - yalnız kendi ürettiğimiz dosya

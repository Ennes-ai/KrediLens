"""Tüm ayarlar ve sabitler. Sihirli sayılar yalnız burada yaşar."""

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

log = logging.getLogger(__name__)

# --- Yollar ---
ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "credit_risk_dataset.csv"
KB_DIR = ROOT / "kb"
ARTIFACTS_DIR = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.pkl"
CACHE_DIR = ROOT / ".cache" / "llm"
ENV_FILE = ROOT / ".env"

# --- Veri ---
SEED = 42
SPLIT = (0.70, 0.15, 0.15)  # eğitim / doğrulama / test
LEAKY_COLUMNS = ("loan_grade", "loan_int_rate", "loan_percent_income")  # sızıntı: modele girmez
TARGET = "loan_status"
MAX_AGE = 100
MAX_EMP_LENGTH = 60

# --- Karşı-olgusal ---
CF_EPS = 0.05  # eşiğin ne kadar altına inilecek (logit uzayında pay)
# Değiştirilebilir alanların sınırları. Oran: yeni/eski; yıl: eklenen süre.
CF_AMOUNT_MIN_RATIO = 0.2  # tutar en fazla %80 azaltılabilir, artırılamaz
CF_INCOME_MAX_RATIO = 1.5  # gelir en fazla %50 artırılabilir, azaltılamaz
CF_MAX_EXTRA_YEARS = 5.0  # çalışma süresi ve kredi geçmişi en fazla +5 yıl
CF_TOL = 1e-9
CF_MIN_SHARE = 0.05  # gereken düşüşün %5inden azını taşıyan değişiklik önerilmez

# --- Ajan ve RAG ---
MAX_TOOL_CALLS = 5
RAG_MIN_SCORE = 0.17  # 18 belgelik kb ve dolgu kelimesi ayıklamasıyla ayarlandı (16 Ara)
RAG_TOP_K = 3
HISTORY_TURNS = 6  # LLM'e gönderilen son sohbet mesajı sayısı
KB_SNIPPET_CHARS = 300  # şablon cevapta bilgi tabanından alıntı uzunluğu

# --- Risk modeli ---
LAMBDA_GRID = (1e-4, 1e-3, 1e-2, 1e-1)  # L2 ceza adayları, doğrulamada seçilir
TOP_FACTORS = 3  # açıklamada gösterilen en etkili özellik sayısı

# --- Doğrulayıcı ---
VALIDATOR_REL_TOL = 0.01  # yuvarlama payı: %1 göreli fark kabul
VALIDATOR_ABS_TOL = 0.05  # küçük sayılar için mutlak pay

# --- LLM bağlantısı ---
DEFAULT_MODEL = "gemini-3.5-flash-lite"
RETRY_DELAYS = (1, 2, 4)  # saniye: üstel geri çekilme (exponential backoff)
LLM_TIMEOUT_S = 20


@dataclass(frozen=True)
class Settings:
    """Ortamdan okunan ayarlar. Anahtar repr'de görünmez."""

    gemini_api_key: str | None = field(repr=False)
    gemini_model: str
    llm_provider: str  # "gemini" | "offline"
    key_source: str  # "sistem" | ".env" | "yok"
    model_path: Path = MODEL_PATH
    kb_dir: Path = KB_DIR
    rag_min_score: float = RAG_MIN_SCORE
    cache_dir: Path = CACHE_DIR


def load_settings(env_file: Path | None = ENV_FILE) -> Settings:
    """Ayarları okur: önce projenin `.env`'si, yoksa sistem ortam değişkenleri.

    `.env` sistemin önüne geçer (override): sistemde eski bir anahtar kalmış olabilir.

    Args:
        env_file: Okunacak `.env` dosyası; `None` ise yalnız sistem ortamı kullanılır.

    Returns:
        Değişmez `Settings` nesnesi. Anahtar yoksa sağlayıcı "offline" olur.
    """
    file_values = dotenv_values(env_file) if env_file and env_file.exists() else {}

    def read(name: str) -> tuple[str | None, str]:
        if file_values.get(name):
            return file_values[name], ".env"
        if os.environ.get(name):
            return os.environ[name], "sistem"
        return None, "yok"

    key, key_source = read("GEMINI_API_KEY")
    model = read("GEMINI_MODEL")[0] or DEFAULT_MODEL
    provider = (read("LLM_PROVIDER")[0] or "gemini").lower()
    if not key:
        provider = "offline"  # anahtar yoksa B planı: kural tabanlı istemci

    log.info("LLM sağlayıcı=%s model=%s anahtar kaynağı=%s", provider, model, key_source)
    return Settings(
        gemini_api_key=key, gemini_model=model, llm_provider=provider, key_source=key_source
    )

"""Montaj (composition root): fişlerin takıldığı tek yer.

Sınıflar bağımlılıklarını kendileri yaratmaz, parametre olarak alır (dependency
injection). Hangi LLM, hangi arama, hangi model dosyası kullanılacağına yalnız
burası karar verir. Unity benzetmesi: Inspector'da alanlara bileşen sürüklemek.
"""

from dataclasses import dataclass

from kredilens.adapters.caching_client import CachingClient
from kredilens.adapters.fallback_client import FallbackClient
from kredilens.adapters.gemini_client import GeminiClient
from kredilens.adapters.model_store import load_bundle
from kredilens.adapters.offline_client import OfflineClient
from kredilens.adapters.tfidf_retriever import TfidfRetriever
from kredilens.agent.agent import Agent
from kredilens.agent.ports import LLMClient, Retriever
from kredilens.agent.tools import Toolbox
from kredilens.config import Settings
from kredilens.core.model import RiskBundle
from kredilens.core.rag import load_chunks
from kredilens.domain import Applicant


@dataclass
class Resources:
    """Uygulama açılışında bir kez yüklenen ağır parçalar."""

    bundle: RiskBundle
    retriever: Retriever


def load_resources(settings: Settings) -> Resources:
    """Modeli ve bilgi tabanını yükler; biri eksikse hemen ve net mesajla durur."""
    bundle = load_bundle(settings.model_path)
    retriever = TfidfRetriever(load_chunks(settings.kb_dir), min_score=settings.rag_min_score)
    return Resources(bundle=bundle, retriever=retriever)


def build_llm(settings: Settings) -> LLMClient:
    """Anahtar varsa: önbellekli Gemini, olmazsa Offline. Yoksa yalnız Offline."""
    if settings.llm_provider == "offline" or not settings.gemini_api_key:
        return OfflineClient()
    gemini = GeminiClient(model=settings.gemini_model, api_key=settings.gemini_api_key)
    cached = CachingClient(gemini, settings.cache_dir, namespace=settings.gemini_model)
    return FallbackClient([cached, OfflineClient()])


def build_agent(
    settings: Settings,
    applicant: Applicant,
    resources: Resources | None = None,
    llm: LLMClient | None = None,
) -> Agent:
    """Bir başvuru için hazır ajan. Streamlit kaynakları ve LLM'i önbellekten verebilir."""
    resources = resources or load_resources(settings)
    toolbox = Toolbox(resources.bundle, resources.retriever, applicant)
    return Agent(toolbox, llm or build_llm(settings))

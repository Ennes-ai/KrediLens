"""E5: bilgi tabanı okuma/parçalama ve TF-IDF arama testleri."""

from pathlib import Path

import pytest

from kredilens import config
from kredilens.adapters.tfidf_retriever import TfidfRetriever
from kredilens.agent.ports import Retriever
from kredilens.core.rag import load_chunks, normalize_tr

FIXTURE_KB = Path(__file__).parent / "fixtures" / "kb"


@pytest.fixture(scope="module")
def retriever() -> TfidfRetriever:
    return TfidfRetriever(load_chunks(FIXTURE_KB), min_score=config.RAG_MIN_SCORE)


def test_normalize_handles_turkish_dotted_and_dotless_i():
    assert normalize_tr("KREDİ IŞIK İçin") == "kredi ışık için"


def test_chunks_split_on_sections_and_keep_metadata():
    chunks = load_chunks(FIXTURE_KB)
    bgo = [c for c in chunks if c.id == "borc_gelir_orani"]
    assert len(bgo) == 3  # üç "##" bölümü
    assert all(c.title == "Borç/Gelir Oranı" and c.source == "veri sözlüğü" for c in bgo)
    assert all("Borç/Gelir Oranı" in c.text for c in bgo)  # başlık her parçada


def test_document_without_sections_is_one_chunk():
    chunks = [c for c in load_chunks(FIXTURE_KB) if c.id == "temerrut_kaydi"]
    assert len(chunks) == 1
    assert "kaynak:" not in chunks[0].text


def test_missing_kb_dir_fails_fast(tmp_path):
    with pytest.raises(FileNotFoundError, match="kb"):
        load_chunks(tmp_path / "kb")


def test_empty_kb_dir_fails_fast(tmp_path):
    (tmp_path / "kb").mkdir()
    with pytest.raises(FileNotFoundError, match=r"\.md"):
        load_chunks(tmp_path / "kb")


def test_document_without_source_line_rejected(tmp_path):
    (tmp_path / "x.md").write_text("# Başlık\nmetin\n", encoding="utf-8")
    with pytest.raises(ValueError, match="kaynak"):
        load_chunks(tmp_path)


def test_retriever_satisfies_port(retriever):
    assert isinstance(retriever, Retriever)


def test_finds_debt_to_income(retriever):
    hits = retriever.search("borç gelir oranı nedir")
    assert hits[0].id == "borc_gelir_orani"
    assert hits[0].score >= config.RAG_MIN_SCORE


def test_finds_default_record_with_uppercase_query(retriever):
    assert retriever.search("GEÇMİŞTE TEMERRÜT KAYDIM VAR")[0].id == "temerrut_kaydi"


def test_one_hit_per_document(retriever):
    hits = retriever.search("kredi riski nasıl etkilenir", k=3)
    assert len({h.id for h in hits}) == len(hits)


def test_results_sorted_by_score(retriever):
    scores = [h.score for h in retriever.search("kredi geçmişi ve borç", k=3)]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.parametrize(
    "query", ["futbol maçı kaç kaç bitti", "en iyi pizza tarifi", "", "hava nasıl", "ne mi?"]
)
def test_out_of_scope_returns_empty(retriever, query):
    assert retriever.search(query) == []


def test_stopwords_removed_before_matching():
    from kredilens.adapters.tfidf_retriever import strip_stopwords

    assert (
        strip_stopwords("Borç gelir oranı NEDİR, nasıl hesaplanır?")
        == "borç gelir oranı hesaplanır"
    )


# --- Gerçek bilgi tabanı (kb/) ---

needs_kb = pytest.mark.skipif(not any(config.KB_DIR.glob("*.md")), reason="kb/ henüz boş")
REAL_QUERIES = {
    "borç gelir oranı nedir": "borc_gelir_orani",
    "kredi tutarı riski nasıl etkiler": "kredi_tutari",
    "gelirim düşük, sorun mu": "yillik_gelir",
    "kredi geçmişi neden önemli": "kredi_gecmisi",
    "geçmişte temerrüt kaydım var": "temerrut_kaydi",
    "çalışma sürem kısa": "calisma_suresi",
    "kirada oturmak riski artırır mı": "ev_durumu",
    "kredi amacı neden önemli": "kredi_amaci",
    "yaşım riski etkiler mi": "yas",
    "temerrüt nedir": "temerrut",
    "risk skoru nasıl hesaplanıyor": "risk_skoru_nasil_hesaplanir",
    "eşik neden yüzde 38": "risk_esigi",
    "önerileri nasıl buluyorsun": "degisiklik_onerisi",
    "model ne kadar güvenilir, sınırları ne": "modelin_sinirlari",
    "bu bir banka kararı mı": "bu_arac_ne_degildir",
    "kredi notumu nasıl yükseltirim": "kredi_notu",
    "cayma hakkı var mı": "tuketici_kredisi_haklari",
    "erken ödeme yapabilir miyim": "tuketici_kredisi_haklari",
    "verilerim nereye gidiyor, KVKK": "etik_ve_veri_gizliligi",
}


@pytest.fixture(scope="module")
def real_retriever() -> TfidfRetriever:
    return TfidfRetriever(load_chunks(config.KB_DIR), min_score=config.RAG_MIN_SCORE)


@needs_kb
@pytest.mark.parametrize(("query", "expected"), REAL_QUERIES.items())
def test_real_kb_finds_right_document(real_retriever, query, expected):
    hits = real_retriever.search(query)
    assert hits and hits[0].id == expected


@needs_kb
@pytest.mark.parametrize(
    "query",
    [
        "futbol maçı kaç kaç bitti",
        "en iyi pizza tarifi",
        "hava nasıl",
        "bugün ne giysem",
        "python nasıl öğrenilir",
        "bitcoin alayım mı",
        "istanbul nüfusu kaç",
    ],
)
def test_real_kb_out_of_scope_returns_empty(real_retriever, query):
    assert real_retriever.search(query) == []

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


@pytest.mark.parametrize("query", ["futbol maçı kaç kaç bitti", "en iyi pizza tarifi", ""])
def test_out_of_scope_returns_empty(retriever, query):
    assert retriever.search(query) == []


@pytest.mark.skipif(not any(config.KB_DIR.glob("*.md")), reason="kb/ henüz boş")
def test_real_kb_loads_and_answers():
    real = TfidfRetriever(load_chunks(config.KB_DIR), min_score=config.RAG_MIN_SCORE)
    assert real.search("futbol maçı kaç kaç bitti") == []

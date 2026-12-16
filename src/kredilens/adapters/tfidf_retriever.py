"""TF-IDF ile bilgi tabanı araması (`Retriever` portunun adaptörü).

TF-IDF: bir parçada sık geçen ama tüm parçalarda nadir olan n-gramlar yüksek
ağırlık alır. `char_wb` (kelime içi karakter 3–5'lileri) Türkçenin ekleri için
iyidir: "kredimi", "krediler", "kredinin" hepsi "kred" n-gramını paylaşır.
Benzerlik = iki vektör arasındaki açının kosinüsü (0 ilgisiz, 1 aynı).
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from kredilens import config
from kredilens.core.rag import normalize_tr
from kredilens.domain import Chunk


class TfidfRetriever:
    """Parçaları bir kez vektörleştirir, her sorguda kosinüs benzerliğiyle sıralar."""

    def __init__(self, chunks: list[Chunk], min_score: float = config.RAG_MIN_SCORE) -> None:
        """Args: chunks: aranacak parçalar; min_score: bunun altı "bulunamadı" sayılır."""
        self.chunks = chunks
        self.min_score = min_score
        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), preprocessor=normalize_tr
        )
        self.matrix = self.vectorizer.fit_transform([c.text for c in chunks])

    def search(self, query: str, k: int = config.RAG_TOP_K) -> list[Chunk]:
        """En benzer en fazla k belgeyi döndürür; her belgeden yalnız en iyi parça.

        Eşiğin altındaki sonuçlar atılır: ilgisiz bir parçayı LLM'e vermek
        halüsinasyonu teşvik eder, "bilmiyorum" demek daha güvenlidir.
        """
        if not query.strip():
            return []
        scores = cosine_similarity(self.vectorizer.transform([query]), self.matrix)[0]
        best: dict[str, Chunk] = {}
        for chunk, score in zip(self.chunks, scores, strict=True):
            if score < self.min_score:
                continue
            if chunk.id not in best or score > best[chunk.id].score:
                best[chunk.id] = Chunk(
                    chunk.id, chunk.title, chunk.source, chunk.text, float(score)
                )
        return sorted(best.values(), key=lambda c: c.score, reverse=True)[:k]

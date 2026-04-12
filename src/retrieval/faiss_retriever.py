import logging
from pathlib import Path
from typing import List
from sentence_transformers import SentenceTransformer
from src.vector_store.faiss_index import FAISSIndex
from src.pipeline.state import ChunkResult

logger = logging.getLogger(__name__)


class FAISSRetriever:
    def __init__(
        self,
        index_path: str,
        embedding_model: str,
        device: str = "cpu",
        top_k: int = 50,
    ):
        self.index = FAISSIndex.load(index_path)
        self.embedder = SentenceTransformer(
            embedding_model, device=device, trust_remote_code=True
        )
        self.top_k = top_k
        logger.info(f" FAISS Retriever готов: {Path(index_path).name}")

    def retrieve(self, query: str) -> List[ChunkResult]:
        query_emb = self.embedder.encode([query], normalize_embeddings=True)[0]
        raw_results = self.index.search(query_emb, k=self.top_k)

        chunks = []
        for score, meta in raw_results:
            # Убедитесь, что при построении индекса в metadata_store попадало поле 'text'
            text = meta.get("text", meta.get("chunk_text", ""))
            chunks.append(ChunkResult(text=text, metadata=meta, score=float(score)))
        return chunks

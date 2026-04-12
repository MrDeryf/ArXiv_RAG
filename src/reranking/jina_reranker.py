import logging
from typing import List
from sentence_transformers import CrossEncoder
from src.pipeline.state import ChunkResult

logger = logging.getLogger(__name__)

class JinaReranker:
    def __init__(self, model_name: str = "jinaai/jina-reranker-v1-turbo-en", top_k: int = 10, device: str = "cpu"):
        self.model = CrossEncoder(model_name, device=device, trust_remote_code=True)
        self.top_k = top_k
        logger.info(f" Jina Reranker готов: {model_name}")

    def rerank(self, query: str, chunks: List[ChunkResult]) -> List[ChunkResult]:
        if not chunks:
            return []
        
        # CrossEncoder ожидает пары [query, passage]
        pairs = [[query, c.text[:2000]] for c in chunks]  # обрезка под лимит токенов
        scores = self.model.predict(pairs, show_progress_bar=False)
        
        scored = [
            ChunkResult(text=c.text, metadata=c.metadata, score=float(s))
            for c, s in zip(chunks, scores)
        ]
        scored.sort(key=lambda x: x.score, reverse=True)
        return scored[:self.top_k]
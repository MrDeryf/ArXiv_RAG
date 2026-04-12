from typing import TypedDict, List, Dict, Any, Optional
from pydantic import BaseModel

class ChunkResult(BaseModel):
    text: str
    metadata: Dict[str, Any]
    score: float

class RAGState(TypedDict):
    query: str
    retrieved_chunks: List[ChunkResult]
    reranked_chunks: List[ChunkResult]
    generated_response: str
    citations: List[Dict[str, str]]
    error: Optional[str]
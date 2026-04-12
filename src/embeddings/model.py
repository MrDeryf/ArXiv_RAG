import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from typing import List, Optional
import logging
from pathlib import Path
import json
from tqdm import tqdm

logger = logging.getLogger(__name__)

class EmbeddingModel:
    """Обёртка над jina-embeddings-v5-text-nano для пакетной генерации"""
    
    def __init__(self, model_name: str = "jinaai/jina-embeddings-v5-text-nano", 
                 device: Optional[str] = None,
                 normalize: bool = True):
        """
        Args:
            model_name: название модели на HuggingFace
            device: 'cuda', 'cpu' или None (автовыбор)
            normalize: нормализовать ли эмбеддинги (важно для косинусного сходства)
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.normalize = normalize
        
        logger.info(f" Загрузка модели {model_name} на {self.device}...")
        self.model = SentenceTransformer(
            model_name,
            device=self.device
        )
        
        # Проверка размерности
        test_emb = self.model.encode(["test"], normalize_embeddings=normalize)
        self.embedding_dim = test_emb.shape[1]
        logger.info(f" Модель загружена. Размер эмбеддинга: {self.embedding_dim}")
    
    def encode_batch(self, texts: List[str], batch_size: int = 32, 
                     show_progress: bool = True) -> np.ndarray:
        """Генерация эмбеддингов для батча текстов"""
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=self.normalize,
            show_progress_bar=show_progress,
            convert_to_numpy=True
        )
        return embeddings.astype(np.float32)  # экономия памяти
    
    def encode_chunks_file(self, input_path: str, output_path: str, 
                          batch_size: int = 32, 
                          chunk_field: str = "text") -> int:
        """
        Потоковая генерация эмбеддингов для файлов в формате JSONL.
        Сохраняет результат в новый JSONL с полем 'embedding'.
        
        Returns:
            количество обработанных чанков
        """
        
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        processed = 0
        buffer_texts, buffer_chunks = [], []
        
        with open(input_path, 'r', encoding='utf-8') as fin, \
             open(output_file, 'w', encoding='utf-8') as fout:
            
            for line in tqdm(fin, desc=" Генерация эмбеддингов"):
                chunk = json.loads(line.strip())
                text = chunk.get(chunk_field, "")
                
                if not text or len(text.strip()) < 50:
                    continue
                
                buffer_texts.append(text)
                buffer_chunks.append(chunk)
                
                # Обработка батча
                if len(buffer_texts) >= batch_size:
                    embeddings = self.encode_batch(buffer_texts, batch_size=batch_size, show_progress=False)
                    for chunk, emb in zip(buffer_chunks, embeddings):
                        chunk['embedding'] = emb.tolist()  # serializable
                        fout.write(json.dumps(chunk, ensure_ascii=False) + '\n')
                        processed += 1
                    buffer_texts, buffer_chunks = [], []
            
            # Обработка остатка
            if buffer_texts:
                embeddings = self.encode_batch(buffer_texts, batch_size=batch_size, show_progress=False)
                for chunk, emb in zip(buffer_chunks, embeddings):
                    chunk['embedding'] = emb.tolist()
                    fout.write(json.dumps(chunk, ensure_ascii=False) + '\n')
                    processed += 1
        
        logger.info(f" Обработано {processed} чанков. Результат: {output_path}")
        return processed
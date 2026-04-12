from typing import List, Dict
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import json

from langchain_text_splitters import RecursiveCharacterTextSplitter
import logging

logger = logging.getLogger(__name__)

class LangChainChunker:
    """
    Простое и надёжное разбиение текста с помощью LangChain.
    Рекурсивно делит по логическим границам: абзацы → строки → предложения → слова.
    """
    
    def __init__(self, config: Dict):
        self.target_size = config['chunking']['target_chunk_size']
        self.overlap = int(self.target_size * config['chunking']['overlap_ratio'])
        self.min_chunk_size = config['chunking'].get('min_chunk_size', 100)
        
        # Инициализация сплиттера LangChain
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.target_size,
            chunk_overlap=self.overlap,
            length_function=len,  # считаем в символах (быстро, без загрузки токенизатора)
            separators=["\n\n", "\n", ". ", " ", ""],
            keep_separator=True
        )
        logger.info(f" Инициализирован RecursiveCharacterTextSplitter: "
                    f"chunk_size={self.target_size}, overlap={self.overlap}")

    def create_chunks(self, text: str, metadata: Dict) -> List[Dict]:
        if not text or len(text.strip()) < self.min_chunk_size:
            return []
        
        # Разбиение текста
        raw_chunks = self.splitter.split_text(text)
        
        # Фильтрация мелких фрагментов и добавление метаданных
        chunks = []
        for i, chunk_text in enumerate(raw_chunks):
            cleaned = chunk_text.strip()
            if len(cleaned) < self.min_chunk_size:
                continue
                
            chunks.append({
                'text': cleaned,
                'char_count': len(cleaned),
                'metadata': {
                    'paper_id': metadata.get('id'),
                    'title': metadata.get('title'),
                    'authors': metadata.get('authors'),
                    'categories': metadata.get('categories_list', []),
                    'published': metadata.get('first_published'),
                    'pdf_url': metadata.get('pdf_url'),
                    'chunk_index': i,
                    'total_chunks_in_paper': len(raw_chunks)
                }
            })
            
        return chunks
    


def process_chunks_batched(
    df: pd.DataFrame, chunker: LangChainChunker, output_path: str, batch_size: int = 100
):
    """Пакетная обработка статей с сохранением промежуточных результатов"""

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    total_chunks = 0
    processed = 0

    with open(output_file, "w", encoding="utf-8") as fout:
        # Обработка батчами
        for start in tqdm(range(0, len(df), batch_size), desc=" Статьи"):
            batch = df.iloc[start : start + batch_size]

            for _, row in batch.iterrows():
                chunks = chunker.create_chunks(row["full_text"], row.to_dict())

                for chunk in chunks:
                    fout.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                    total_chunks += 1

            processed += len(batch)

            # Опционально: прогресс
            if processed % 1000 == 0:
                print(
                    f"  Обработано {processed}/{len(df)} статей, чанков: {total_chunks}"
                )

    print(f" Всего создано {total_chunks} чанков из {len(df)} статей")
    print(f"Результат: {output_path}")

    return total_chunks

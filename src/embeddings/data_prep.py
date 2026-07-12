import json
import pandas as pd
from typing import List, Dict
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class TrainingDataPreparator:
    """Подготовка пар (query, positive_chunk) для контрастивного обучения"""

    def __init__(self, meta_path: str, chunks_path: str):
        self.meta_df = pd.read_json(meta_path)
        self.chunks_path = chunks_path

    def prepare_title_abstract_pairs(self) -> List[Dict]:
        """Пары: запрос = название статьи, позитив = аннотация"""
        pairs = []
        for _, row in self.meta_df.iterrows():
            if pd.notna(row.get("abstract")) and len(row["abstract"]) > 50:
                pairs.append(
                    {
                        "query": row["title"],
                        "positive": row["abstract"],
                        "negative": None,  # будем сэмплировать батчем
                        "source": "title_abstract",
                        "paper_id": row["id"],
                    }
                )
        logger.info(f" Создано {len(pairs)} пар title→abstract")
        return pairs

    def save_for_training(self, pairs: List[Dict], output_path: str):
        """Сохранение в формате для sentence-transformers trainer"""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            for pair in pairs:
                f.write(json.dumps(pair, ensure_ascii=False) + "\n")
        logger.info(f" Сохранено {len(pairs)} пар в {output_path}")

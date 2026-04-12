import json
import pandas as pd
from typing import Dict, Iterator
import yaml
import ijson


def load_config(config_path: str = "config.yaml") -> Dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_papers_metadata(path: str) -> pd.DataFrame:
    """Загрузка метаданных из JSONL"""
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return pd.DataFrame(records)


def stream_papers_text(path: str) -> Iterator[Dict[str, str]]:
    """Потоковая загрузка большого JSON-массива через ijson"""
    with open(path, "rb") as f:  # важно: 'rb' для ijson
        for item in ijson.items(f, "item"):
            yield {"id": item.get("id"), "full_text": item.get("full_text", "")}


def create_text_index(text_path: str) -> Dict[str, str]:
    """
    Создание словаря {id: full_text}
    """
    text_index = {}

    for item in stream_papers_text(text_path):
        if item["id"] and item["full_text"]:
            text_index[item["id"]] = item["full_text"]

    print(f"✅ Проиндексировано {len(text_index)} статей")

    return text_index


def merge_papers_batched(
    meta_df: pd.DataFrame,
    text_index: Dict[str, str],
) -> pd.DataFrame:
    """
    Объединение метаданных и текстов с фильтрацией.
    """
    print(" Объединение данных...")

    # Добавляем тексты через map (быстро для словаря)
    meta_df = meta_df.copy()
    meta_df["full_text"] = meta_df["id"].map(text_index)

    # Фильтрация
    meta_df = meta_df[
        (meta_df["full_text"].notna())
        & (meta_df["full_text"].str.len() > 100)
        & (~meta_df.get("is_empty", False))
    ].reset_index(drop=True)

    return meta_df


# if __name__ == "__main__":
#     papers = merge_papers_batched(load_papers_metadata("Data/papers_for_analysis.jsonl"), create_text_index("Data/papers_with_text.json"))

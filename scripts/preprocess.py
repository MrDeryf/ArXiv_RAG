import sys
from pathlib import Path

# Добавляем корень проекта в sys.path
PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import (  # noqa: E402
    load_config,
    load_papers_metadata,
    create_text_index,
    merge_papers_batched,
)
from src.data.chunking import LangChainChunker, process_chunks_batched  # noqa: E402
from pathlib import Path  # noqa: E402


def main():
    config = load_config()
    paths = config["paths"]

    # 1 Загрузка метаданных
    print(" Шаг 1: Загрузка метаданных...")
    meta_df = load_papers_metadata(paths["papers_meta"])
    print(f"   Загружено {len(meta_df)} записей")

    # 2️ Индексация текстов (с сохранением для повторного использования)
    text_index = create_text_index(paths["papers_text"])

    # 3️ Объединение данных
    print("\n Шаг 2: Объединение данных...")
    df = merge_papers_batched(meta_df, text_index)

    # 4️ Инициализация чанкера
    print("\n Шаг 3: Инициализация чанкера...")
    chunker = LangChainChunker(config)

    # 5️ Пакетная обработка
    output_chunks = Path(paths["output_dir"]) / "chunks_raw.jsonl"
    process_chunks_batched(
        df,
        chunker,
        output_path=str(output_chunks),
        batch_size=50,  # можно увеличить до 500, если память позволяет
    )

    print("\n Предобработка завершена!")
    return df, output_chunks


if __name__ == "__main__":
    df, chunks_path = main()

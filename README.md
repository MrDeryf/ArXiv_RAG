# ArXiv RAG Assistant

RAG-система для ответов на вопросы по научным статьям arXiv с указанием источников. Пользователь задаёт вопрос на естественном языке — система находит релевантные фрагменты статей, переранжирует их и генерирует ответ с цитированием (`[paper_id]`) и ссылками на PDF.

## Архитектура

Конвейер собран как граф на [LangGraph](https://github.com/langchain-ai/langgraph) и состоит из трёх узлов:

```
запрос
  │
  ▼
[retrieve]  FAISS-поиск по дообученному эмбеддеру      → top-50 чанков
  │
  ▼
[rerank]    CrossEncoder (Jina reranker)               → top-10 чанков
  │
  ▼
[generate]  LLM (Qwen2.5-3B-Instruct) через HF pipeline → ответ + цитаты
```

Ключевые компоненты:

| Слой | Файл | Что делает |
|------|------|-----------|
| Пайплайн | [src/pipeline/rag_pipeline.py](src/pipeline/rag_pipeline.py) | сборка и запуск LangGraph-графа, `ask()` / `stream_ask()` |
| Состояние | [src/pipeline/state.py](src/pipeline/state.py) | `RAGState`, `ChunkResult` |
| Retrieval | [src/retrieval/faiss_retriever.py](src/retrieval/faiss_retriever.py) | эмбеддинг запроса + поиск по FAISS |
| Vector store | [src/vector_store/faiss_index.py](src/vector_store/faiss_index.py) | построение/загрузка индексов FAISS (flat / hnsw / ivf) |
| Reranking | [src/reranking/jina_reranker.py](src/reranking/jina_reranker.py) | переранжирование через CrossEncoder |
| Generation | [src/generation/hf_generator.py](src/generation/hf_generator.py) | генерация ответа и сбор цитат |
| UI | [app_gradio_debug.py](app_gradio_debug.py) | Gradio-чат с логированием ошибок |

## Требования

- Python `>=3.13` (обязательно — часть зависимостей, например `pandas 3.x`, не ставится на более старые версии)
- Опционально CUDA-GPU (иначе всё работает на CPU, но генерация медленнее)

Основные зависимости: `sentence-transformers`, `faiss`, `transformers`, `torch`, `langgraph`, `gradio`.

## Установка

С pip (создайте окружение на Python 3.13):

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install sentence-transformers transformers torch langgraph gradio \
            langchain-text-splitters pyyaml ijson pandas faiss-cpu
```

Либо через Poetry: `poetry install` (тогда добавьте FAISS отдельно — `poetry add faiss-cpu`, для CUDA `faiss-gpu`).

> FAISS не указан в `pyproject.toml`, поэтому ставится отдельно (`faiss-cpu` / `faiss-gpu`).

## Данные и модели для запуска

Приложению нужны **готовый FAISS-индекс** и **дообученный эмбеддер**. Ожидаемая структура папки индекса (см. `FAISSIndex.save/load`):

```
<папка индекса>/
    index.faiss        # сам индекс FAISS
    metadata.jsonl     # метаданные чанков (text, paper_id, title, pdf_url, published)
    config.json        # embedding_dim, index_type, metric, ntotal
<папка эмбеддера>/     # дообученный SentenceTransformer (веса + конфиги)
```

Модели реранкера (`jinaai/jina-reranker-v1-turbo-en`) и генератора (`Qwen/Qwen2.5-3B-Instruct`) скачиваются с Hugging Face автоматически при первом запуске.

## Конфигурация

Все параметры — в [config.yaml](config.yaml): размеры чанков, модель эмбеддера, тип и параметры FAISS-индекса, `retrieve_k` / `rerank_k`, модель генератора, пути к данным.

Пути к данным для запуска задаются в секции `paths`:

```yaml
paths:
  index_dir: "Data/faiss_index_ivf"        # папка FAISS-индекса
  embedder_dir: "model/finetuned-embedder" # дообученный эмбеддер
```

При отсутствии GPU оставьте `embedding.device: "cpu"`. Модель генератора — валидный HF repo id (`generator.model: "Qwen/Qwen2.5-3B-Instruct"`).

## Запуск

```bash
# CLI-проверка одного запроса
python -m scripts.test_rag

# Веб-интерфейс (Gradio)
python app_gradio_debug.py
```

Gradio поднимет локальный сервер и (при `share=True`) публичную ссылку.

## Подготовка данных с нуля (офлайн)

Эти шаги нужны только для пересборки индекса — для запуска приложения они не требуются. Скрипты изначально писались под Kaggle, поэтому содержат абсолютные пути `/kaggle/...`, которые надо адаптировать.

```bash
# 1. Парсинг статей с arXiv и извлечение текста из PDF
#    Data_parsing/async_parsing.py, *.ipynb

# 2. Препроцессинг: объединение метаданных с текстами + чанкинг
python -m scripts.preprocess

# 3. Fine-tuning эмбеддера, генерация эмбеддингов, построение индексов
python -m scripts.finetune_and_embed

# 4. Сравнение типов индексов (flat / hnsw / ivf)
python -m scripts.compare_indexes

# 5. Оценка качества RAG
python -m scripts.evaluate_rag
```

## Структура проекта

```
ArXiv_RAG/
├── app_gradio_debug.py      # веб-интерфейс
├── config.yaml              # конфигурация
├── pyproject.toml           # зависимости (Poetry)
├── src/
│   ├── data/                # загрузка, чанкинг
│   ├── embeddings/          # fine-tuning эмбеддера (офлайн)
│   ├── vector_store/        # FAISS-индексы
│   ├── retrieval/           # поиск
│   ├── reranking/           # переранжирование
│   ├── generation/          # генерация ответов
│   └── pipeline/            # LangGraph-граф RAG
├── scripts/                 # офлайн-пайплайн (preprocess, finetune, eval)
├── Data_parsing/            # парсинг arXiv и EDA
└── assets/                  # результаты бенчмарков, графики
```

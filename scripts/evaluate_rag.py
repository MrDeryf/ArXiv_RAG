import pandas as pd
import json
import os
from pathlib import Path
from datasets import Dataset
from ragas import evaluate, RunConfig
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
import logging
from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
import gc, torch
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from src.pipeline.rag_pipeline import RAGPipeline
from src.data.loader import load_config

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def get_llm_judge():
    """LLM-судья, оптимизированный под RAGAS + HF API"""
    endpoint = HuggingFaceEndpoint(
        repo_id="Qwen/Qwen2.5-7B-Instruct",
        huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN"),
        task="conversational",
        temperature=0.05,  # Чуть ниже = стабильнее JSON
        max_new_tokens=1024,
        timeout=120,
    )
    return ChatHuggingFace(llm=endpoint)


def run_evaluation(dataset, metrics=None, output_path=None, max_workers=2):
    if metrics is None:

        metrics = [faithfulness, answer_relevancy, context_precision, context_recall]

    llm = get_llm_judge()
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cuda" if torch.cuda.is_available() else "cpu"},
    )

    run_config = RunConfig(
        timeout=180, max_workers=max_workers, max_retries=2, log_tenacity=True
    )

    print("\n" + "=" * 70)
    print("🚀 ЗАПУСК ОЦЕНКИ RAGAS")
    print("=" * 70)
    print(f"📦 Примеров: {len(dataset)}")
    print(f"📊 Метрики: {[m.name for m in metrics]}")
    print("=" * 70 + "\n")

    results = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=llm,
        embeddings=embeddings,
        run_config=run_config,
        raise_exceptions=False,
        show_progress=True,
    )

    # Преобразование в DataFrame
    try:
        df_results = results.to_pandas()
    except Exception:
        df_results = pd.DataFrame(results.scores)

    # RAGAS может вернуть как оригинальные имена, так и внутренние
    possible_question_cols = ["question", "user_input", "query"]
    possible_answer_cols = ["answer", "response", "generated_answer"]
    possible_context_cols = ["contexts", "retrieved_contexts", "context"]
    possible_gt_cols = ["ground_truth", "reference", "expected_answer"]

    def find_col(df, candidates):
        """Находит первую существующую колонку из списка кандидатов"""
        for col in candidates:
            if col in df.columns:
                return col
        return None

    question_col = find_col(df_results, possible_question_cols)
    answer_col = find_col(df_results, possible_answer_cols)
    context_col = find_col(df_results, possible_context_cols)
    gt_col = find_col(df_results, possible_gt_cols)

    # Определяем метрики: всё, что не текст/список и не в исключениях
    exclude_cols = set(
        possible_question_cols
        + possible_answer_cols
        + possible_context_cols
        + possible_gt_cols
    )
    metric_cols = [
        c
        for c in df_results.columns
        if c not in exclude_cols
        and df_results[c].dtype in ["float64", "float32", "int64"]
    ]

    if output_path:
        # Создаём чистый DataFrame с метриками
        metrics_only = df_results[metric_cols].copy()
        metrics_only.insert(0, "example_id", range(1, len(metrics_only) + 1))

        # Добавляем сводную строку со средними
        summary_row = {"example_id": "MEAN"}
        for col in metric_cols:
            mean_val = pd.to_numeric(df_results[col], errors="coerce").mean()
            summary_row[col] = f"{mean_val:.4f}" if not pd.isna(mean_val) else "N/A"
        metrics_only.loc[len(metrics_only)] = summary_row

        metrics_only.to_csv(output_path, index=False, encoding="utf-8-sig")
        print(f"💾 Чистые результаты сохранены: {output_path}")

    print(f"🔍 Найдены колонки: вопрос='{question_col}', метрики={metric_cols}")

    # 🎨 КРАСИВЫЙ ВЫВОД (безопасный)
    print("\n" + "=" * 70)
    print("📊 ДЕТАЛЬНЫЕ РЕЗУЛЬТАТЫ ПО ПРИМЕРАМ")
    print("=" * 70)

    for idx in range(min(len(df_results), 10)):  # Показываем максимум 10 примеров
        print(f"\n📝 Пример #{idx + 1}")
        print("-" * 70)

        # Вопрос (с проверкой)
        if question_col and question_col in df_results.columns:
            question = df_results.iloc[idx].get(question_col, "N/A")
            question_str = (
                str(question)[:100] + "..."
                if len(str(question)) > 100
                else str(question)
            )
            print(f"❓ Вопрос: {question_str}")
        else:
            print("❓ Вопрос: <не найден>")

        # Метрики
        for col in metric_cols:
            val = df_results.iloc[idx].get(col)
            if pd.isna(val) or val is None:
                status = "⚠️  NaN"
            elif isinstance(val, (int, float)) and val >= 0.8:
                status = f"✅ {val:.4f}"
            elif isinstance(val, (int, float)) and val >= 0.5:
                status = f"⚡ {val:.4f}"
            elif isinstance(val, (int, float)):
                status = f"❌ {val:.4f}"
            else:
                status = f"📝 {val}"
            print(f"  {col:25s}: {status}")

    # 📈 СВОДНАЯ ТАБЛИЦА
    print("\n" + "=" * 70)
    print("📈 СВОДНАЯ СТАТИСТИКА")
    print("=" * 70)
    print(f"\n{'Метрика':<25} {'Среднее':>10} {'Медиана':>10} {'Успешно':>12}")
    print("-" * 70)

    for col in metric_cols:
        values = pd.to_numeric(df_results[col], errors="coerce").dropna()
        if len(values) > 0:
            mean_val = values.mean()
            median_val = values.median()
            success_rate = f"{len(values)}/{len(df_results)}"

            indicator = "🟢" if mean_val >= 0.8 else "🟡" if mean_val >= 0.5 else "🔴"
            print(
                f"{indicator} {col:<23} {mean_val:>10.4f} {median_val:>10.4f} {success_rate:>12}"
            )
        else:
            print(f"⚠️  {col:<23} {'N/A':>10} {'N/A':>10} {'0/0':>12}")

    print("=" * 70 + "\n")


def generate_test_data_from_pipeline(
    rag_pipeline,
    test_questions: list,
    output_dir: str,
    max_contexts: int = 3,
    max_text_len: int = 2000,
):
    """Генерация тестового датасета с правильными именами колонок для RAGAS"""

    results = []

    for i, q in enumerate(test_questions):
        logger.info(f"🔄 Вопрос {i + 1}/{len(test_questions)}: {q[:80]}...")

        try:
            result = rag_pipeline.ask(q)

            chunks = result.get("used_chunks", [])
            retrieved_contexts = [
                str(c.text)[:max_text_len] for c in chunks[:max_contexts]
            ]

            results.append(
                {
                    "user_input": q,
                    "response": str(result.get("answer", ""))[:max_text_len],
                    "retrieved_contexts": retrieved_contexts,
                    "reference": "",
                }
            )

        except Exception as e:
            logger.warning(f"⚠️ Ошибка: {e}")
            continue

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    output_path = f"{output_dir}/ragas_dataset.jsonl"

    with open(output_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    logger.info(f"✅ Сгенерировано {len(results)} примеров → {output_path}")
    return results


def cleanup_memory():
    """Очистка памяти"""

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def main():
    import torch

    args = {
        "mode": 1,
        "data-dir": "/kaggle/working/evaluation",
        "output": "/kaggle/working/evaluation/results.csv",
    }

    try:
        if args["mode"] == 0:
            # Генерация тестовых данных через RAG-пайплайн
            config = load_config()
            rag = RAGPipeline(config)

            questions = [
                "How does policy sharing affect multi-agent reinforcement learning?",
            ]

            generate_test_data_from_pipeline(
                rag_pipeline=rag, test_questions=questions, output_dir=args["data-dir"]
            )

        elif args["mode"] == 1:
            # Оценка готового датасета
            dataset_path = f"{args['data-dir']}/ragas_dataset.jsonl"

            if not Path(dataset_path).exists():
                logger.error(f"❌ Файл не найден: {dataset_path}")
                logger.info("💡 Сначала запустите mode=0 для генерации данных")
                return

            # Загрузка датасета
            dataset = Dataset.from_json(dataset_path)
            logger.info(f"📦 Загружено {len(dataset)} примеров")

            # Полная оценка
            run_evaluation(
                dataset=dataset,
                output_path=args["output"],
                max_workers=4,
            )

    finally:
        cleanup_memory()


if __name__ == "__main__":
    main()

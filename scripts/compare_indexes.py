# scripts/benchmark_indexes.py
"""
Бенчмарк индексов FAISS: Flat как ground truth для оценки HNSW и IVF.
Метрики: Recall@100, Latency, Размер индекса.
"""

import numpy as np
import time
import pandas as pd
from pathlib import Path
from typing import List, Dict
import logging

from src.data.loader import load_config
from src.embeddings.model import EmbeddingModel
from src.vector_store.faiss_index import FAISSIndex


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def get_index_size_mb(index_dir: str) -> float:
    """Размер индекса в МБ"""
    total = sum(f.stat().st_size for f in Path(index_dir).rglob('*') if f.is_file())
    return total / (1024 * 1024)


def benchmark_single_query(
    query: str,
    model: EmbeddingModel,
    indexes: Dict[str, FAISSIndex],
    k: int = 100,
    n_runs: int = 3
) -> Dict[str, Dict]:
    """
    Бенчмарк одного запроса по всем индексам.
    
    Стратегия:
    1. Flat-индекс даёт "истинные" top-k результатов (по paper_id)
    2. Для HNSW/IVF считаем Recall@k = |retrieved ∩ flat| / k
    """
    # Кодирование запроса (один раз)
    query_emb = model.encode_batch([query])[0]
    
    results = {}
    
    # Сначала получаем "ground truth" от Flat
    flat_index = indexes.get('flat')
    if not flat_index:
        logger.warning(" Flat индекс не найден — пропускаем бенчмарк")
        return {}
    
    flat_results = flat_index.search(query_emb, k=k)
    flat_paper_ids = {meta.get('paper_id') for _, meta in flat_results if meta.get('paper_id')}
    
    # Тестируем каждый индекс
    for idx_name, index in indexes.items():
        # Замер времени (усреднение)
        latencies = []
        for _ in range(n_runs):
            start = time.perf_counter()
            retrieved = index.search(query_emb, k=k)
            latencies.append(time.perf_counter() - start)
        
        avg_latency_ms = np.mean(latencies) * 1000
        
        # Извлекаем paper_id результатов
        retrieved_paper_ids = {
            meta.get('paper_id') for _, meta in retrieved if meta.get('paper_id')
        }
        
        # Recall@k: доля совпадений с Flat
        if idx_name == 'flat':
            recall = 1.0  # Flat — эталон
        else:
            intersection = len(flat_paper_ids & retrieved_paper_ids)
            recall = intersection / k  # нормировка на k
        
        results[idx_name] = {
            'recall@k': recall,
            'latency_ms': avg_latency_ms,
            'retrieved_ids': retrieved_paper_ids  # для отладки
        }
    
    return results


def run_benchmark(
    config: dict,
    queries: List[str],
    k: int = 100,
    output_dir: Path = None
) -> pd.DataFrame:
    """
    Запуск бенчмарка для списка запросов.
    
    Returns:
        DataFrame со столбцами: [Индекс, Полнота, Время работы, Размер индекса]
    """
    if output_dir is None:
        output_dir = Path(config["paths"]["output_dir"])
    
    # Загрузка модели
    model = EmbeddingModel(
        model_name=config["embedding"]["model_name"],
        device=config["embedding"].get("device", "cpu")
    )
    
    # Загрузка индексов
    index_types = ["flat", "hnsw", "ivf"]
    indexes = {}
    
    for idx_type in index_types:
        idx_path = output_dir / f"faiss_index_{idx_type}"
        if idx_path.exists():
            indexes[idx_type] = FAISSIndex.load(str(idx_path))
            logger.info(f" Загружен индекс {idx_type.upper()}")
        else:
            logger.warning(f" Индекс не найден: {idx_path}")
    
    if 'flat' not in indexes:
        raise RuntimeError(" Flat индекс обязателен для бенчмарка (ground truth)")
    
    # Сбор результатов
    all_rows = []
    
    for query in queries:
        logger.info(f" Запрос: '{query[:50]}{'...' if len(query) > 50 else ''}'")
        
        query_results = benchmark_single_query(query, model, indexes, k=k)
        
        for idx_name, metrics in query_results.items():
            row = {
                'Запрос': query[:80],  # кратко для таблицы
                'Индекс': idx_name.upper(),
                'Полнота': metrics['recall@k'],
                'Время работы (мс)': round(metrics['latency_ms'], 2),
                'Размер индекса (МБ)': round(get_index_size_mb(str(output_dir / f'faiss_index_{idx_name}')), 1),
                'k': k
            }
            all_rows.append(row)
    
    # Создаём DataFrame
    df = pd.DataFrame(all_rows)
    
    # Сохранение
    output_path = output_dir / "benchmark_results.csv"
    df.to_csv(output_path, index=False, encoding='utf-8-sig')
    logger.info(f" Результаты сохранены: {output_path}")
    
    return df


def print_summary(df: pd.DataFrame):
    """Красивый вывод итоговой таблицы"""
    if df.empty:
        print(" Нет данных")
        return
    
    # Группировка по индексу (усреднение по запросам)
    summary = df.groupby('Индекс').agg({
        'Полнота': 'mean',
        'Время работы (мс)': 'mean',
        'Размер индекса (МБ)': 'first'
    }).round(2)
    
    print(f"\n{'='*70}")
    print(f" БЕНЧМАРК ИНДЕКСОВ (усреднено по {df['Запрос'].nunique()} запросам, k={df['k'].iloc[0]})")
    print(f"{'='*70}")
    print(f"{'Индекс':<8} {'Полнота':<12} {'Время (мс)':<15} {'Размер (МБ)':<12}")
    print(f"{'-'*8} {'-'*12} {'-'*15} {'-'*12}")
    
    for idx in ['FLAT', 'HNSW', 'IVF']:
        if idx in summary.index:
            row = summary.loc[idx]
            print(f"{idx:<8} {row['Полнота']:.3f}      {row['Время работы (мс)']:<15.2f} {row['Размер индекса (МБ)']:<12.1f}")
    
    print(f"{'='*70}\n")



def main():
    config = load_config()
    output_dir = Path("/kaggle/working")
    
    # Тестовые запросы
    queries = [
        "multi-agent reinforcement learning",
        "policy sharing in dynamical systems",
        "genetic algorithms for optimization",
        "neural network training methods",
        "transfer learning in deep networks"
    ]
    
    print(f" Бенчмарк индексов: k=100, Flat как ground truth\n")
    
    # Запуск
    df = run_benchmark(config, queries, k=100, output_dir=output_dir)
    
    # Вывод
    print_summary(df)
    
    return df


main()
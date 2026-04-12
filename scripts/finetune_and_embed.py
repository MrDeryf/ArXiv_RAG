
import logging
from pathlib import Path
import sys
from typing import Dict
# Добавляем корень проекта в sys.path
PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import load_config  # noqa: E402
from src.embeddings.model import EmbeddingModel  # noqa: E402
from src.embeddings.trainer import ContrastiveTrainer  # noqa: E402
from src.embeddings.data_prep import TrainingDataPreparator  # noqa: E402
from src.vector_store.faiss_index import FAISSIndex  # noqa: E402

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def prepare_training_data(config: dict, output_dir: Path) -> str:
    """Подготовка пар (query, positive) для контрастивного обучения"""
    logger.info(" Подготовка тренировочных данных...")

    preparator = TrainingDataPreparator(
        meta_path=config["paths"]["papers_abstracts"],
        chunks_path=config["paths"]["output_dir"] + "/chunks_raw.jsonl",
    )

    # 1. Пары title → abstract (базовые)
    pairs = preparator.prepare_title_abstract_pairs()
    logger.info(f" Title-> Abstract пары: {len(pairs)}")

    # 2. Опционально: синтетические вопросы через LLM
    if config.get("finetune", {}).get("use_synthetic_questions", False):
        # Здесь можно подключить Ollama или другой LLM-клиент
        # pairs += preparator.prepare_synthetic_questions(llm_client, sample_chunks=500)
        logger.info(" Синтетические вопросы пропущены (настройте llm_client)")

    # 3. Сохранение
    output_path = output_dir / "training_pairs.jsonl"
    preparator.save_for_training(pairs, str(output_path))

    return str(output_path)

def debug_model_gradients(model):
    """Проверка, что модель готова к обучению"""
    import torch
    
    print(" Диагностика модели:")
    
    # 1. Режим обучения
    print(f"  model.training: {model.training}")  # должно быть True
    
    # 2. Параметры с градиентами
    params_with_grad = sum(p.requires_grad for p in model.parameters())
    total_params = sum(1 for _ in model.parameters())
    print(f"  Параметры с grad: {params_with_grad}/{total_params}")
    
    # 3. Тестовый форвард
    try:
        test_input = {"input_ids": torch.randint(0, 1000, (2, 10)), 
                     "attention_mask": torch.ones(2, 10, dtype=torch.long)}
        output = model(test_input)
        emb = output["sentence_embedding"] if isinstance(output, dict) else output
        print(f"  Форвард прошёл, embedding shape: {emb.shape}")
        print(f"  requires_grad: {emb.requires_grad}")
    except Exception as e:
        print(f"  Ошибка форварда: {e}")
    
    # 4. Проверка первого слоя
    first_param = next(model.parameters())
    print(f"  Первый параметр requires_grad: {first_param.requires_grad}")

def finetune_embedding_model(
    config: dict, training_data_path: str, output_dir: Path
) -> str:
    """Дообучение эмбеддера и сохранение модели"""
    logger.info("Fine-tuning эмбеддера...")

    ft_config = config["finetune"]
    trainer = ContrastiveTrainer(
        base_model_name=config["embedding"]["model_name"],
        output_dir=str(output_dir / "models"),
    )

    #debug_model_gradients(trainer.model)

    train_examples = trainer.load_training_pairs(training_data_path)

    trained_model_path = trainer.train(
        train_examples=train_examples,
        epochs=ft_config.get("epochs", 3),
        batch_size=ft_config.get("batch_size", 32),
        learning_rate=float(ft_config.get("learning_rate", 2e-5)),
        warmup_steps=ft_config.get("warmup_steps", 100),
        output_model_name="finetuned-embedder",
    )

    logger.info(f"Модель сохранена: {trained_model_path}")
    return trained_model_path


def generate_embeddings_with_model(
    model_path: str, config: dict, output_dir: Path
) -> str:
    """Генерация эмбеддингов для всех чанков через fine-tuned модель"""
    logger.info(" Генерация эмбеддингов для всех чанков...")

    model = EmbeddingModel(
        model_name=model_path,  # Загружаем fine-tuned модель
        device=config["embedding"].get("device"),
        normalize=config["embedding"].get("normalize", True),
    )

    output_path = output_dir / "chunks_with_embeddings.jsonl"

    model.encode_chunks_file(
        input_path=config["paths"]["output_dir"]+ "/chunks_raw.jsonl",
        output_path=str(output_path),
        batch_size=config["embedding"]["batch_size"],
    )

    return str(output_path)


def build_faiss_index(config: dict, embeddings_path: str, output_dir: Path) -> Dict[str, str]:
    """
    Построение и сохранение НЕСКОЛЬКИХ векторных индексов для сравнения.
    
    Создаёт индексы: flat, hnsw, ivf в отдельных поддиректориях.
    
    Returns:
        dict: {index_type: path_to_index_directory}
    """
    logger.info("🏗️ Построение векторных индексов (flat, hnsw, ivf)...")
    
    faiss_config = config["faiss"]
    embedding_config = config["embedding"]
    
    embedding_dim = embedding_config["embedding_dim"]
    metric = faiss_config["metric"]
    
    # Типы индексов для создания
    index_types = faiss_config.get("index_types", ["flat", "hnsw", "ivf"])
    
    results = {}
    
    for index_type in index_types:
        logger.info(f"\n🔹 Создание индекса: {index_type.upper()}")
        
        # Создаём экземпляр индекса
        index = FAISSIndex(
            embedding_dim=embedding_dim,
            index_type=index_type,
            metric=metric,
        )
        
        # === Сбор параметров для каждого типа индекса ===
        build_params = {
            "embeddings_path": embeddings_path,
            # Общие параметры
            "batch_size": faiss_config.get("batch_size", 10000),
        }
        
        # Параметры HNSW
        if index_type == "hnsw" or "hnsw" in index_types:
            build_params.update({
                "hnsw_m": faiss_config.get("hnsw_m", 32),
                "hnsw_ef_construction": faiss_config.get("hnsw_ef_construction", 200),
                "hnsw_ef_search": faiss_config.get("hnsw_ef_search", 50),
            })
        
        # Параметры IVF
        if index_type == "ivf" or "ivf" in index_types:
            build_params.update({
                "ivf_nlist": faiss_config.get("ivf_nlist", 100),
                "ivf_nprobe": faiss_config.get("ivf_nprobe", 10),
                "ivf_train_sample": faiss_config.get("ivf_train_sample", 50000),
            })
        
        try:
            # Построение индекса
            index.build_index(**build_params)
            
            # Сохранение в отдельную директорию
            index_dir = output_dir / f"faiss_index_{index_type}"
            index.save(str(index_dir))
            
            logger.info(f"✅ Индекс {index_type.upper()} сохранён: {index_dir}")
            
        except Exception as e:
            import traceback
            logger.error(f"❌ Ошибка при создании индекса {index_type}: {e}")
            logger.error(traceback.format_exc())
            continue
    
    # Сводка
    logger.info(f"\n📊 Итоги: создано {len(results)} индексов из {len(index_types)}")
    for idx_type, path in results.items():
        logger.info(f"   {idx_type.upper():6s} → {path}")
    
    return results


def main(skip_finetune: bool = False, skip_embeddings: bool = False, skip_index: bool = False):
    """
    Главный пайплайн.

    Args:
        skip_finetune: пропустить fine-tuning, использовать базовую модель
        skip_index: остановиться после генерации эмбеддингов
    """
    config = load_config()
    output_dir = Path(config["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # === Этап 1: Подготовка данных ===
    training_data_path = "/kaggle/input/datasets/fedorshadaev/arxivdata/training_pairs.jsonl"

    # === Этап 2: Fine-tuning (опционально) ===
    if skip_finetune:
        logger.info("Fine-tuning пропущен. Используем базовую модель.")
        model_path = config["embedding"]["model_name"]
    else:
        model_path = finetune_embedding_model(config, training_data_path, Path("/kaggle/working/"))

    # === Этап 3: Генерация эмбеддингов ===
    if skip_embeddings:
        print("Создание новых эмбеддингов пропущено")
        embeddings_path = "/kaggle/working/chunks_with_embeddings.jsonl"
    else:
        embeddings_path = generate_embeddings_with_model(model_path, config, Path("/kaggle/working/"))

    # === Этап 4: Построение индексов ===
    if not skip_index:
        index_paths = build_faiss_index(config, embeddings_path, Path("/kaggle/working/"))
        
        # index_paths = {"flat": "...", "hnsw": "...", "ivf": "..."}
        logger.info(f"🎉 Пайплайн завершён! Созданы индексы:")
        for idx_type, path in index_paths.items():
            logger.info(f"   {idx_type.upper()}: {path}")
    else:
        index_paths = {}
        logger.info("⏭️ Построение индексов пропущено.")
    
    return {
        "model_path": model_path,
        "embeddings_path": embeddings_path,
        "index_paths": index_paths,  # ← словарь вместо одной строки
    }


results = main(skip_finetune=True, skip_embeddings=True, skip_index=False)
print(f"\n Результаты: {results}")

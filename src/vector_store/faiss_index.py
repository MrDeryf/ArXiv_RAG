import faiss
import numpy as np
import json
import logging
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from tqdm import tqdm

logger = logging.getLogger(__name__)

class FAISSIndex:
    """Управление векторным индексом FAISS с поддержкой HNSW/IVF"""
    
    def __init__(self, embedding_dim: int, 
                 index_type: str = "hnsw",  # "flat", "hnsw", "ivf"
                 metric: str = "ip"):  # "ip" для косинусного (после нормализации)
        """
        Args:
            embedding_dim: размерность векторов
            index_type: тип индекса FAISS
            metric: 'ip' (inner product) или 'l2'
        """
        self.embedding_dim = embedding_dim
        self.metric = metric
        self.index_type = index_type
        self.index = None
        self.metadata_store = []  # список метаданных по индексам
        
        # Выбор меры расстояния
        self.metric_faiss = faiss.METRIC_INNER_PRODUCT if metric == "ip" else faiss.METRIC_L2

    
    def _prepare_embedding(self, chunk: dict) -> np.ndarray:
        """Подготовка эмбеддинга из чанка: извлечение + нормализация"""
        
        emb = np.array(chunk['embedding'], dtype=np.float32).reshape(1, -1)
        if self.metric == "ip":
            faiss.normalize_L2(emb)
        return emb
    

    def build_index(
        self, 
        embeddings_path: str,
        # Общие параметры
        batch_size: int = 10000,
        # Параметры HNSW
        hnsw_m: int = 32,
        hnsw_ef_construction: int = 200,
        hnsw_ef_search: int = 50,
        # Параметры IVF
        ivf_nlist: int = 100,
        ivf_nprobe: int = 10,
        ivf_train_sample: int = 50000,
    ):
        """
        Построение индекса из файла с эмбеддингами (JSONL).
        
        Алгоритм:
        - Все индексы: инициализация → (опционально обучение для IVF) → добавление векторов
        - Для IVF: перед добавлением векторов индекс обязательно обучается на выборке
        
        Поддерживает типы: flat, hnsw, ivf с полной настройкой параметров.
        """
        import faiss
        import json
        import numpy as np
        from tqdm import tqdm
        
        logger.info(f" Построение индекса {self.index_type.upper()}...")
        
        # === 1. Инициализация индекса ===
        if self.index_type == "flat":
            self.index = faiss.IndexFlat(self.embedding_dim, self.metric_faiss)
            logger.info(f"   → IndexFlat: точный поиск, память ~{self.embedding_dim * 4 / 1024:.1f} КБ/вектор")
        
        elif self.index_type == "hnsw":
            self.index = faiss.IndexHNSWFlat(self.embedding_dim, hnsw_m, self.metric_faiss)
            self.index.hnsw.efConstruction = hnsw_ef_construction
            self.index.hnsw.efSearch = hnsw_ef_search
            logger.info(f"   → IndexHNSWFlat: M={hnsw_m}, efConstruction={hnsw_ef_construction}, efSearch={hnsw_ef_search}")
        
        elif self.index_type == "ivf":
            quantizer = faiss.IndexFlatL2(self.embedding_dim)
            self.index = faiss.IndexIVFFlat(quantizer, self.embedding_dim, ivf_nlist, self.metric_faiss)
            self.index.nprobe = ivf_nprobe
            logger.info(f"   → IndexIVFFlat: nlist={ivf_nlist}, nprobe={ivf_nprobe}")
        
        else:
            raise ValueError(f"Неизвестный тип индекса: {self.index_type}")
        
        # === 2. Предобучение для IVF (если нужно) ===
        if self.index_type == "ivf":
            logger.info(" IVF: сбор обучающей выборки...")
            
            training_vectors = []
            min_required = ivf_nlist * 39
            
            with open(embeddings_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if len(training_vectors) >= ivf_train_sample:
                        break
                    chunk = json.loads(line.strip())
                    if 'embedding' not in chunk:
                        continue
                    emb = self._prepare_embedding(chunk)
                    training_vectors.append(emb)
            
            if len(training_vectors) < min_required:
                raise ValueError(
                    f"❌ Недостаточно данных для обучения IVF: "
                    f"собрано {len(training_vectors)}, требуется минимум {min_required} "
                    f"(nlist={ivf_nlist} × 39)"
                )
            
            train_array = np.vstack(training_vectors)
            logger.info(f" Обучение IVF на {len(train_array)} векторах...")
            self.index.train(train_array)
            logger.info(f" IVF обучен: {self.index.nlist} кластеров")
        
        # === 3. Единая логика добавления векторов (для ВСЕХ типов индексов) ===
        logger.info(f" {self.index_type.upper()}: добавление векторов...")
        
        embeddings_batch = []
        metadata_batch = []
        total_added = 0
        
        with open(embeddings_path, 'r', encoding='utf-8') as f:
            for line in tqdm(f, desc=f"➕ Добавление векторов ({self.index_type})"):
                chunk = json.loads(line.strip())
                if 'embedding' not in chunk:
                    continue
                
                emb = self._prepare_embedding(chunk)
                embeddings_batch.append(emb)
                metadata_batch.append({"text": chunk['text'], **chunk['metadata']})
                
                # Пакетное добавление
                if len(embeddings_batch) >= batch_size:
                    batch_array = np.vstack(embeddings_batch)
                    self.index.add(batch_array)
                    self.metadata_store.extend(metadata_batch)
                    total_added += len(batch_array)
                    embeddings_batch, metadata_batch = [], []
        
        # Обработка остатка
        if embeddings_batch:
            batch_array = np.vstack(embeddings_batch)
            self.index.add(batch_array)
            self.metadata_store.extend(metadata_batch)
            total_added += len(batch_array)
        
        # === 4. Финальная настройка параметров поиска ===
        if self.index_type == "hnsw" and hasattr(self.index, 'hnsw'):
            self.index.hnsw.efSearch = hnsw_ef_search
        elif self.index_type == "ivf" and hasattr(self.index, 'nprobe'):
            self.index.nprobe = ivf_nprobe
        
        # === 5. Итоговая статистика ===
        logger.info(f"   Индекс {self.index_type.upper()} полностью построен")
        logger.info(f"   Всего векторов: {total_added}")
    
        return total_added
        
    def search(self, query_embedding: np.ndarray, k: int = 50) -> List[Tuple[float, Dict]]:
        """
        Поиск k ближайших соседей.
        
        Returns:
            список кортежей (score, metadata)
        """
        # Подготовка запроса
        query = query_embedding.reshape(1, -1).astype(np.float32)
        if self.metric == "ip":
            faiss.normalize_L2(query)
        
        # Поиск
        distances, indices = self.index.search(query, k)
        
        # Формирование результата
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:  # FAISS возвращает -1 для пустых слотов
                continue
            results.append((float(dist), self.metadata_store[idx]))
        
        return results
    
    def save(self, dir_path: str):
        """Сохранение индекса и метаданных"""
        output_dir = Path(dir_path)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        faiss.write_index(self.index, str(output_dir / "index.faiss"))
        
        with open(output_dir / "metadata.jsonl", 'w', encoding='utf-8') as f:
            for meta in self.metadata_store:
                f.write(json.dumps(meta, ensure_ascii=False) + '\n')
        
        # Сохранение конфига
        config = {
            'embedding_dim': self.embedding_dim,
            'index_type': self.index_type,
            'metric': self.metric,
            'ntotal': self.index.ntotal
        }
        with open(output_dir / "config.json", 'w') as f:
            json.dump(config, f, indent=2)
        
        logger.info(f" Индекс сохранён в {dir_path}")
    
    @classmethod
    def load(cls, dir_path: str) -> 'FAISSIndex':
        """Загрузка индекса с диска"""
        
        with open(Path(dir_path) / "config.json", 'r') as f:
            config = json.load(f)
        
        instance = cls(
            embedding_dim=config['embedding_dim'],
            index_type=config['index_type'],
            metric=config['metric']
        )
        
        instance.index = faiss.read_index(str(Path(dir_path) / "index.faiss"))
        
        instance.metadata_store = []
        with open(Path(dir_path) / "metadata.jsonl", 'r', encoding='utf-8') as f:
            for line in f:
                instance.metadata_store.append(json.loads(line.strip()))
        
        logger.info(f" Индекс загружен: {instance.index.ntotal} векторов")
        return instance
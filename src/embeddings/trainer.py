import torch
import matplotlib.pyplot as plt
from typing import List, Optional
from sentence_transformers.losses import MultipleNegativesRankingLoss
from sentence_transformers import SentenceTransformer, InputExample
from sentence_transformers.evaluation import EmbeddingSimilarityEvaluator
import logging
from torch.utils.data import DataLoader
import json

class LossTracker:
    """Callback для отслеживания loss во время обучения"""
    
    def __init__(self):
        self.train_losses: List[float] = []
        self.steps: List[int] = []
        self.current_step = 0
    
    def record_loss(self, loss_value: float):
        """Запись значения loss (вызывается из обёртки)"""
        self.train_losses.append(loss_value)
        self.current_step += 1
        self.steps.append(self.current_step)
        
        # Прогресс каждые 10 шагов
        if self.current_step % 100 == 0:
            avg_loss = sum(self.train_losses[-10:]) / 10
            print(f" Step {self.current_step}: loss = {loss_value:.4f} (avg@10: {avg_loss:.4f})")
    
    def __call__(self, score: float, epoch: int, steps: int):
        """
        Стандартный callback для sentence-transformers.
        Вызывается с оценкой валидации, а не с training loss.
        """
        # Здесь можно логировать валидационные метрики, если нужно
        if steps % 50 == 0:
            print(f" Epoch {epoch}, Step {steps}: val_score = {score:.4f}")
    
    def plot(self, output_path: str = "training_loss.png", window_size: int = 100):
        """Построение графика loss"""
        if not self.train_losses:
            print(" Нет данных для построения графика")
            return
        
        import numpy as np
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # График 1: Все значения loss
        axes[0].plot(self.steps, self.train_losses, 'b-', alpha=0.7, linewidth=1)
        axes[0].set_xlabel('Step', fontsize=11)
        axes[0].set_ylabel('Loss', fontsize=11)
        axes[0].set_title('Training Loss (All Steps)', fontsize=12, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        
        # График 2: Скользящее среднее
        if len(self.train_losses) >= window_size:
            smoothed = np.convolve(self.train_losses, np.ones(window_size)/window_size, mode='valid')
            smoothed_steps = self.steps[window_size-1:]
            axes[1].plot(smoothed_steps, smoothed, 'g-', linewidth=2, label=f'Moving Avg@{window_size}')
            axes[1].set_xlabel('Step', fontsize=11)
            axes[1].set_ylabel('Smoothed Loss', fontsize=11)
            axes[1].set_title(f'Training Loss (Smoothed)', fontsize=12, fontweight='bold')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
        else:
            axes[1].plot(self.steps, self.train_losses, 'b-', linewidth=2)
            axes[1].set_xlabel('Step', fontsize=11)
            axes[1].set_ylabel('Loss', fontsize=11)
            axes[1].set_title('Training Loss', fontsize=12, fontweight='bold')
            axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"📊 График сохранён: {output_path}")
        plt.close()
        
        # Статистика
        print("\n📈 Статистика обучения:")
        print(f"  Начальный loss: {self.train_losses[0]:.4f}")
        print(f"  Конечный loss: {self.train_losses[-1]:.4f}")
        print(f"  Средний loss: {sum(self.train_losses)/len(self.train_losses):.4f}")
        print(f"  Минимальный loss: {min(self.train_losses):.4f}")
        print(f"  Всего шагов: {len(self.train_losses)}")


class TrackedMultipleNegativesRankingLoss(MultipleNegativesRankingLoss):
    """
    Обёртка над MultipleNegativesRankingLoss для логирования loss.
    """
    def __init__(self, model, loss_tracker: LossTracker, scale: float = 20.0):
        super().__init__(model=model, scale=scale)
        self.loss_tracker = loss_tracker
    
    def forward(self, sentence_features, labels):
        # Вычисляем loss как обычно
        loss = super().forward(sentence_features, labels)
        
        # Записываем значение (detach() чтобы не держать граф в памяти)
        self.loss_tracker.record_loss(loss.detach().item())
        
        return loss
    


logger = logging.getLogger(__name__)


class ContrastiveTrainer:
    """
    Fine-tuning эмбеддера с контрастивной функцией потерь.

    Использует MultipleNegativesRankingLoss, которая автоматически создаёт
    ин-батч негативы из других позитивных примеров батча.
    """

    def __init__(self, base_model_name: str, output_dir: str):
        """
        Args:
            base_model_name: имя базовой модели (HuggingFace) или путь к локальной
            output_dir: директория для сохранения обученной модели
        """
        self.base_model_name = base_model_name
        self.output_dir = output_dir

        logger.info(f" Инициализация модели: {base_model_name}")
        self.model = SentenceTransformer(
            base_model_name,
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
        self.loss_tracker = LossTracker()

    def load_training_pairs(self, path: str) -> List[InputExample]:
        """
        Загрузка пар из JSONL в формат InputExample для sentence-transformers.

        Args:
            path: путь к файлу training_pairs.jsonl

        Returns:
            список InputExample для DataLoader
        """
        examples = []

        with open(path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                item = json.loads(line.strip())

                # InputExample: texts=[query, positive], label=1.0 для позитивной пары
                example = InputExample(
                    texts=[item["query"], item["positive"]], label=1.0
                )
                examples.append(example)

        logger.info(f" Загружено {len(examples)} примеров для обучения")
        return examples

    def train(
        self,
        train_examples: List[InputExample],
        epochs: int = 3,
        batch_size: int = 32,
        learning_rate: float = 2e-5,
        warmup_steps: int = 100,
        output_model_name: str = "finetuned-embedder",
        evaluation_data: Optional[List[InputExample]] = None,
        eval_steps: int = 100,
        save_loss_plot: bool = True
    ) -> str:
        """
        Обучение модели с контрастивной функцией потерь.

        Args:
            train_examples: список InputExample для обучения
            epochs: количество эпох
            batch_size: размер батча
            learning_rate: скорость обучения
            warmup_steps: количество шагов warmup для learning rate scheduler
            output_model_name: имя поддиректории для сохранения модели
            evaluation_data: опциональные данные для валидации
            eval_steps: как часто оценивать на валидации (в шагах)

        Returns:
            путь к сохранённой модели
        """

        train_dataloader = DataLoader(
            train_examples, shuffle=True, batch_size=batch_size
        )

        # Контрастивная функция потерь
        # Автоматически использует другие примеры батча как негативы
        train_loss = TrackedMultipleNegativesRankingLoss(
            model=self.model, 
            loss_tracker=self.loss_tracker
        )

        # Опционально: валидация
        evaluators = []
        if evaluation_data:
            # Пример: оценка косинусного сходства на парах
            evaluator = EmbeddingSimilarityEvaluator.from_input_examples(
                evaluation_data, name="val"
            )
            evaluators.append(evaluator)
            logger.info(" Добавлен валидационный набор")

        output_path = f"{self.output_dir}/{output_model_name}"

        logger.info(
            f" Начало обучения: {epochs} эпох, batch_size={batch_size}, lr={learning_rate}"
        )
        logger.info(
            f" Всего примеров: {len(train_examples)}, шагов за эпоху: {len(train_examples) // batch_size}"
        )

        # Запуск обучения
        self.model.fit(
            train_objectives=[(train_dataloader, train_loss)],
            evaluator=evaluators[0] if evaluators else None,
            epochs=epochs,
            warmup_steps=warmup_steps,
            optimizer_params={'lr': learning_rate},
            output_path=output_path,
            show_progress_bar=True,
            use_amp=False,  # False для CPU
            callback=self.loss_tracker,  # Теперь callback получает валидационные метрики
            evaluation_steps=eval_steps if evaluators else None
        )
        # Построение графика после обучения
        if save_loss_plot:
            plot_path = f"{self.output_dir}/training_loss.png"
            self.loss_tracker.plot(output_path=plot_path)

        logger.info(f" Модель сохранена в {output_path}")
        return output_path
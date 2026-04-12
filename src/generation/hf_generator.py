# src/generation/ollama_generator.py
import logging
from typing import List, Dict
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from src.pipeline.state import ChunkResult
import torch

logger = logging.getLogger(__name__)


class HFGenerator:
    def __init__(
        self, 
        model_name: str = "Qwen/Qwen2.5-3B-Instruct",
        device: str = "cpu",
        max_new_tokens: int = 512,
        temperature: float = 0.2
    ):
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        
        logger.info(f" Загрузка модели {model_name} на {device}...")
        
        # Загрузка с оптимизациями для CPU
        load_kwargs = {
            "torch_dtype": torch.float32 if device == "cpu" else torch.float16,
            "low_cpu_mem_usage": True,
        }
        if device == "cpu":
            load_kwargs["device_map"] = None  # явное управление
            
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True, **load_kwargs)
        
        self.pipe = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            device=0 if device == "cuda" else -1,
        )
        logger.info(f" HF Generator готов")

    def _format_context(self, chunks: List[ChunkResult]) -> str:
        parts = []
        for i, c in enumerate(chunks):
            pid = c.metadata.get("paper_id", f"doc_{i}")
            title = c.metadata.get("title", "Unknown")
            year = (c.metadata.get("published", "") or "Unknown")[:4]
            parts.append(f"[[{pid}]] {title} ({year})\n{c.text[:1000]}...")  # обрезка для экономии контекста
        return "\n\n".join(parts)

    def _build_prompt(self, query: str, context: str) -> str:
        return f"""<|system|>
            You are an academic research assistant. Answer STRICTLY based on the provided context.
            
            ### Output Format Rules:
            1. Write in formal academic English.
            2. After EACH factual claim, add a citation in square brackets: [paper_id].
            3. If you cannot answer from context, say exactly: "The provided documents do not contain sufficient information to answer this question."
            4. Do not add citations that are not in the context.
            
            ### Example:
            Context:
            [[0812.1599]] Multi-Agent RL\nPolicy sharing reduces convergence time in multi-agent systems.]
            [[1905.07821] Genetic Policies\nGenetic algorithms can evolve neural network weights.]
            
            Question: How does policy sharing affect learning?
            Answer: Policy sharing accelerates convergence in multi-agent reinforcement learning [0812.1599]. Genetic methods can also optimize policies through evolutionary search [1905.07821].
            
            ### Your Task:
            Context:
            {context}
            
            Question: {query}
            
            Answer:
        """

    def generate(self, query: str, chunks: List[ChunkResult]) -> Dict:
        context = self._format_context(chunks)
        prompt = self._build_prompt(query, context)
        
        try:
            output = self.pipe(
                prompt,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                do_sample=self.temperature > 0,
                pad_token_id=self.tokenizer.eos_token_id
            )
            full_text = output[0]["generated_text"]
            # Извлекаем только ответ (после последнего "### Answer:")
            answer = full_text.split(" Answer:")[-1].strip()
            
            # Сбор цитат
            citations = []
            for c in chunks:
                pid = c.metadata.get("paper_id")
                if pid and f"[{pid}]" in answer:
                    citations.append({
                        "paper_id": pid,
                        "title": c.metadata.get("title"),
                        "url": c.metadata.get("pdf_url", "")
                    })
            
            return {"response": answer, "citations": citations}
            
        except Exception as e:
            logger.error(f" Ошибка генерации: {e}")
            return {"response": f" Ошибка: {e}", "citations": []}

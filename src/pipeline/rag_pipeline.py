import logging
from langgraph.graph import StateGraph, START, END
from src.pipeline.state import RAGState
from src.retrieval.faiss_retriever import FAISSRetriever
from src.reranking.jina_reranker import JinaReranker
from src.generation.hf_generator import HFGenerator

logger = logging.getLogger(__name__)


class RAGPipeline:
    def __init__(self, config: dict):
        emb = config["embedding"]
        faiss = config["faiss"]

        index_path = "/kaggle/input/datasets/fedorshadaev/index-and-model/faiss_index_ivf/faiss_index_ivf"
        model_path = (
            "/kaggle/input/datasets/fedorshadaev/index-and-model/finetuned-embedder"
        )
        # 1. Инициализация компонентов
        self.retriever = FAISSRetriever(
            index_path=index_path,
            embedding_model=model_path,
            device=emb.get("device", "cpu"),
            top_k=faiss.get("retrieve_k", 50),
        )
        self.reranker = JinaReranker(
            top_k=faiss.get("rerank_k", 10), device=emb.get("device", "cpu")
        )
        self.generator = HFGenerator(
            model_name=config.get("generator", {}).get(
                "model", "Qwen/Qwen2.5-3B-Instruct"
            ),
            device=emb.get("device", "cpu"),
            max_new_tokens=512,
            temperature=0.2,
        )

        # 2. Сборка графа
        self.graph = self._build_graph()
        logger.info(" RAG Pipeline собран и готов к работе")

    def _build_graph(self):
        workflow = StateGraph(RAGState)

        workflow.add_node("retrieve", self._node_retrieve)
        workflow.add_node("rerank", self._node_rerank)
        workflow.add_node("generate", self._node_generate)

        workflow.add_edge(START, "retrieve")
        workflow.add_edge("retrieve", "rerank")
        workflow.add_edge("rerank", "generate")
        workflow.add_edge("generate", END)

        return workflow.compile()

    def _node_retrieve(self, state: RAGState) -> dict:
        logger.info(f" Поиск: '{state['query'][:40]}...'")
        chunks = self.retriever.retrieve(state["query"])
        return {"retrieved_chunks": chunks}

    def _node_rerank(self, state: RAGState) -> dict:
        logger.info(f" Реранкинг {len(state['retrieved_chunks'])} чанков...")
        ranked = self.reranker.rerank(state["query"], state["retrieved_chunks"])
        return {"reranked_chunks": ranked}

    def _node_generate(self, state: RAGState) -> dict:
        logger.info(" Генерация ответа...")
        res = self.generator.generate(state["query"], state["reranked_chunks"])
        return {"generated_response": res["response"], "citations": res["citations"]}

    def ask(self, query: str) -> dict:
        initial = RAGState(
            query=query,
            retrieved_chunks=[],
            reranked_chunks=[],
            generated_response="",
            citations=[],
            error=None,
        )
        try:
            final = self.graph.invoke(initial)
            return {
                "answer": final["generated_response"],
                "citations": final["citations"],
                "sources_used": len(final["citations"]),
                "used_chunks": final["reranked_chunks"],
            }
        except Exception as e:
            logger.error(f" Pipeline error: {e}")
            return {
                "answer": f" Системная ошибка: {e}",
                "citations": [],
                "sources_used": 0,
                "used_chunks": [],
            }

    def stream_ask(self, query: str):
        """
        Генератор для стриминга ответа по частям.

        Yields:
            dict с ключами:
            - 'stage': 'retrieving' | 'reranking' | 'generating' | 'done' | 'error'
            - 'content': промежуточные данные (чанки, токены, ошибки)
        """
        initial = RAGState(
            query=query,
            retrieved_chunks=[],
            reranked_chunks=[],
            generated_response="",
            citations=[],
            error=None,
        )

        try:
            # Стриминг по шагам графа
            for event in self.graph.stream(initial, stream_mode="updates"):
                if "retrieve" in event:
                    yield {
                        "stage": "retrieving",
                        "count": len(event["retrieve"]["retrieved_chunks"]),
                    }

                elif "rerank" in event:
                    yield {
                        "stage": "reranking",
                        "count": len(event["rerank"]["reranked_chunks"]),
                    }

                elif "generate" in event:
                    yield {"stage": "generating", "content": " Генерация..."}
                    yield {
                        "stage": "done",
                        "answer": event["generate"]["generated_response"],
                        "citations": event["generate"]["citations"],
                        "sources_used": len(event["generate"]["citations"]),
                        "used_chunks": event["generate"]["reranked_chunks"],
                    }

        except Exception as e:
            logger.error(f"❌ Stream error: {e}")
            yield {"stage": "error", "content": str(e)}

import logging
from src.pipeline.rag_pipeline import RAGPipeline
from src.data.loader import load_config

logging.basicConfig(level=logging.INFO)

def main():
    config = load_config()
    rag = RAGPipeline(config)

    
    query = "What are the main featrues of transformer architecture?"
    print(f" Вопрос: {query}\n")
    
    result = rag.ask(query)
    print(f" Ответ:\n{result['answer']}\n")
    print(f" Источники ({result['sources_used']}):")
    for i, cit in enumerate(result['citations'], 1):
        print(f"  {i}. [{cit['paper_id']}] {cit['title']}")

if __name__ == "__main__":
    main()
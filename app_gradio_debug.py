import gradio as gr
import traceback
from src.pipeline.rag_pipeline import RAGPipeline
from src.data.loader import load_config

# === Global pipeline cache ===
_rag_pipeline = None

def get_pipeline():
    """Lazy load the RAG pipeline (similar to @st.cache_resource)"""
    global _rag_pipeline
    if _rag_pipeline is None:
        print("🔄 Loading RAG pipeline...")
        config = load_config()
        _rag_pipeline = RAGPipeline(config)
        print("✅ Pipeline loaded successfully")
    return _rag_pipeline

def format_citations(citations: list) -> str:
    """Format citations as Markdown"""
    if not citations:
        return ""
    
    text = "\n\n---\n📚 **Sources**:\n"
    for i, cit in enumerate(citations, 1):
        text += f"{i}. **[{cit['paper_id']}]** {cit['title']}"
        if cit.get('url'):
            text += f" [📄 PDF]({cit['url']})"
        text += "\n"
    return text

def respond(message: str, history: list):
    """
    Chat handler with detailed error logging.
    """
    try:
        print(f"\n📩 New query: '{message}'")
        rag = get_pipeline()
        
        for event in rag.stream_ask(message):
            stage = event.get("stage")
            print(f"📡 Stage: {stage}, keys: {list(event.keys())}")
            
            if stage == "done":
                answer = event["answer"] + format_citations(event.get("citations", []))
                print("✅ Response generated successfully")
                yield answer
                return
                
            elif stage == "error":
                error_msg = event.get("content", "Unknown error in pipeline")
                print(f"❌ Pipeline error: {error_msg}")
                yield f"⚠️ **Error in RAG pipeline**:\n```\n{error_msg}\n```"
                return
                
            elif stage == "retrieving":
                count = event.get('count', '')
                yield f"🔍 Searching: found {count} chunks..."
                
            elif stage == "reranking":
                count = event.get('count', '')
                yield f"🔄 Reranking: top-{count} results..."
                
            elif stage == "generating":
                yield "🤖 Generating answer..."
        
        # If loop ended without stage=="done"
        print("⚠️ Pipeline completed without final 'done' event")
        yield "⚠️ **Warning**: Response was not fully generated. Please check logs."
                
    except Exception as e:
        # 🔥 Critical: full error output
        error_type = type(e).__name__
        error_msg = str(e)
        full_traceback = traceback.format_exc()
        
        print(f"\n❌ CRITICAL ERROR:")
        print(f"   Type: {error_type}")
        print(f"   Message: {error_msg}")
        print(f"   Traceback:\n{full_traceback}\n")
        
        # User-friendly error message
        debug_info = (
            f"⚠️ **An error occurred**\n\n"
            f"**Type**: `{error_type}`\n"
            f"**Message**: `{error_msg}`\n\n"
            f"<details>\n<summary>🔧 Technical details (for developers)</summary>\n\n"
            f"```python\n{full_traceback}\n```\n\n"
            f"</details>"
        )
        yield debug_info
        return


if __name__ == "__main__":
    # === Launch with debug mode ===

    print("🚀 Launching Gradio in debug mode...")

    demo = gr.ChatInterface(
        fn=respond,
        title="📚 ArXiv RAG Assistant [DEBUG]",
        description="*Search scientific papers with source citations and detailed error logging*",
        examples=[
            "What is RAG and how does it work?",
            "Find recent papers about transformer architecture",
            "What are the best retrieval methods for vector search?",
            "Explain the difference between dense and sparse retrieval"
        ],
        theme=gr.themes.Soft(primary_hue="blue"),
        flagging_mode="never",  # Disable data collection
    )

    demo.launch(
        share=True,
        debug=True,
        show_error=True,  
    )
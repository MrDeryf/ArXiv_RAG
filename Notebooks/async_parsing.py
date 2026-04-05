
import asyncio
import aiohttp
import fitz
import json
import os
from tqdm.asyncio import tqdm


HEADERS = {"User-Agent": "MyResearchBot/1.0 (your_email@example.com)"}

def extract_text_from_bytes(pdf_bytes):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    text = "\n".join(page.get_text() for page in doc)
    doc.close()
    return text

async def fetch_pdf(session, url, semaphore):
    async with semaphore:
        url = url.replace("arxiv.org/pdf", "export.arxiv.org/pdf")
        try:
            async with session.get(url, headers=HEADERS, timeout=30) as resp:
                resp.raise_for_status()
                return await resp.read()
        except Exception:
            return None

async def process_paper_async(session, paper, semaphore, cache_dir="Data/pdf_cache"):
    if not paper.get("pdf_url"):
        return paper
    
    cache_file = os.path.join(cache_dir, paper["pdf_url"].split("/")[-1].replace(".pdf", "") + ".json")
    
    if os.path.exists(cache_file):
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                paper["full_text"] = json.load(f)["text"]
                return paper
        except Exception:
            pass
    
    pdf_bytes = await fetch_pdf(session, paper["pdf_url"], semaphore)
    if pdf_bytes:
        try:
            text = await asyncio.to_thread(extract_text_from_bytes, pdf_bytes)  # Выносим CPU-bound в поток
            paper["full_text"] = text
            
            os.makedirs(cache_dir, exist_ok=True)
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump({"text": text}, f, ensure_ascii=False)
        except Exception as e:
            paper["full_text"] = f"Processing Error: {e}"
    else:
        paper["full_text"] = "Download Error"
    
    return paper

async def main():
    with open("Data/papers_ai.json", "r", encoding="utf-8") as f:
        papers = json.load(f)[:20_000]
    

    semaphore = asyncio.Semaphore(3)
    
    async with aiohttp.ClientSession() as session:
        tasks = [process_paper_async(session, p, semaphore) for p in papers]
        results = []
        for coro in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Processing"):
            results.append(await coro)
            # Небольшая задержка для стабильности
            await asyncio.sleep(0.1)
    
    with open("Data/papers_with_text.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

# Запуск
asyncio.run(main())
# src/search.py

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Fix imports when running directly (python src/search.py)
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from src.vectorstore import FaissVectorStore
from src.data_loader import load_all_documents
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

class RAGSearch:
    def __init__(
        self,
        persist_dir: str = "faiss_store",
        embedding_model: str = "all-MiniLM-L6-v2",
        llm_model: str = "gemini-2.5-flash"
    ):
        self.vectorstore = FaissVectorStore(persist_dir, embedding_model)

        # Auto-build vector store if missing
        faiss_path = os.path.join(persist_dir, "faiss.index")
        meta_path = os.path.join(persist_dir, "metadata.pkl")

        if not (os.path.exists(faiss_path) and os.path.exists(meta_path)):
            print("[INFO] Vector store not found. Building from scratch...")
            docs = load_all_documents("data")
            self.vectorstore.build_from_documents(docs)
        else:
            print("[INFO] Loading existing vector store...")
            self.vectorstore.load()

        google_api_key = os.getenv("GEMINI_API_KEY")
        if not google_api_key:
            raise ValueError("GEMINI_API_KEY is missing in .env file!")

        self.llm = ChatGoogleGenerativeAI(
            google_api_key=google_api_key,
            model=llm_model
        )
        print(f"[INFO] Gemini LLM initialized: {llm_model}")

    def search_and_summarize(self, query: str, top_k: int = 5) -> str:
        results = self.vectorstore.query(query, top_k=top_k)
        texts = [r["metadata"].get("text", "") for r in results if r["metadata"]]

        context = "\n\n".join(texts)
        if not context:
            return "No relevant documents found."

        prompt = f"""
Summarize the following context for the query: '{query}'.

Context:
{context}

Summary:
"""
        response = self.llm.invoke(prompt)
        return response.content


if __name__ == "__main__":
    rag = RAGSearch()
    out = rag.search_and_summarize("What is ACADEMIC CALENDAR?", top_k=3)
    print("Summary:", out)

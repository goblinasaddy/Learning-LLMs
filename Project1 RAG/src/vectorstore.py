# src/vectorstore.py

import os
import faiss
import numpy as np
import pickle
from typing import List, Any
from sentence_transformers import SentenceTransformer

import sys
from pathlib import Path

# Ensure project root is on sys.path so "from src..." imports work
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

# Local imports (now safe)
from src.embedding import EmbeddingPipeline

class FaissVectorStore:
    def __init__(
        self,
        persist_dir: str = "faiss_store",
        embedding_model: str = "all-MiniLM-L6-v2",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):
        self.persist_dir = persist_dir
        os.makedirs(self.persist_dir, exist_ok=True)
        self.index = None
        self.metadata: List[Any] = []
        self.embedding_model = embedding_model
        self.model = SentenceTransformer(embedding_model)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        print(f"[INFO] Loaded embedding model: {embedding_model}")

    def build_from_documents(self, documents: List[Any]):
        print(f"[INFO] Building vector store from {len(documents)} raw documents...")
        emb_pipe = EmbeddingPipeline(
            model_name=self.embedding_model,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        chunks = emb_pipe.chunk_documents(documents)
        if not chunks:
            print("[WARN] No chunks produced from documents. Aborting build.")
            return
        embeddings = emb_pipe.embed_chunks(chunks)
        # Ensure float32 for Faiss
        embeddings = np.asarray(embeddings).astype("float32")
        metadatas = [{"text": getattr(chunk, "page_content", str(chunk))} for chunk in chunks]
        self.add_embeddings(embeddings, metadatas)
        self.save()
        print(f"[INFO] Vector store built and saved to {self.persist_dir}")

    def add_embeddings(self, embeddings: np.ndarray, metadatas: List[Any] = None):
        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D array: (n_vectors, dim)")
        n, dim = embeddings.shape
        if self.index is None:
            # Using a simple flat L2 index for simplicity
            self.index = faiss.IndexFlatL2(dim)
            print(f"[INFO] Created new Faiss IndexFlatL2 with dim={dim}")
        self.index.add(embeddings)
        if metadatas:
            self.metadata.extend(metadatas)
        print(f"[INFO] Added {n} vectors to Faiss index. Total vectors: {self.index.ntotal}")

    def save(self):
        if self.index is None:
            print("[WARN] No index to save.")
            return
        faiss_path = os.path.join(self.persist_dir, "faiss.index")
        meta_path = os.path.join(self.persist_dir, "metadata.pkl")
        faiss.write_index(self.index, faiss_path)
        with open(meta_path, "wb") as f:
            pickle.dump(self.metadata, f)
        print(f"[INFO] Saved Faiss index and metadata to {self.persist_dir}")

    def load(self):
        faiss_path = os.path.join(self.persist_dir, "faiss.index")
        meta_path = os.path.join(self.persist_dir, "metadata.pkl")
        if not (os.path.exists(faiss_path) and os.path.exists(meta_path)):
            raise FileNotFoundError("Faiss index or metadata not found. Build first.")
        self.index = faiss.read_index(faiss_path)
        with open(meta_path, "rb") as f:
            self.metadata = pickle.load(f)
        print(f"[INFO] Loaded Faiss index and metadata from {self.persist_dir}")

    def search(self, query_embedding: np.ndarray, top_k: int = 5):
        if self.index is None:
            raise RuntimeError("Index is empty; build or load the index first.")
        # query_embedding should be shape (1, dim)
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        D, I = self.index.search(query_embedding, top_k)
        results = []
        for idx, dist in zip(I[0], D[0]):
            meta = self.metadata[idx] if idx < len(self.metadata) else None
            results.append({"index": int(idx), "distance": float(dist), "metadata": meta})
        return results

    def query(self, query_text: str, top_k: int = 5):
        print(f"[INFO] Querying vector store for: '{query_text}'")
        q_emb = self.model.encode([query_text]).astype("float32")
        return self.search(q_emb, top_k=top_k)


# Example usage (safe imports and calls)
if __name__ == "__main__":
    # import here to avoid circular import problems when module is imported elsewhere
    from src.data_loader import load_all_documents

    data_dir = project_root / "data"
    if not data_dir.exists():
        print(f"[ERROR] Data directory not found: {data_dir}")
        print("Make sure your PDF lives under the project's data/ folder.")
        sys.exit(1)

    docs = load_all_documents.load_all_documents(str(data_dir))
    if not docs:
        print("[ERROR] No documents loaded. Check your data files and loader.")
        sys.exit(1)

    store = FaissVectorStore(persist_dir=str(project_root / "faiss_store"))
    store.build_from_documents(docs)

    # Reload to test persistence
    store.load()
    results = store.query("What is ACADEMIC CALENDAR?", top_k=3)
    print("Query results:", results)

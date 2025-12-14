# src/embedding.py
from typing import List, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import numpy as np
from pathlib import Path
import sys

# If you run this file directly (not as a package), make sure project's root is on sys.path.
# This appends the parent directory of `src` (i.e., project root) so `src.data_loader` can be imported.
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

# Now import the loader
from src.data_loader import load_all_documents


class EmbeddingPipeline:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.model = SentenceTransformer(model_name)
        print(f"[INFO] Loaded embedding model: {model_name}")

    def chunk_documents(self, documents: List[Any]) -> List[Any]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        chunks = splitter.split_documents(documents)
        print(f"[INFO] Split {len(documents)} documents into {len(chunks)} chunks.")
        return chunks

    def embed_chunks(self, chunks: List[Any]) -> np.ndarray:
        texts = [getattr(chunk, "page_content", str(chunk)) for chunk in chunks]
        print(f"[INFO] Generating embeddings for {len(texts)} chunks...")
        embeddings = self.model.encode(texts, show_progress_bar=True)
        # Ensure numpy array
        embeddings = np.asarray(embeddings)
        print(f"[INFO] Embeddings shape: {embeddings.shape}")
        return embeddings


if __name__ == "__main__":
    # Use an absolute path if relative paths confuse things. Example below uses a project-relative path.
    handbook_path = project_root / "data" / "HandBook_b9c6eSTUDENT HANDBOOK 2025.pdf"
    if not handbook_path.exists():
        print(f"[ERROR] Handbook file not found: {handbook_path}")
        print(f"[INFO] Project root is: {project_root}")
        sys.exit(1)

    # Call the function (note: load_all_documents is a function, so call it directly)
    docs = load_all_documents.load_all_documents(str(handbook_path))
    print(f"[INFO] Loaded {len(docs)} langchain documents.")

    if not docs:
        print("[WARN] No documents loaded — aborting embedding.")
        sys.exit(0)

    emb_pipe = EmbeddingPipeline()
    chunks = emb_pipe.chunk_documents(docs)
    embeddings = emb_pipe.embed_chunks(chunks)

    if embeddings.size:
        print("[INFO] Example embedding vector (first 8 dims):", embeddings[0][:8])
    else:
        print("[WARN] No embeddings produced.")

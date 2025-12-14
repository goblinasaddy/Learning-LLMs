import os
import pickle
from langchain_community.vectorstores import FAISS
from src.embedding import get_embedding_function

class FaissVectorStore:
    def __init__(self, persist_dir: str, embedding_model: str):
        self.persist_dir = persist_dir
        self.embedding_function = get_embedding_function(embedding_model)
        self.vector_db = None

    def build_from_documents(self, docs):
        if not docs:
            print("[WARNING] No documents to build vector store.")
            return
        self.vector_db = FAISS.from_documents(docs, self.embedding_function)
        self.save()

    def save(self):
        if self.vector_db:
             if not os.path.exists(self.persist_dir):
                 os.makedirs(self.persist_dir)
             self.vector_db.save_local(self.persist_dir)
             # Also save metadata if needed, but FAISS save_local handles index and docstore.
             # The search.py checks for metadata.pkl. Let's create a dummy one or store something if needed.
             # search.py checks: os.path.exists(meta_path) where meta_path = join(persist_dir, "metadata.pkl")
             meta_path = os.path.join(self.persist_dir, "metadata.pkl")
             with open(meta_path, "wb") as f:
                 pickle.dump({"status": "saved"}, f)
             print(f"[INFO] Vector store saved to {self.persist_dir}")

    def load(self):
        if os.path.exists(self.persist_dir):
            try:
                 # Allow dangerous deserialization if we trust the local file. 
                 # Since we built it, it's fine.
                self.vector_db = FAISS.load_local(self.persist_dir, self.embedding_function, allow_dangerous_deserialization=True)
                print(f"[INFO] Vector store loaded from {self.persist_dir}")
            except Exception as e:
                print(f"[ERROR] Failed to load vector store: {e}")
        else:
            print(f"[WARNING] Persist directory {self.persist_dir} does not exist.")

    def query(self, query: str, top_k: int = 5):
        if not self.vector_db:
            print("[ERROR] Vector store not initialized.")
            return []
        
        # search.py expects list of dicts with "metadata" key containing "text" or just the document content?
        # search.py: texts = [r["metadata"].get("text", "") for r in results if r["metadata"]]
        # FAISS similarity_search_with_score returns (doc, score).
        # But search.py just calls query.
        # Let's see what search.py expects.
        # results = self.vectorstore.query(query, top_k=top_k)
        # texts = [r["metadata"].get("text", "") for r in results if r["metadata"]]
        # Standard LangChain returns Documents. Documents have page_content and metadata.
        # If I return a list of dicts:
        
        docs = self.vector_db.similarity_search(query, k=top_k)
        # We need to structure it so search.py logic works.
        # search.py: r["metadata"].get("text", "")
        # Usually text is in page_content.
        # If I return docs, r is a Document object, not a dict (unless search.py treats it as dict, which it shouldn't).
        # Wait, search.py says:
        # texts = [r["metadata"].get("text", "") for r in results if r["metadata"]]
        
        # This implies results is a list of dictionaries.
        # And the text is stored in metadata["text"].
        # So I should format the output accordingly.
        
        # But wait, docs usually have page_content.
        # I'll map Document.page_content to metadata["text"] to match search.py expectation.
        
        formatted_results = []
        for doc in docs:
            meta = doc.metadata.copy()
            meta["text"] = doc.page_content # Put content in metadata 'text' field
            formatted_results.append({"metadata": meta})
            
        return formatted_results
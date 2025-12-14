from src.data_loader import load_all_documents
from src.vectorstore import FaissVectorStore
from src.search import RAGSearch

# Example usage
if __name__ == "__main__":
    
    docs = load_all_documents.load_all_documents("../Project1 RAG/data/HandBook_b9c6eSTUDENT HANDBOOK 2025.pdf")
    store = FaissVectorStore("faiss_store")
    #store.build_from_documents(docs)
    store.load()
    #print(store.query("What is attention mechanism?", top_k=3))
    rag_search = RAGSearch()
    query = "STUDENT SUPPORT SYSTEM, During online exams"
    summary = rag_search.search_and_summarize(query, top_k=3)
    print("Summary:", summary)
from pathlib import Path
from typing import List, Any
from langchain_community.document_loaders import PyPDFLoader

class load_all_documents:
    def load_all_documents(data_dir: str) -> List[Any]:
        """
        Load all supported files from the data directory or a single file path
        and convert to LangChain document structure.
        Currently supports: PDF (via PyPDFLoader). Returns a list of LangChain docs.
        """
        data_path = Path(data_dir).resolve()
        print(f"[DEBUG] Resolved path: {data_path}")

        documents: List[Any] = []

        # If path is a single PDF file, load it directly
        if data_path.is_file():
            if data_path.suffix.lower() == ".pdf":
                print(f"[DEBUG] Loading single PDF file: {data_path}")
                try:
                    loader = PyPDFLoader(str(data_path))
                    loaded = loader.load()
                    print(f"[DEBUG] Loaded {len(loaded)} documents from {data_path}")
                    documents.extend(loaded)
                except Exception as e:
                    print(f"[ERROR] Failed to load PDF {data_path}: {e}")
            else:
                print(f"[WARN] File provided but unsupported extension: {data_path.suffix}")
            return documents

        # Otherwise, assume it's a directory and search recursively for PDFs
        if data_path.is_dir():
            pdf_files = list(data_path.glob("**/*.pdf"))
            print(f"[DEBUG] Found {len(pdf_files)} PDF files: {[str(f) for f in pdf_files]}")
            for pdf_file in pdf_files:
                print(f"[DEBUG] Loading PDF: {pdf_file}")
                try:
                    loader = PyPDFLoader(str(pdf_file))
                    loaded = loader.load()
                    print(f"[DEBUG] Loaded {len(loaded)} docs from {pdf_file}")
                    documents.extend(loaded)
                except Exception as e:
                    print(f"[ERROR] Failed to load PDF {pdf_file}: {e}")
        else:
            print(f"[ERROR] Path does not exist or is not a file/dir: {data_path}")

        return documents

# Example usage
if __name__ == "__main__":
    # -- Option A: pass a directory --
    # docs = load_all_documents("../Project1 RAG/data")

    # -- Option B: pass a single file --
    docs = load_all_documents.load_all_documents("../Project1 RAG/data/HandBook_b9c6eSTUDENT HANDBOOK 2025.pdf")

    print(f"[INFO] Total documents loaded: {len(docs)}")
    if docs:
        # LangChain document .page_content holds the text for many loaders
        example = docs[0]
        print("Example document metadata:", getattr(example, "metadata", "No metadata"))
        print("Example document preview (first 500 chars):")
        print(getattr(example, "page_content", str(example))[:500])
    else:
        print("[INFO] No documents loaded.")

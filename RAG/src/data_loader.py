import os
import glob
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_core.documents import Document
from typing import List

def load_all_documents(data_dir: str) -> List[Document]:
    docs = []
    if not os.path.exists(data_dir):
        print(f"[WARNING] Data directory {data_dir} does not exist.")
        return docs
    
    # Walk through directory
    for root, dirs, files in os.walk(data_dir):
        for file in files:
            file_path = os.path.join(root, file)
            try:
                if file.endswith(".txt"):
                    loader = TextLoader(file_path, encoding='utf-8')
                    docs.extend(loader.load())
                elif file.endswith(".pdf"):
                    loader = PyPDFLoader(file_path)
                    docs.extend(loader.load())
            except Exception as e:
                print(f"[ERROR] Failed to load {file_path}: {e}")
                
    return docs
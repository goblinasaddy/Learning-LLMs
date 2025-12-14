from langchain_huggingface import HuggingFaceEmbeddings

def get_embedding_function(model_name="all-MiniLM-L6-v2"):
    return HuggingFaceEmbeddings(model_name=model_name)
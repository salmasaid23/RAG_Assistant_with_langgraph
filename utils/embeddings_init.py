from langchain_community.embeddings import HuggingFaceEmbeddings
from config import EMBEDDING_MODEL

def init_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

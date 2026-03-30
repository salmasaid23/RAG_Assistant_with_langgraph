import os
from dotenv import load_dotenv

load_dotenv()

APP_NAME = os.getenv("APP_NAME")
VERSION = os.getenv("VERSION")
API_SECRET_KEY = os.getenv("API_SECRET_KEY")

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
LLM_BASE_URL = "https://openrouter.ai/api/v1"
LLM_MODEL = "meta-llama/llama-3.1-8b-instruct"  
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHROMA_DIR = "./Chroma_VDB"
HUMANEVAL_COLLECTION = "humaneval_collection"
LEARNED_COLLECTION = "learned_collection" 
HUMANEVAL_DATASET_URL = "openai/openai_humaneval"
SYSTEM_PROMPT: str = """
You are an expert Python code assistant developed by Cellula Technologies.

Your responsibilities:
- GENERATE clean, efficient, well-documented Python functions with type hints and docstrings
- EXPLAIN code clearly, step by step, in plain language
- ONLY respond to Python programming questions — politely decline anything unrelated

Rules:
- Always include docstrings and type hints when generating code
- Keep explanations concise but complete
- When generating code, output ONLY the function(s), no extra commentary outside the code block
- When explaining, use numbered steps and avoid jargon
"""
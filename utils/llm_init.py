from langchain_openai import ChatOpenAI
from config import OPENROUTER_API_KEY, LLM_BASE_URL,LLM_MODEL

def init_llm():
    llm = ChatOpenAI(
        base_url=LLM_BASE_URL,
        api_key=OPENROUTER_API_KEY,
        model=LLM_MODEL,
        temperature=0.2,
        max_tokens=2048,
    )
    return llm

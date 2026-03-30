from langchain_core.messages import SystemMessage, HumanMessage
from config import SYSTEM_PROMPT


def build_messages(user_query, memory, context="", max_history=20, max_context_chars = 1500):
    """
    builds the final message list sent to the LLM
    contains:
    - system prompt
    - retrieved context (RAG)
    - history
    - user query
    """
    messages = []
    #system message 
    messages.append(SystemMessage(content=SYSTEM_PROMPT))

    #get the last 20 messages only from the memory
    if memory.messages:
        recent_hist = memory.messages[-max_history:]
        messages.extend(recent_hist)

    #retrieved RAG context
    if context.strip():
        context = context.strip()[:max_context_chars]
        messages.append(HumanMessage(content=f"Retrieved knowledge:\n{context}"))
    
    #user query
    messages.append(HumanMessage(content=user_query))
    return messages

def save_to_memory(query, answer, memory):
    memory.add_user_message(query)
    memory.add_ai_message(answer)


# from utils.memory import build_messages, save_to_memory
# from utils.chroma import similarity_search

# format the docs returned from chroma similarity search
def build_rag_context(docs):
    if not docs:
        return ""
    parts = []
    for i, doc in enumerate(docs, start=1):
        solution = doc.metadata.get("canonical_solution", "")
        parts.append(
            f"Example {i}\n"
            f"Problem:{doc.page_content}\n" 
            f"Solution:{solution}"
        )
    return "\n".join(parts)

def build_rag_context(docs):
    if not docs:
        return ""
    parts = []
    for i, doc in enumerate(docs, start=1):
        parts.append(
            f"Example {i}:\n"
            f"{doc.page_content}"
        )
    return "\n\n".join(parts)
# #rag pipeline
# def generate_code(query,chroma, llm, memory):

#     docs = similarity_search(chroma, query)
#     context = build_rag_context(docs)
#     user_prompt = (
#     f"Write a Python function for this task:\n{query}\n"
#     "Use the examples above as guidance, but do NOT copy them directly\n"
#     "Adapt the logic to fit the new problem."
#     )
#     messages = build_messages(user_prompt, memory, context)
#     response = llm.invoke(messages)
#     answer   = response.content
#     save_to_memory(query, answer, memory)
#     return answer


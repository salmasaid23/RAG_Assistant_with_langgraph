from langchain_core.documents import Document
from graph.state_schema import AgentState
from utils.chroma import retrieve_with_confidence,similarity_search
from utils.rag_pipeline import build_rag_context
from utils.memory import build_messages, save_to_memory


#router node
def router_node(state: AgentState, llm) -> dict:
    """Classify the query 'generate' or 'explain'"""
    prompt = "\n".join([
        "Classify the user request as either:",
        "Explain — the user wants an explanation",
        "Generate — the user wants Python code written",
        "Answer with one word: Explain or Generate",
        f"\nQuery: {state['query']}",
    ])
    text = llm.invoke(prompt).content.strip().lower()
    intent = "Generate" if "generate" in text else "Explain"
    print(f"[Router] intent: {intent}")
    return {"intent": intent}

#explain node 
def explain_node(state: AgentState, llm, memory) -> dict:
    """explain user question no retrieval needed"""
    messages = build_messages(state["query"], memory)
    answer = llm.invoke(messages).content.strip()
    save_to_memory(state["query"], answer, memory)
    return {"answer": answer}


def retrieve_node(state: AgentState, learned_db, humaneval_db) -> dict:

    #confident match
    for db in (learned_db, humaneval_db):
        doc, is_confident = retrieve_with_confidence(db, state["query"])
        if is_confident and doc:
            return {"context": doc.page_content, "retrieval_mode": "exact_match"}

    # top_k match
    docs = similarity_search(humaneval_db, state["query"])
    context = build_rag_context(docs)
    return {"context": context, "retrieval_mode": "top_k"}


#generate node 
def generate_node(state: AgentState, llm, memory) -> dict:
    """generate code using retrieved context if exist """
    context  = state.get("context") or ""
    prompt = (
        f"Write a Python function for this task:\n{state['query']}\n"
        "Use the examples above as guidance, but do NOT copy them directly.\n"
        "Adapt the logic to fit the new problem."
    )
    messages = build_messages(prompt, memory, context)
    answer = llm.invoke(messages).content.strip()
    save_to_memory(state["query"], answer, memory)
    return {"answer": answer}


#self learn node
def self_learn_node(state: AgentState, learned_db, memory) -> dict:
    """learn when retrieval was not exact_mtach"""
    # skip if it exat_match
    if state.get("retrieval_mode") == "exact_match":
        return {}

    data = state.get("teach_data")

    # No teaching provided
    if not data:
        return {}

    content = (
        f"Function: {data['function_name']}\n"
        f"Code:\n{data['code']}\n"
        f"Explanation:\n{data['explanation']}"
    )
    learned_db.add_documents([
        Document(
            page_content=content,
            metadata={"type": "function"}
        )
    ])

    learn_message = f"Learned '{data['function_name']}' successfully."
    generated_answer = state.get("answer", "")
    final_answer = f"{generated_answer}\n\n {learn_message}"

    save_to_memory(state["query"], final_answer, memory)
    return {"answer": final_answer}



#respond node
def respond_node(state: AgentState) -> dict:
    """final output"""
    return {
        "answer": state.get("answer", ""),
        "intent": state.get("intent"),
        "retrieval_mode": state.get("retrieval_mode")
    }
import os
from datasets import load_dataset
from langchain_community.vectorstores import Chroma
from config import CHROMA_DIR, HUMANEVAL_DATASET_URL

def init_chroma_collection(collection_name, embeddings):
    os.makedirs(CHROMA_DIR, exist_ok=True)
    chroma = Chroma(
        collection_name=collection_name,
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
    )
    return chroma

def add_documents(chroma, docs):
    chroma.add_documents(docs)

def similarity_search(chroma, query, k=3):
    return chroma.similarity_search(query, k=k)

def similarity_search_with_score(chroma, query, k=3):
    return chroma.similarity_search_with_score(query, k=k)


def retrieve_with_confidence(chroma, query, threshold=0.7):

    doc_with_score = similarity_search_with_score(chroma, query, k=3)

    if not doc_with_score:
        return None, False

    best_doc, score = doc_with_score[0]
    is_known = score < threshold
    print(f"[Chroma] Score: {score:.4f} | Threshold: {threshold} | Known: {is_known}")
    return best_doc, is_known


def collection_size(chroma):
    """
    retrieve the # of docs stored in the chroma
    """
    return len(chroma.get()["ids"])


def load_humaneval_dataset(chroma):
    """"
    load humaneval data set int chroma collection and 
    each entry has prompt as a text and task id , canonical_solution and type as meta data 
    """
    size = collection_size(chroma)
    if size > 0:
        print(f"HumanEval already loaded ({size} documents)")
        return

    dataset = load_dataset(HUMANEVAL_DATASET_URL)["test"]
    count = len(dataset)

    texts, metadatas = [], []
    for r in dataset:
        texts.append(r["prompt"])
        metadatas.append({
            "task_id": r["task_id"],
            "canonical_solution": r["canonical_solution"]
        })
    chroma.add_texts(texts=texts, metadatas=metadatas)
    print(f"{count} HumanEval documents are stored")
    
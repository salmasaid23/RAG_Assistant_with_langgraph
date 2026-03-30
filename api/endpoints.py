from langchain_community.chat_message_histories import ChatMessageHistory
from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader
from .schemas import QueryRequest, QueryResponse, TeachRequest
from config import APP_NAME, VERSION, API_SECRET_KEY, HUMANEVAL_COLLECTION, LEARNED_COLLECTION
from graph.graph import build_graph
from utils.llm_init import init_llm
from utils.embeddings_init import init_embeddings
from utils.chroma import init_chroma_collection, load_humaneval_dataset

embeddings = init_embeddings()
humaneval_db = init_chroma_collection(HUMANEVAL_COLLECTION, embeddings)
learned_db = init_chroma_collection(LEARNED_COLLECTION,   embeddings)
load_humaneval_dataset(humaneval_db)
llm = init_llm()
memory = ChatMessageHistory()
graph = build_graph(llm, humaneval_db, learned_db, memory)

# Initialize app
app = FastAPI(title=APP_NAME, version=VERSION)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

api_key_header = APIKeyHeader(name="Code-Assistant-API-Key")
async def verify_api_key(api_key: str = Depends(api_key_header)):
    if api_key != API_SECRET_KEY:
        raise HTTPException(status_code=403, detail="You are not authorized to use this API.")
    return api_key


@app.get("/", tags=["Health"], description="Health Check of API")
async def home(api_key: str = Depends(verify_api_key)) -> dict:
    return {
        "app_name": APP_NAME,
        "version": VERSION,
        "status": "Up & Running"
    }


@app.post("/query", response_model=QueryResponse, tags=["Main"])
async def query_endpoint(request: QueryRequest,api_key: str = Depends(verify_api_key)) -> QueryResponse:
    try:
        # initial state
        state = {"query": request.query}
        result = graph.invoke(state)
        return QueryResponse(**result)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    


@app.post("/teach", tags=["Learning"])
async def teach_endpoint(request: TeachRequest,api_key: str = Depends(verify_api_key)):
    try:
        state = {
            "query": request.query,
            "intent": "Generate", 
            "retrieval_mode": "top_k",
            "teach_data": request.teach_data.model_dump()
        }

        result = graph.invoke(state)
        return QueryResponse(**result)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/memory/reset", tags=["Memory"])
async def reset_memory(api_key: str = Depends(verify_api_key)):
    memory.clear()
    return {"message": "Memory cleared"}
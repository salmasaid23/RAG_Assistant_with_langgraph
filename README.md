# RAG Code Generation Assistant
 
An AI-powered Python code assistant built with **LangGraph**, **ChromaDB**, and **OpenRouter**. It generates and explains Python code using a RAG pipeline backed by the HumanEval dataset, with self-learning capabilities.
 
---

 
## Project Structure
 
```
├── api/
│   ├── endpoints.py    
│   └── schemas.py       
├── graph/
│   ├── graph.py          
│   ├── nodes.py           
│   ├── routing.py     
│   └── state_schema.py  
├── utils/
│   ├── chroma.py     
│   ├── embeddings_init.py 
│   ├── llm_init.py       
│   ├── memory.py      
│   └── rag_pipeline.py  
├── config.py           
├── main.py             
├── requirements.txt
├── Dockerfile
└── .env
```
 

---

## Run

```bash
python main.py

```

## Install dependencies
 
```bash
pip install -r requirements.txt
```
 
## Docker
 
### Build
 
```bash
docker build -t rag-assistant .
```

### Run
 
```bash
docker run -p 8000:8000 rag-assistant
```



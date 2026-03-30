from typing import Optional
from typing_extensions import TypedDict

class AgentState(TypedDict):
    query: str
    intent: Optional[str]
    context: Optional[str]
    answer: Optional[str]
    retrieval_mode: Optional[str]   # "exact" , "top_k"
    teach_data: Optional[dict]

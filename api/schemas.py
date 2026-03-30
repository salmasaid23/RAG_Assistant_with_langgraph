from pydantic import BaseModel, Field
from typing import Optional

class TeachData(BaseModel):
    function_name: str = Field(..., description="Name of the function")
    code: str = Field(..., description="Python code of the function")
    explanation: str = Field(..., description="Explanation of what the function does")




class QueryRequest(BaseModel):
    query: str = Field(..., description="The user's request")

    model_config = {
        "json_schema_extra": {
            "example": {
                "query": "write a function that reverses a string"
            }
        }
    }


class QueryResponse(BaseModel):
    answer: str = Field(..., description="The assistant's answer")
    intent: Optional[str] = Field(None, description="Generate or Explain")
    retrieval_mode: Optional[str] = Field(None, description="How context was retrieved: exact_match, top_k, or None")

    model_config = {
        "json_schema_extra": {
            "example": {
                "answer": "def reverse_string(s: str) -> str:\n return s[::-1]",
                "intent": "Generate",
                "retrieval_mode": "top_k"
            }
        }
    }



class TeachRequest(BaseModel):
    query: str
    teach_data: TeachData   
    model_config = {
        "json_schema_extra": {
            "example": {
                "query": "write a function that reverses a string",
                "teach_data": {
                    "function_name": "reverse_string",
                    "code": "def reverse_string(s: str) -> str:\n return s[::-1]",
                    "explanation": "Reverses a string using Python slice notation"
                }
            }
        }
    } 
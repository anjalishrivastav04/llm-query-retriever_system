from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
from document_utils import load_and_extract_text
from query_engine import answer_questions

app = FastAPI()

# ✅ CORS middleware for frontend/backend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # You can restrict to frontend URL in prod
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ✅ Health check endpoint
@app.get("/")
def read_root():
    return {"message": "LLM Query System is running 🚀"}

# ✅ Input schema
class QueryRequest(BaseModel):
    documents: str  # URL or path to a document
    questions: List[str]

# ✅ Output schema
class QueryResponse(BaseModel):
    answers: List[str]

# ✅ /query endpoint
@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    try:
        # 1. Load and extract text from document
        full_text = load_and_extract_text(request.documents)

        # 2. Answer questions using that text
        answers = answer_questions(full_text, request.questions)

        # 3. Return structured response
        return QueryResponse(answers=answers)

    except Exception as e:
        print("❌ Error in /query endpoint:", str(e))
        raise HTTPException(status_code=500, detail=str(e))

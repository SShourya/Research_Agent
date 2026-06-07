from typing import Optional

from pydantic import BaseModel, Field


class IngestRequest(BaseModel):
    documents: list[str] = Field(..., min_length=1, description="Plain-text documents to ingest")


class IngestResponse(BaseModel):
    count: int
    message: str


class ChatRequest(BaseModel):
    session_id: str = Field(..., description="Identifies the conversation thread")
    message: str = Field(..., min_length=1, description="User message")


class ChatResponse(BaseModel):
    session_id: str
    response: str
    tools_used: list[str]
    sources: list[str]
    turn: int


class ErrorResponse(BaseModel):
    detail: str
    correlation_id: Optional[str] = None

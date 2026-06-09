from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    images: list[str] = Field(default_factory=list, max_length=3)
    session_id: Optional[str] = None
    stream: bool = False


class ChatData(BaseModel):
    answer: str
    session_id: str
    timestamp: int


class ChatResponse(BaseModel):
    code: int = 0
    msg: str = "success"
    data: ChatData

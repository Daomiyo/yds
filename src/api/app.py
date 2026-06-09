from __future__ import annotations

import time

from fastapi import Depends, FastAPI, Header, HTTPException

from src.agent.agent import CustomerServiceAgent
from src.api.auth import verify_bearer_token
from src.api.schemas import ChatData, ChatRequest, ChatResponse
from src.common.config import load_config


cfg = load_config("configs/config.yaml")
agent = CustomerServiceAgent("configs/config.yaml")
app = FastAPI(title="Multimodal Customer Service Agent", version="0.1.0")


def auth_dependency(authorization: str = Header(...)) -> None:
    verify_bearer_token(authorization, cfg["api"]["token_env"])


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, _: None = Depends(auth_dependency)) -> ChatResponse:
    try:
        result = agent.answer(
            question=req.question,
            images=req.images,
            session_id=req.session_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="智能体处理失败，请稍后重试") from exc

    return ChatResponse(
        data=ChatData(
            answer=result["answer"],
            session_id=result["session_id"],
            timestamp=int(time.time()),
        )
    )

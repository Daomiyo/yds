from __future__ import annotations

import os

from fastapi import Header, HTTPException


def verify_bearer_token(authorization: str = Header(...), token_env: str = "KAFU_API_TOKEN") -> None:
    expected = os.getenv(token_env)
    if not expected:
        raise HTTPException(status_code=500, detail=f"Server missing {token_env}")
    prefix = "Bearer "
    if not authorization.startswith(prefix):
        raise HTTPException(status_code=401, detail="Authorization must be Bearer token")
    token = authorization[len(prefix) :].strip()
    if token != expected:
        raise HTTPException(status_code=401, detail="Invalid token")

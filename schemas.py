"""Pydantic schemas for the API."""

from typing import Optional
from pydantic import BaseModel


class StartGameRequest(BaseModel):
    case_type: Optional[str] = None


class StartGameResponse(BaseModel):
    session_id: str
    case_id: str
    case_type: str
    summary: str
    suspects: list
    evidence: list


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    reply: str
    tool_called: Optional[str] = None
    tool_result: Optional[dict] = None
    game_state: dict
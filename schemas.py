"""Pydantic schemas for the API."""

from typing import Literal, Optional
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


class ActionRequest(BaseModel):
    """A button click. The tool is known, so the model only writes the reply."""
    session_id: str
    action: Literal["interrogate", "examine", "alibi", "timeline", "hint", "accuse"]
    target: Optional[str] = None


class ChatResponse(BaseModel):
    reply: str
    tool_called: Optional[str] = None
    tool_result: Optional[dict] = None
    game_state: dict
    # Who is talking, when it's a suspect being interrogated.
    speaker: Optional[str] = None
    # Set when a typed message asked to accuse someone: the game waits for the
    # player to confirm in the accusation dialog instead of ending at once.
    pending_accusation: Optional[str] = None

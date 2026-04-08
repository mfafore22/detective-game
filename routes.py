"""API route handlers."""

import json
import random
import uuid

from fastapi import APIRouter, HTTPException

from game_state import GameSession, SESSIONS
from schemas import StartGameRequest, StartGameResponse, ChatRequest, ChatResponse
from inference import run_turn, run_followup, parse_tool_call
from tools import execute_tool

router = APIRouter()

# These get injected by main.py after model loading
_model = None
_tokenizer = None
_device = None
_cases = []


def init_routes(model, tokenizer, device, cases):
    """Inject dependencies into the router."""
    global _model, _tokenizer, _device, _cases
    _model = model
    _tokenizer = tokenizer
    _device = device
    _cases = cases


@router.get("/")
def root():
    return {
        "name": "AI Detective Game API",
        "version": "1.0.0",
        "total_cases": len(_cases),
        "active_sessions": len(SESSIONS),
    }


@router.post("/start", response_model=StartGameResponse)
def start_game(request: StartGameRequest):
    if request.case_type:
        candidates = [c for c in _cases if c["type"] == request.case_type]
        if not candidates:
            raise HTTPException(400, f"No cases of type '{request.case_type}'")
        case = random.choice(candidates)
    else:
        case = random.choice(_cases)

    session_id = str(uuid.uuid4())
    SESSIONS[session_id] = GameSession(session_id, case)

    return StartGameResponse(
        session_id=session_id,
        case_id=case["id"],
        case_type=case["type"],
        summary=case["summary"],
        suspects=[
            {
                "name": s["name"],
                "age": s["age"],
                "occupation": s["occupation"],
                "relationship": s["relationship_to_victim"],
                "personality": s["personality"],
            }
            for s in case["suspects"]
        ],
        evidence=[{"name": e["name"], "category": e["category"]} for e in case["evidence"]],
    )


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    session = SESSIONS.get(request.session_id)
    if not session:
        raise HTTPException(404, "Session not found. Start a new game first.")
    if session.game_over:
        raise HTTPException(400, "This game is over. Start a new one.")

    session.turn_count += 1

    # First inference pass
    raw_response = run_turn(_model, _tokenizer, _device, session, request.message)
    tool_call = parse_tool_call(raw_response)

    reply = raw_response
    tool_called = None
    tool_result = None

    if tool_call:
        tool_called = tool_call["name"]
        tool_result = execute_tool(session, tool_called, tool_call["arguments"])

        # Strip internal fields before client sees them
        if isinstance(tool_result, dict):
            tool_result.pop("is_guilty", None)

        # Second inference pass with tool result
        reply = run_followup(
            _model, _tokenizer, _device, session,
            request.message, raw_response, tool_result
        )

    # Save history
    session.history.append({"role": "user", "content": request.message})
    session.history.append({"role": "assistant", "content": reply})

    return ChatResponse(
        reply=reply,
        tool_called=tool_called,
        tool_result=tool_result,
        game_state=session.to_dict(),
    )


@router.get("/state/{session_id}")
def get_state(session_id: str):
    session = SESSIONS.get(session_id)
    if not session:
        raise HTTPException(404, "Session not found")
    return session.to_dict()


@router.delete("/end/{session_id}")
def end_game(session_id: str):
    if session_id in SESSIONS:
        del SESSIONS[session_id]
        return {"message": "Session ended"}
    raise HTTPException(404, "Session not found")
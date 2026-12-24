"""API route handlers."""

import random
import uuid

from fastapi import APIRouter, HTTPException

from game_state import GameSession, SESSIONS
from schemas import (
    StartGameRequest, StartGameResponse, ChatRequest, ActionRequest, ChatResponse,
)
from inference import (
    run_turn, run_followup, parse_tool_call, format_tool_call, tool_turn_messages,
)
from tools import execute_tool, find_suspect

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


def _get_active_session(session_id: str) -> GameSession:
    session = SESSIONS.get(session_id)
    if not session:
        raise HTTPException(404, "Session not found. Start a new game first.")
    if session.game_over:
        raise HTTPException(400, "This game is over. Start a new one.")
    return session


def _accusation_reply(result: dict) -> str:
    """Accusation results are written by the game, not the model: a small model
    narrating the verdict could get it wrong."""
    if result.get("correct"):
        motive = "" if result["motive"] in result["the_truth"] else f" Motive: {result['motive']}."
        return (f"{result['accused']} {result['the_truth']}.{motive}\n"
                f"Solved in {result['turns_taken']} turns.")
    return (f"{result['accused']} was innocent. "
            f"The real culprit was {result['actual_guilty']}.")


def _respond(session: GameSession, turn: list, reply: str, tool_called=None,
             tool_result=None, pending_accusation=None) -> ChatResponse:
    """Save the turn to history and build the response."""
    turn.append({"role": "assistant", "content": reply})
    session.history.append(turn)

    speaker = None
    if tool_called == "interrogate_suspect" and tool_result and "suspect" in tool_result:
        speaker = tool_result["suspect"]

    return ChatResponse(
        reply=reply,
        tool_called=tool_called,
        tool_result=tool_result,
        game_state=session.to_dict(),
        speaker=speaker,
        pending_accusation=pending_accusation,
    )


def _run_tool_turn(session: GameSession, user_message: str, tool_name: str,
                   arguments: dict, tool_call_text: str | None = None) -> ChatResponse:
    """Execute a tool, then let the model reply using its result."""
    tool_call_text = tool_call_text or format_tool_call(tool_name, arguments)
    tool_result = execute_tool(session, tool_name, arguments)
    tool_result.pop("is_guilty", None)  # never send internal fields anywhere

    turn = tool_turn_messages(user_message, tool_call_text, tool_result)

    if tool_name == "make_accusation" and "accused" in tool_result:
        reply = _accusation_reply(tool_result)
    else:
        reply = run_followup(_model, _tokenizer, _device, session,
                             user_message, tool_call_text, tool_result)
    return _respond(session, turn, reply, tool_name, tool_result)


@router.get("/")
def root():
    return {
        "name": "AI Detective Game API",
        "version": "1.1.0",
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
    """A typed message: the model decides which tool to call, if any."""
    session = _get_active_session(request.session_id)
    session.turn_count += 1

    raw_response = run_turn(_model, _tokenizer, _device, session, request.message)
    tool_call = parse_tool_call(raw_response)

    if tool_call is None:
        if "<tool_call>" in raw_response:
            # The model tried to call a tool but wrote broken JSON. Don't show it.
            reply = ("I didn't quite follow that. Try rephrasing, or use the "
                     "suspect and evidence cards.")
        else:
            reply = raw_response
        return _respond(session, [{"role": "user", "content": request.message}], reply)

    if tool_call["name"] == "make_accusation":
        # Ending the game is too important to leave to how the model read one
        # sentence ("I think it might be..."). Ask the player to confirm.
        suspect, error = find_suspect(session.case, tool_call["arguments"].get("suspect_name", ""))
        turn = [{"role": "user", "content": request.message}]
        if error:
            return _respond(session, turn, f"Who do you want to accuse? {error}")
        return _respond(
            session, turn,
            f"Accusing {suspect['name']} will close the case. Confirm in the accusation dialog.",
            pending_accusation=suspect["name"],
        )

    # Keep the exact text the model wrote: the follow-up sees its own call.
    raw_call = raw_response[:raw_response.index("</tool_call>") + len("</tool_call>")]
    return _run_tool_turn(session, request.message, tool_call["name"],
                          tool_call["arguments"], tool_call_text=raw_call)


# Button clicks map straight to a tool: no model pass needed to pick it.
_ACTIONS = {
    "interrogate": ("interrogate_suspect",
                    lambda t: {"suspect_name": t, "question": "Where were you, and what did you see?"},
                    "I want to interrogate {}."),
    "examine": ("examine_evidence", lambda t: {"evidence_name": t}, "Examine the {}."),
    "alibi": ("check_alibi", lambda t: {"suspect_name": t, "claimed_time": ""},
              "Check {}'s alibi for the time of the crime."),
    "timeline": ("review_timeline", lambda t: {}, "Show me the timeline."),
    "hint": ("request_hint", lambda t: {}, "I need a hint."),
    "accuse": ("make_accusation", lambda t: {"suspect_name": t, "reasoning": ""}, "I accuse {}."),
}


@router.post("/action", response_model=ChatResponse)
def action(request: ActionRequest):
    """A button click (suspect card, evidence card, quick action, accusation)."""
    session = _get_active_session(request.session_id)
    tool_name, make_args, message = _ACTIONS[request.action]
    needs_target = "{}" in message
    if needs_target and not request.target:
        raise HTTPException(400, f"Action '{request.action}' needs a target.")

    session.turn_count += 1
    return _run_tool_turn(session, message.format(request.target), tool_name,
                          make_args(request.target))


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

"""Tool execution - the actual game logic."""

import random
from game_state import GameSession


def get_crime_time(case: dict) -> str:
    return case.get("murder_time") or case.get("crime_time") or case.get("last_seen", "")


def interrogate_suspect(session: GameSession, args: dict) -> dict:
    name = args.get("suspect_name", "")
    suspect = next((s for s in session.case["suspects"] if s["name"] == name), None)
    if not suspect:
        return {"error": f"Suspect '{name}' not found."}

    session.interrogated_suspects.add(name)
    return {
        "suspect": suspect["name"],
        "age": suspect["age"],
        "occupation": suspect["occupation"],
        "personality": suspect["personality"],
        "behavior": suspect["behavior_description"],
        "relationship": suspect["relationship_to_victim"],
        "knowledge": suspect["knowledge"],
    }


def examine_evidence(session: GameSession, args: dict) -> dict:
    name = args.get("evidence_name", "").lower()
    evidence = next(
        (e for e in session.case["evidence"]
         if e["name"].lower() in name or name in e["name"].lower()),
        None
    )
    if not evidence:
        return {"error": f"Evidence '{args.get('evidence_name')}' not found."}

    session.discovered_evidence.add(evidence["name"])
    return {
        "evidence": evidence["name"],
        "category": evidence["category"],
        "description": evidence["description"],
        "points_to": evidence["points_to"],
    }


def check_alibi(session: GameSession, args: dict) -> dict:
    name = args.get("suspect_name", "")
    claimed_time = args.get("claimed_time", "")
    claimed_location = args.get("claimed_location", "")

    suspect = next((s for s in session.case["suspects"] if s["name"] == name), None)
    if not suspect:
        return {"error": f"Suspect '{name}' not found."}

    crime_time = get_crime_time(session.case)
    verified = not (suspect["is_guilty"] and claimed_time == crime_time)
    session.alibis_checked.add(f"{name}@{claimed_time}")

    return {
        "suspect": name,
        "time": claimed_time,
        "claimed_location": claimed_location,
        "verified": verified,
        "notes": "Confirmed by other witnesses." if verified else "No witnesses can corroborate.",
    }


def review_timeline(session: GameSession, args: dict) -> dict:
    return {
        "timeline": session.case["timeline"],
        "crime_time": get_crime_time(session.case),
        "crime_type": session.case["type"],
    }


def request_hint(session: GameSession, args: dict) -> dict:
    session.hints_used += 1
    crime_time = get_crime_time(session.case)
    hints = [
        f"Have you checked all alibis around {crime_time}? One might not hold up.",
        f"Look closely at the {random.choice(session.case['evidence'])['name']}.",
        "One suspect's personality might be hiding something.",
        "The motive is key. Who had the most to gain?",
        "Cross-reference what suspects told you against the physical evidence.",
    ]
    return {"hint": random.choice(hints), "hints_used": session.hints_used}


def make_accusation(session: GameSession, args: dict) -> dict:
    name = args.get("suspect_name", "")
    case = session.case
    correct = name == case["guilty_suspect"]
    session.game_over = True
    session.solved = correct

    if correct:
        guilty = next(s for s in case["suspects"] if s["is_guilty"])
        return {
            "accused": name,
            "correct": True,
            "the_truth": guilty["secret"],
            "motive": case.get("motive", "unknown"),
            "message": "CASE SOLVED!",
            "turns_taken": session.turn_count,
            "hints_used": session.hints_used,
        }
    return {
        "accused": name,
        "correct": False,
        "actual_guilty": case["guilty_suspect"],
        "message": "CASE FAILED. You accused the wrong person.",
        "turns_taken": session.turn_count,
    }


# Tool registry — maps tool names to handler functions
TOOL_REGISTRY = {
    "interrogate_suspect": interrogate_suspect,
    "examine_evidence": examine_evidence,
    "check_alibi": check_alibi,
    "review_timeline": review_timeline,
    "show_timeline": review_timeline,  # alias the model sometimes uses
    "request_hint": request_hint,
    "make_accusation": make_accusation,
}


def execute_tool(session: GameSession, tool_name: str, arguments: dict) -> dict:
    """Dispatch a tool call to the right handler."""
    handler = TOOL_REGISTRY.get(tool_name)
    if not handler:
        return {"error": f"Unknown tool: {tool_name}"}
    return handler(session, arguments)
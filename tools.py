"""Tool execution - the actual game logic."""

import random
import re

from game_state import GameSession


def get_crime_time(case: dict) -> str:
    return case.get("murder_time") or case.get("crime_time") or case.get("last_seen", "")


# ---------------------------------------------------------------- lookups

def find_suspect(case: dict, name: str) -> tuple[dict | None, str | None]:
    """Find a suspect by a full or partial name, case-insensitively.

    Returns (suspect, None) on a match, or (None, error message) when nothing
    matches or the name is ambiguous. Several cases have suspects sharing a first
    or last name (e.g. Felix and Michael Okafor), so an exact full name always
    wins, and a partial name only counts when it points to exactly one person.
    """
    query = " ".join((name or "").lower().split())
    if not query:
        return None, "No suspect name given."
    suspects = case["suspects"]

    for s in suspects:
        if s["name"].lower() == query:
            return s, None

    matches = [
        s for s in suspects
        if query in s["name"].lower().split()           # "felix" or "okafor"
        or s["name"].lower() in query                     # "mr felix okafor"
        or (len(query) >= 4 and query in s["name"].lower())
    ]
    if not matches:
        # The model sometimes invents a first name ("James Chen" for Chen).
        # Accept it when exactly one suspect shares a name word with the query.
        words = set(query.split())
        matches = [s for s in suspects if words & set(s["name"].lower().split())]
    if len(matches) == 1:
        return matches[0], None
    if matches:
        names = " or ".join(s["name"] for s in matches)
        return None, f"'{name}' is ambiguous: did you mean {names}?"
    return None, f"Suspect '{name}' not found."


def find_evidence(case: dict, name: str) -> dict | None:
    # "vehicle_tracking" or "vehicle-tracking" -> "vehicle tracking"
    query = " ".join(re.sub(r"[_\-]+", " ", name or "").lower().split())
    if not query:
        return None
    return next(
        (e for e in case["evidence"]
         if e["name"].lower() in query or query in e["name"].lower()),
        None,
    )


_TIME = re.compile(r"(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)?", re.I)


def to_minutes(text: str) -> int | None:
    """'20:30', '8:30pm', '8.30 p.m.', '8pm' -> minutes after midnight."""
    m = _TIME.search(text or "")
    if not m:
        return None
    hour, minute = int(m.group(1)), int(m.group(2) or 0)
    suffix = (m.group(3) or "").lower().replace(".", "")
    if suffix == "pm" and hour < 12:
        hour += 12
    elif suffix == "am" and hour == 12:
        hour = 0
    if hour > 23 or minute > 59:
        return None
    return hour * 60 + minute


def nearest_slot(alibi: dict, claimed_time: str, default: str) -> str:
    """Map a free-form time onto the nearest time the suspect's alibi records."""
    wanted = to_minutes(claimed_time)
    if wanted is None:
        wanted = to_minutes(default)
    slots = [(to_minutes(t), t) for t in alibi]
    slots = [(m, t) for m, t in slots if m is not None]
    if wanted is None or not slots:
        return default
    return min(slots, key=lambda mt: abs(mt[0] - wanted))[1]


def stated_whereabouts(entry: str) -> str:
    """The suspect's own account. The data marks the culprit's lie with
    'Claims to have been'; the player should only see what was said."""
    return re.sub(r"^Claims to have been", "was", entry)


# ---------------------------------------------------------------- tools

def interrogate_suspect(session: GameSession, args: dict) -> dict:
    suspect, error = find_suspect(session.case, args.get("suspect_name", ""))
    if error:
        return {"error": error}

    session.interrogated_suspects.add(suspect["name"])
    result = {
        "suspect": suspect["name"],
        "age": suspect["age"],
        "occupation": suspect["occupation"],
        "personality": suspect["personality"],
        "behavior": suspect["behavior_description"],
        "relationship": suspect["relationship_to_victim"],
        "knowledge": suspect["knowledge"],
    }
    if args.get("question"):
        # Lets the follow-up reply answer what was actually asked.
        result["question"] = args["question"]
    return result


def examine_evidence(session: GameSession, args: dict) -> dict:
    evidence = find_evidence(session.case, args.get("evidence_name", ""))
    if not evidence:
        return {"error": f"Evidence '{args.get('evidence_name')}' not found."}

    session.discovered_evidence.add(evidence["name"])

    # The case data names the culprit on about half of all evidence. Passing that
    # on made one click enough to solve a case, so say *that* it matters and how
    # to follow it up, never *who* it points to.
    if evidence["points_to"] == "inconclusive":
        significance = "Inconclusive on its own."
    else:
        significance = (
            "Significant. It implicates whoever cannot account for their "
            f"whereabouts at {get_crime_time(session.case)}. Check the suspects' alibis."
        )
    return {
        "evidence": evidence["name"],
        "category": evidence["category"],
        "description": evidence["description"],
        "points_to": significance,
    }


def check_alibi(session: GameSession, args: dict) -> dict:
    suspect, error = find_suspect(session.case, args.get("suspect_name", ""))
    if error:
        return {"error": error}

    crime_time = get_crime_time(session.case)
    alibi = suspect.get("alibi", {})
    time = nearest_slot(alibi, args.get("claimed_time", ""), crime_time)
    entry = alibi.get(time, "")

    # Corroborated unless the suspect lied (the culprit at the time of the crime)
    # or was alone. Innocent suspects who were alone are deliberate red herrings:
    # witness statements from interrogations tell them apart.
    lied = suspect["is_guilty"] and time == crime_time
    verified = bool(entry) and not lied and "alone" not in entry.lower()
    session.alibis_checked.add(f"{suspect['name']}@{time}")

    return {
        "suspect": suspect["name"],
        "time": time,
        "claimed_location": args.get("claimed_location") or stated_whereabouts(entry),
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
        "Witnesses notice where people go. Ask suspects what they saw.",
    ]
    return {"hint": random.choice(hints), "hints_used": session.hints_used}


def make_accusation(session: GameSession, args: dict) -> dict:
    case = session.case
    suspect, error = find_suspect(case, args.get("suspect_name", ""))
    if error:
        # A bad name must not end the game.
        return {"error": error}

    name = suspect["name"]
    correct = name == case["guilty_suspect"]
    session.game_over = True
    session.solved = correct

    if correct:
        return {
            "accused": name,
            "correct": True,
            "the_truth": suspect["secret"],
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


# Names the model uses for real tools (seen in the evals). Only clear synonyms:
# a guess like "start investigation" -> timeline would act on a misreading.
TOOL_ALIASES = {
    "interrogate": "interrogate_suspect",
    "question_suspect": "interrogate_suspect",
    "examine": "examine_evidence",
    "inspect_evidence": "examine_evidence",
    "alibi": "check_alibi",
    "verify_alibi": "check_alibi",
    "timeline": "review_timeline",
    "get_timeline": "review_timeline",
    "hint": "request_hint",
    "get_hint": "request_hint",
    "request_clue": "request_hint",
    "request_clues": "request_hint",
    "accuse": "make_accusation",
    "accuse_suspect": "make_accusation",
}


def canonical_tool_name(name: str) -> str:
    """'Interrogate', 'request clues' -> the registered tool name."""
    key = re.sub(r"[\s\-]+", "_", name.strip().lower())
    return key if key in TOOL_REGISTRY else TOOL_ALIASES.get(key, name)


def execute_tool(session: GameSession, tool_name: str, arguments: dict) -> dict:
    """Dispatch a tool call to the right handler."""
    handler = TOOL_REGISTRY.get(canonical_tool_name(tool_name))
    if not handler:
        return {"error": f"Unknown tool: {tool_name}"}
    if not isinstance(arguments, dict):
        arguments = {}
    return handler(session, arguments)

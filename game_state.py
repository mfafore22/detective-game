"""Game session state management."""


class GameSession:
    """Tracks the state of a single player's game."""

    def __init__(self, session_id: str, case: dict):
        self.session_id = session_id
        self.case = case
        # One entry per turn: the list of messages that turn added
        # (player message, optional tool call + tool response, reply).
        self.history: list[list[dict]] = []
        self.discovered_evidence = set()
        self.interrogated_suspects = set()
        self.alibis_checked = set()
        self.hints_used = 0
        self.turn_count = 0
        self.game_over = False
        self.solved = False

    def to_dict(self):
        return {
            "session_id": self.session_id,
            "case_id": self.case["id"],
            "case_type": self.case["type"],
            "turn_count": self.turn_count,
            "game_over": self.game_over,
            "solved": self.solved,
            "discovered_evidence": list(self.discovered_evidence),
            "interrogated_suspects": list(self.interrogated_suspects),
            "alibis_checked": sorted(self.alibis_checked),
            "hints_used": self.hints_used,
        }


# In-memory session store. For production, swap for Redis or a database.
SESSIONS: dict[str, GameSession] = {}
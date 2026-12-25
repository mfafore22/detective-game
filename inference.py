"""Model inference and tool call parsing."""

import json
import threading

import torch
from transformers import StoppingCriteria, StoppingCriteriaList

from config import MAX_NEW_TOKENS, TEMPERATURE, TOP_P, MAX_HISTORY_TURNS
from game_state import GameSession
from tools import canonical_tool_name


TOOL_CALL_END = "</tool_call>"

# One model, many requests: FastAPI runs sync endpoints in a thread pool, so
# without this two players would run generate() at the same time and fight
# over the same CPU cores (both get slower). Serialise access instead.
_generate_lock = threading.Lock()


class StopOnText(StoppingCriteria):
    """Stop generating once `text` appears in the newly generated tokens."""

    def __init__(self, tokenizer, prompt_len: int, text: str):
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self.text = text

    def __call__(self, input_ids, scores, **kwargs) -> torch.BoolTensor:
        # Only decode the tail: cheap, and enough to catch the closing tag.
        done = [
            self.text in self.tokenizer.decode(row[self.prompt_len:][-12:], skip_special_tokens=True)
            for row in input_ids
        ]
        return torch.tensor(done, dtype=torch.bool, device=input_ids.device)


def _load_json(body: str) -> dict | None:
    """json.loads, repairing the model's most common slip: a missing '}'."""
    for attempt in (body, body + "}" * (body.count("{") - body.count("}"))):
        try:
            parsed = json.loads(attempt)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            continue
    return None


def parse_tool_call(text: str) -> dict | None:
    """Extract and parse a tool call from model output.

    Tolerant on purpose: the evals showed most bad calls were near misses
    (a missing brace, `interrogate` for `interrogate_suspect`), which the game
    can understand instead of failing.
    """
    start = text.find("<tool_call>")
    if start == -1:
        return None
    body = text[start + len("<tool_call>"):]
    end = body.find(TOOL_CALL_END)
    body = body[:end] if end != -1 else body
    brace = body.find("{")
    if brace == -1:
        return None
    parsed = _load_json(body[brace:].strip())
    if not parsed or not parsed.get("name"):
        return None
    arguments = parsed.get("arguments")
    return {
        "name": canonical_tool_name(str(parsed["name"])),
        "arguments": arguments if isinstance(arguments, dict) else {},
    }


def format_tool_call(name: str, arguments: dict) -> str:
    """Render a tool call exactly the way the model writes one."""
    return f'<tool_call>{json.dumps({"name": name, "arguments": arguments})}</tool_call>'


def build_system_prompt(case: dict) -> str:
    """Build the system prompt for a case."""
    suspect_names = ", ".join(s["name"] for s in case["suspects"])
    evidence_names = ", ".join(e["name"] for e in case["evidence"])
    return (
        "You are an AI detective game master. You manage crime investigations, suspects, "
        "evidence, and the case timeline. You can call tools to interrogate suspects, "
        "examine evidence, check alibis, review the timeline, and process accusations.\n\n"
        f"Current case: {case['summary']}\n"
        f"Suspects: {suspect_names}\n"
        f"Evidence: {evidence_names}\n\n"
        "Never reveal the guilty party until the player makes an accusation."
    )


def build_messages(session: GameSession, *extra: dict) -> list:
    """System prompt + the last few complete turns + this turn's messages."""
    messages = [{"role": "system", "content": build_system_prompt(session.case)}]
    for turn in session.history[-MAX_HISTORY_TURNS:]:
        messages.extend(turn)
    messages.extend(extra)
    return messages


def generate(model, tokenizer, device, messages: list, *,
             sample: bool = True, stop_text: str | None = None) -> str:
    """Run the model on a list of messages and return the response text."""
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]

    kwargs = dict(max_new_tokens=MAX_NEW_TOKENS, pad_token_id=tokenizer.eos_token_id)
    if sample:
        kwargs.update(do_sample=True, temperature=TEMPERATURE, top_p=TOP_P)
    else:
        kwargs.update(do_sample=False)
    if stop_text:
        kwargs["stopping_criteria"] = StoppingCriteriaList(
            [StopOnText(tokenizer, prompt_len, stop_text)]
        )

    with _generate_lock, torch.inference_mode():
        outputs = model.generate(**inputs, **kwargs)

    response = tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=True)
    return response.strip()


def run_turn(model, tokenizer, device, session: GameSession, user_message: str) -> str:
    """First pass for a typed message: decide which tool to call (or just reply).

    Greedy decoding makes tool calls repeatable, and generation stops right after
    </tool_call> instead of running on to MAX_NEW_TOKENS. A plain-text reply is
    not cut short: it still gets the full token budget.
    """
    messages = build_messages(session, {"role": "user", "content": user_message})
    return generate(model, tokenizer, device, messages, sample=False, stop_text=TOOL_CALL_END)


def tool_turn_messages(user_message: str, tool_call_text: str, tool_result: dict) -> list:
    """The messages of a tool-using turn, in the format the model was trained on."""
    return [
        {"role": "user", "content": user_message},
        {"role": "assistant", "content": tool_call_text},
        {"role": "user", "content": f"[Tool Response]: {json.dumps(tool_result)}"},
    ]


def run_followup(model, tokenizer, device, session: GameSession,
                 user_message: str, tool_call_text: str, tool_result: dict) -> str:
    """After a tool call, feed the result back to the model for a final response."""
    messages = build_messages(session, *tool_turn_messages(user_message, tool_call_text, tool_result))
    return generate(model, tokenizer, device, messages)

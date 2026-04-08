"""Model inference and tool call parsing."""

import json
import re
import torch

from config import MAX_NEW_TOKENS, TEMPERATURE, TOP_P, MAX_HISTORY_TURNS
from game_state import GameSession


TOOL_CALL_PATTERN = re.compile(r'<tool_call>\s*(\{.*?\})\s*</tool_call>', re.DOTALL)


def parse_tool_call(text: str) -> dict | None:
    """Extract and parse a tool call from model output."""
    match = TOOL_CALL_PATTERN.search(text)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(1))
        return {"name": parsed.get("name"), "arguments": parsed.get("arguments", {})}
    except json.JSONDecodeError:
        return None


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


def generate(model, tokenizer, device, messages: list) -> str:
    """Run the model on a list of messages and return the response text."""
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    response = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )
    return response.strip()


def run_turn(model, tokenizer, device, session: GameSession, user_message: str) -> str:
    """Run one turn of inference for a user message (without tool handling)."""
    messages = [{"role": "system", "content": build_system_prompt(session.case)}]
    messages.extend(session.history[-MAX_HISTORY_TURNS:])
    messages.append({"role": "user", "content": user_message})
    return generate(model, tokenizer, device, messages)


def run_followup(model, tokenizer, device, session: GameSession,
                 user_message: str, first_response: str, tool_result: dict) -> str:
    """After a tool call, feed the result back to the model for a final response."""
    messages = [{"role": "system", "content": build_system_prompt(session.case)}]
    messages.extend(session.history[-MAX_HISTORY_TURNS:])
    messages.append({"role": "user", "content": user_message})
    messages.append({"role": "assistant", "content": first_response})
    messages.append({
        "role": "user",
        "content": f"[Tool Response]: {json.dumps(tool_result)}"
    })
    return generate(model, tokenizer, device, messages)
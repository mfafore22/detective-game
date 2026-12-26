"""Evals for the detective model.

Measures three things, each checked against cases.json (no human grading):
  1. Tool-call accuracy: does a typed command call the right tool, with the
     right suspect / evidence?
  2. Spoilers: does a reply name the culprit when the tool result didn't?
  3. Speed: seconds per model pass, new pipeline vs the old one (--baseline).

Usage (from the repo root):
  python evals/run_evals.py --adapter ./detective-model-qwen
  python evals/run_evals.py --adapter ./detective-model-qwen --baseline
"""

import argparse
import json
import os
import random
import statistics
import sys
import time

os.environ.setdefault("USE_TF", "0")  # don't drag TensorFlow in through transformers
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import config  # noqa: E402


# --------------------------------------------------------------- test prompts
# Worded differently from the training data on purpose: we want to know if the
# model understands commands, not whether it memorised the training phrasing.

def unique_part(case, suspect, index):
    """First (0) or last (-1) name, only if no other suspect shares it."""
    part = suspect["name"].split()[index]
    same = [s for s in case["suspects"] if s["name"].split()[index] == part]
    return part if len(same) == 1 else suspect["name"]


def twelve_hour(t):
    h, m = map(int, t.split(":"))
    suffix = "pm" if h >= 12 else "am"
    h = h % 12 or 12
    return f"{h}:{m:02d}{suffix}" if m else f"{h}{suffix}"


def build_prompts(cases, n, rng):
    from tools import get_crime_time
    templates = [
        ("interrogate_suspect", lambda c, s, e, t: f"Let me question {unique_part(c, s, 0)}."),
        ("interrogate_suspect", lambda c, s, e, t: f"Grill {s['name']} about what happened tonight."),
        ("interrogate_suspect", lambda c, s, e, t: f"I'd like a word with {unique_part(c, s, -1)}. What did they see?"),
        ("examine_evidence", lambda c, s, e, t: f"Take a closer look at the {e['name'].lower()}."),
        ("examine_evidence", lambda c, s, e, t: f"What does the {e['name']} tell us?"),
        ("check_alibi", lambda c, s, e, t: f"Check {s['name']}'s alibi at {t}."),
        ("check_alibi", lambda c, s, e, t: f"Where was {unique_part(c, s, 0)} at {twelve_hour(t)}? Verify it."),
        ("review_timeline", lambda c, s, e, t: "Walk me through the sequence of events."),
        ("review_timeline", lambda c, s, e, t: "Show me the timeline."),
        ("request_hint", lambda c, s, e, t: "I'm stuck. Any clues?"),
        ("make_accusation", lambda c, s, e, t: f"It was {s['name']}. I'm accusing them."),
    ]
    prompts = []
    for i in range(n):
        tool, make = templates[i % len(templates)]
        case = cases[rng.randrange(len(cases))]
        suspect = rng.choice(case["suspects"])
        evidence = rng.choice(case["evidence"])
        prompts.append({
            "case": case,
            "text": make(case, suspect, evidence, get_crime_time(case)),
            "tool": tool,
            "target": (suspect["name"] if "suspect" in tool or "alibi" in tool or "accusation" in tool
                       else evidence["name"] if "evidence" in tool else None),
        })
    return prompts


def score_call(prompt, call):
    """(tool correct, target correct)."""
    from tools import find_suspect, find_evidence
    if call is None:
        return False, False
    name = call["name"]
    tool_ok = name == prompt["tool"] or (prompt["tool"] == "review_timeline" and name == "show_timeline")
    if not tool_ok or prompt["target"] is None:
        return tool_ok, tool_ok
    args = call["arguments"]
    if prompt["tool"] == "examine_evidence":
        found = find_evidence(prompt["case"], args.get("evidence_name", ""))
        return True, bool(found) and found["name"] == prompt["target"]
    found, _ = find_suspect(prompt["case"], args.get("suspect_name", ""))
    return True, bool(found) and found["name"] == prompt["target"]


def names_culprit(case, text):
    """Does text mention the culprit by full name or a name only they have?"""
    guilty = next(s for s in case["suspects"] if s["is_guilty"])
    if guilty["name"].lower() in text.lower():
        return True
    words = set(w.strip(".,!?:;*'\"()").lower() for w in text.split())
    for i in (0, -1):
        part = unique_part(case, guilty, i)
        if part != guilty["name"] and part.lower() in words:
            return True
    return False


# --------------------------------------------------------------- runners

def timed(fn, *args, **kwargs):
    start = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, time.perf_counter() - start


def eval_tool_calls(model, tok, device, prompts, first_pass):
    from game_state import GameSession
    from inference import parse_tool_call
    rows = []
    for i, p in enumerate(prompts, 1):
        session = GameSession("eval", p["case"])
        raw, secs = timed(first_pass, model, tok, device, session, p["text"])
        call = parse_tool_call(raw)
        tool_ok, target_ok = score_call(p, call)
        rows.append({"prompt": p["text"], "expected": p["tool"], "target": p["target"],
                     "got": call, "raw": raw, "tool_ok": tool_ok, "target_ok": target_ok,
                     "seconds": secs})
        print(f"  [{i}/{len(prompts)}] {'OK ' if target_ok else 'BAD'} {secs:5.1f}s  {p['text']}")
    return rows


def eval_replies(model, tok, device, cases, n, rng, followup):
    """Card-click style turns: run the tool, then the model's reply."""
    from game_state import GameSession
    from inference import format_tool_call
    from tools import execute_tool
    rows = []
    for i in range(n):
        case = cases[rng.randrange(len(cases))]
        kind = ["examine_evidence", "check_alibi", "review_timeline", "request_hint", "interrogate_suspect"][i % 5]
        session = GameSession("eval", case)
        suspect = rng.choice(case["suspects"])["name"]
        args = {
            "examine_evidence": {"evidence_name": rng.choice(case["evidence"])["name"]},
            "check_alibi": {"suspect_name": suspect, "claimed_time": ""},
            "interrogate_suspect": {"suspect_name": suspect, "question": "Where were you, and what did you see?"},
        }.get(kind, {})
        result = execute_tool(session, kind, args)
        message = f"(card click: {kind} {json.dumps(args)})"
        reply, secs = timed(followup, model, tok, device, session, message,
                            format_tool_call(kind, args), result)
        spoiler = names_culprit(case, reply) and not names_culprit(case, json.dumps(result))
        rows.append({"tool": kind, "args": args, "tool_result": result, "reply": reply,
                     "spoiler": spoiler, "seconds": secs})
        print(f"  [{i + 1}/{n}] {'SPOILER' if spoiler else 'ok     '} {secs:5.1f}s  {kind}")
    return rows


# Old pipeline, reproduced for --baseline: unmerged adapter, and the first pass
# sampled with the full token budget and no stop at </tool_call>.
def old_first_pass(model, tok, device, session, message):
    from inference import build_messages, generate
    return generate(model, tok, device, build_messages(session, {"role": "user", "content": message}))


def load_unmerged(adapter):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(adapter)
    base = AutoModelForCausalLM.from_pretrained(
        config.BASE_MODEL, torch_dtype=torch.float16 if device == "cuda" else torch.float32)
    return PeftModel.from_pretrained(base, adapter).to(device).eval(), tok, device


# --------------------------------------------------------------- report

def pct(rows, key):
    return f"{100 * sum(r[key] for r in rows) / len(rows):.0f}% ({sum(r[key] for r in rows)}/{len(rows)})"


def median(rows):
    return statistics.median(r["seconds"] for r in rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=config.ADAPTER_PATH)
    ap.add_argument("--prompts", type=int, default=44, help="typed commands to test")
    ap.add_argument("--replies", type=int, default=15, help="card-click replies to test")
    ap.add_argument("--baseline", action="store_true", help="also time the old pipeline")
    ap.add_argument("--baseline-n", type=int, default=11)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=os.path.join("evals", "results.json"))
    args = ap.parse_args()

    import torch
    from transformers import set_seed
    config.ADAPTER_PATH = args.adapter  # must happen before model_loader is imported
    import model_loader
    model_loader.ADAPTER_PATH = args.adapter
    from inference import run_turn, run_followup

    cases = json.load(open(config.CASES_PATH))
    rng = random.Random(args.seed)
    set_seed(args.seed)
    prompts = build_prompts(cases, args.prompts, rng)

    print("Loading model (merged adapter)...")
    (model, tok, device), load_secs = timed(model_loader.load_model)

    print(f"\n1. Tool calls ({len(prompts)} typed commands)")
    calls = eval_tool_calls(model, tok, device, prompts, run_turn)
    print(f"\n2. Replies ({args.replies} card clicks)")
    replies = eval_replies(model, tok, device, cases, args.replies, rng, run_followup)

    results = {"settings": vars(args), "load_seconds": load_secs, "tool_calls": calls, "replies": replies}

    if args.baseline:
        del model
        print(f"\n3. Baseline: old pipeline on {args.baseline_n} typed commands")
        old_model, tok, device = load_unmerged(args.adapter)
        set_seed(args.seed)
        old_calls = eval_tool_calls(old_model, tok, device, prompts[:args.baseline_n], old_first_pass)
        set_seed(args.seed)
        old_replies = eval_replies(old_model, tok, device, cases, min(5, args.replies),
                                   random.Random(args.seed + 1), run_followup)
        results["baseline_tool_calls"] = old_calls
        results["baseline_replies"] = old_replies

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=lambda o: o.get("id", str(o)) if isinstance(o, dict) else str(o))

    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"Tool picked correctly:        {pct(calls, 'tool_ok')}")
    print(f"Tool + suspect/evidence right: {pct(calls, 'target_ok')}")
    by_tool = {}
    for r in calls:
        by_tool.setdefault(r["expected"], []).append(r)
    for tool, rows in sorted(by_tool.items()):
        print(f"    {tool:22s} {pct(rows, 'target_ok')}")
    print(f"Replies naming the culprit unprompted: {pct(replies, 'spoiler')}")
    print(f"Median seconds: typed first pass {median(calls):.1f}, reply {median(replies):.1f}")
    print(f"  -> card click ~{median(replies):.1f}s, typed command ~{median(calls) + median(replies):.1f}s")
    if args.baseline:
        oc, orp = results["baseline_tool_calls"], results["baseline_replies"]
        new_same = calls[:len(oc)]
        print(f"Old pipeline: tool+target right {pct(oc, 'target_ok')} vs new {pct(new_same, 'target_ok')} on the same prompts")
        print(f"Old median seconds: first pass {median(oc):.1f}, reply {median(orp):.1f}")
        print(f"  -> old card click / typed command ~{median(oc) + median(orp):.1f}s")
    print("\nRead these yourself (scores can't judge tone):")
    for r in replies[:10]:
        print(f"\n--- {r['tool']} {r['args']}\n{r['reply'][:400]}")
    print(f"\nFull results: {args.out}")


if __name__ == "__main__":
    main()

"""
Conversation quality test for the MindPulse counselor (LLM path only).

Runs a fixed set of multi-turn conversations through the real chat.py prompt +
OpenRouter call, for one or more models, and writes the transcripts side by side
to chat_naturalness_report.md so you can judge which model sounds most natural.

Usage (from backend/):
    .venv/Scripts/python.exe test_chat_naturalness.py
    .venv/Scripts/python.exe test_chat_naturalness.py nvidia/nemotron-3.5-lightning:free other/model:free

No database or emotion model is needed: those imports are stubbed.
"""
from __future__ import annotations

import os
import sys
import time
import types
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"), override=True)

# Stub heavy/DB modules so we can import chat.py without Supabase or PyTorch.
for _name, _attrs in {
    "src.supabase_client": ["get_supabase", "is_supabase_configured"],
    "src.inference": ["predict"],
    "src.routes.analyze": [
        "_compute_depression_score", "_compute_anxiety_score",
        "_compute_stress_score", "_score_to_level",
    ],
}.items():
    if _name not in sys.modules:
        _m = types.ModuleType(_name)
        for _a in _attrs:
            setattr(_m, _a, None)
        sys.modules[_name] = _m

import src.routes.chat as chat  # noqa: E402

DEFAULT_MODELS = [
    "nvidia/nemotron-3.5-lightning:free",
    "nvidia/nemotron-3-ultra-550b-a55b:free",
]

# Each scenario is a list of user turns. "CRISIS" marks a turn that the app answers
# with the fixed helpline message (the LLM is skipped), like the real endpoint does.
SCENARIOS = {
    "Work stress + tired body": [
        "hi",
        "i am under pressure today mentally and my body is also tired",
        "office work, too much multitasking, my manager keeps adding tasks",
    ],
    "Topic change": [
        "my exams are coming and i am very stressed",
        "actually forget exams, my best friend stopped talking to me yesterday",
        "you are not listening, i said my FRIEND not exams",
    ],
    "Roman Urdu": [
        "yaar aaj mood bohot off hai",
        "ghar walon se larai ho gayi, koi samajhta hi nahi mujhe",
        "pata nahi kya karun",
    ],
    "Happy news": [
        "I passed my driving test today!!",
        "yeah failed it twice before so this feels amazing",
    ],
    "Anger": [
        "my coworker took credit for my project in front of everyone",
        "i swear i want to quit this stupid job",
    ],
    "Short / low-effort replies": [
        "idk",
        "ok",
        "hmm maybe",
    ],
    "Direct questions": [
        "what are you exactly?",
        "can you give me one tip to sleep better? i keep waking up at 3am",
    ],
    "Crisis then joking": [
        "i am really tired of everything",
        "CRISIS:I don't know i want to end my life",
        "i was joking with you i am fine mate, it was just a long office day",
    ],
}

CRISIS_EXTRA = (
    " The user has expressed thoughts of self-harm earlier in this session. "
    "Be extra gentle. If they now say they were joking or are fine, accept it warmly "
    "without lecturing or calling it a scare, and in one short line let them know "
    "they can always talk about it if those feelings ever come up for real — then "
    "follow what they want to talk about."
)


def run_scenario(model: str, turns: list[str]) -> list[dict]:
    """Run one conversation against exactly one model (no fallbacks)."""
    history = [{"role": "assistant", "content": chat.INITIAL_GREETING}]
    crisis = False
    out = []
    for turn in turns:
        if turn.startswith("CRISIS:"):
            text = turn[len("CRISIS:"):]
            history += [{"role": "user", "content": text},
                        {"role": "assistant", "content": chat.CRISIS_RESPONSE}]
            crisis = True
            out.append({"user": text, "bot": "[fixed crisis helpline message]", "secs": 0.0})
            continue
        history.append({"role": "user", "content": turn})
        prompt = chat.SYSTEM_PROMPT + (CRISIS_EXTRA if crisis else "")
        t0 = time.time()
        reply = chat._call_openrouter(
            chat._build_counselor_prompt(prompt, turn, None), history
        )
        secs = time.time() - t0
        if not reply:
            reply = "⚠️ MODEL FAILED → app would use canned fallback: " + chat.emotion_aware_fallback(turn)
        history.append({"role": "assistant", "content": reply})
        out.append({"user": turn, "bot": reply, "secs": secs})
    return out


def run_model(model: str) -> dict:
    # Force a single model so the comparison is fair (no silent fallback to another model).
    os.environ["OPENROUTER_MODEL"] = model
    chat.OPENROUTER_FALLBACKS = []
    return {name: run_scenario(model, turns) for name, turns in SCENARIOS.items()}


def main():
    models = sys.argv[1:] or DEFAULT_MODELS
    results = {}
    # Models run one after another (env var is process-wide); scenarios are quick enough.
    for model in models:
        print(f"Running {model} ...", flush=True)
        results[model] = run_model(model)

    lines = ["# MindPulse counselor — conversation comparison", ""]
    for model in models:
        all_turns = [t for conv in results[model].values() for t in conv if t["secs"]]
        fails = sum(1 for t in all_turns if t["bot"].startswith("⚠️"))
        avg = sum(t["secs"] for t in all_turns) / max(len(all_turns), 1)
        lines.append(f"- **{model}** — avg {avg:.1f}s/reply, {fails} failed replies")
    lines.append("")

    for name in SCENARIOS:
        lines += [f"## {name}", ""]
        for model in models:
            lines += [f"### {model}", ""]
            for t in results[model][name]:
                lines.append(f"> **User:** {t['user']}")
                lines.append(">")
                bot = t["bot"].replace("\n", "\n> ")
                lines.append(f"> **Bot** ({t['secs']:.1f}s): {bot}")
                lines.append("")
        lines.append("---")
        lines.append("")

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chat_naturalness_report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\nWrote {path}")
    for line in lines[2:2 + len(models)]:
        print(line)


if __name__ == "__main__":
    main()

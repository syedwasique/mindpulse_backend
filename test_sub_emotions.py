"""
Integration test for Tier-2 granular sub-emotions.

Checks:
  1. /analyze keeps every original response key (backward compatibility) and adds
     'sub_emotions' + 'dominant_sub_emotion'; breakdown has 5 items summing to 100
     and belongs to the FINAL predicted label.
  2. /analyze/pdf renders with the new section (server-side and client-payload paths).
  3. Chat per-message analysis carries sub_emotions and the session report contains
     a 'sub_emotion_profile'; the screening PDF builds.
  4. Spot-check sentences land in a sensible sub-emotion.

Run from backend/:  .venv/Scripts/python.exe test_sub_emotions.py
"""
from __future__ import annotations

import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# supabase isn't needed for these tests; stub it if the package is missing.
try:
    import supabase  # noqa: F401
except ImportError:
    _m = types.ModuleType("supabase")
    _m.create_client = lambda *a, **k: None
    _m.Client = object
    sys.modules["supabase"] = _m

from flask import Flask  # noqa: E402

from src.routes import analyze as analyze_routes  # noqa: E402
from src.routes import chat as chat_routes  # noqa: E402

ORIGINAL_ANALYZE_KEYS = {
    "text", "sentiment", "sentiment_score", "predicted_label", "all_scores",
    "psychological_states", "flagged", "risk_level", "is_sarcastic", "keyword_flags",
}

SPOT_CHECKS = [
    ("I miss my grandmother so much since she passed away", "Grief & Heartbreak"),
    ("Thank you so much, I'm really grateful for your help", "Gratitude & Thankfulness"),
    ("I have three deadlines tomorrow and my boss keeps adding work", "Overwhelm & Workload"),
    ("It's 3am and I still can't sleep, my mind won't stop", "Restlessness & Agitation"),
    ("My best friend betrayed me and told everyone my secret", "Betrayal & Disappointment"),
    ("The meeting has been moved to 3pm on Friday", "Pragmatic & Informational"),
    ("I passed my driving test today, so proud of myself!", "Pride & Accomplishment"),
    ("I feel so alone, nobody ever texts me", "Loneliness & Isolation"),
]

failures = []


def check(cond, msg):
    print(("  PASS " if cond else "  FAIL ") + msg)
    if not cond:
        failures.append(msg)


def main():
    app = Flask(__name__)
    app.register_blueprint(analyze_routes.bp)
    app.register_blueprint(chat_routes.bp)
    os.environ.pop("SUPABASE_URL", None)  # never write to the real DB from tests
    client = app.test_client()

    print("\n[1] /analyze backward compatibility + new keys")
    r = client.post("/analyze", json={"text": "I have so many deadlines and I can't cope anymore"})
    data = r.get_json()
    check(r.status_code == 200, f"status 200 (got {r.status_code})")
    missing = ORIGINAL_ANALYZE_KEYS - set(data)
    check(not missing, f"all original keys present (missing: {sorted(missing)})")
    sub = data.get("sub_emotions") or {}
    bd = sub.get("breakdown") or {}
    check(len(bd) == 5, f"5 sub-emotions returned ({len(bd)})")
    check(abs(sum(bd.values()) - 100.0) < 0.05, f"breakdown sums to 100 ({sum(bd.values()):.2f})")
    check(sub.get("primary") == data["predicted_label"], "breakdown matches final predicted_label")
    check(data.get("dominant_sub_emotion") == sub.get("dominant"), "dominant_sub_emotion consistent")
    print(f"     -> {data['predicted_label']} / {sub.get('dominant')} {list(bd.values())}")

    print("\n[2] /analyze/pdf")
    r = client.post("/analyze/pdf", json={"text": "I feel so alone, nobody ever texts me"})
    check(r.status_code == 200 and r.data[:4] == b"%PDF", "server-side PDF generated")
    r = client.post("/analyze/pdf", json=data)
    check(r.status_code == 200 and r.data[:4] == b"%PDF", "client-payload PDF generated")
    legacy = {k: v for k, v in data.items() if k not in ("sub_emotions", "dominant_sub_emotion")}
    r = client.post("/analyze/pdf", json=legacy)
    check(r.status_code == 200 and r.data[:4] == b"%PDF", "old payload without sub_emotions still works")

    print("\n[3] Chat analysis + session report")
    texts = ["exams are next week and I have so much to study",
             "I can't sleep at night thinking about it",
             "my friend also stopped talking to me, I feel alone"]
    msgs = []
    for i, t in enumerate(texts):
        a = chat_routes.analyze_user_message(t)
        check("sub_emotions" in a and bool(a["sub_emotions"].get("breakdown")), f"message {i+1} has sub_emotions")
        msgs.append({"role": "user", "text": t, "msg_index": 2 * i + 1, "analysis_json": a})
    report = chat_routes.aggregate_session(msgs, "test_session")
    prof = report.get("sub_emotion_profile") or {}
    check(bool(prof.get("profile")), "report has sub_emotion_profile")
    check(abs(sum(p["share"] for p in prof["profile"]) - 100) < 1.5 or len(prof["profile"]) == 8,
          "profile shares add up (top-8 view)")
    check(report.get("dominant_sub_emotion") == prof.get("dominant"), "report dominant_sub_emotion consistent")
    print(f"     -> dominant: {prof.get('dominant')}; top: {[(p['name'], p['share']) for p in prof['profile'][:3]]}")
    empty = chat_routes.aggregate_session([], "empty")
    check("sub_emotion_profile" in empty, "empty session report still has the key")

    # Screening PDF via the real route with a fake Supabase row
    class _Q:
        def __init__(self, rows): self.rows = rows
        def select(self, *a, **k): return self
        def eq(self, *a, **k): return self
        def execute(self): return types.SimpleNamespace(data=self.rows)

    class _SB:
        def table(self, name): return _Q([{"report_json": report}])

    chat_routes.get_supabase = lambda: _SB()
    chat_routes.is_supabase_configured = lambda: True
    r = client.get("/chat/session/test_session/report/pdf")
    check(r.status_code == 200 and r.data[:4] == b"%PDF", "screening PDF generated")

    print("\n[4] Spot checks (end-to-end through predict)")
    hits = 0
    for text, expected in SPOT_CHECKS:
        d = client.post("/analyze", json={"text": text}).get_json()
        got = d.get("dominant_sub_emotion")
        ok = got == expected
        hits += ok
        print(f"  {'OK  ' if ok else 'MISS'} {d['predicted_label']:<16} {str(got):<28} expected {expected} | {text}")
    print(f"  spot-check accuracy: {hits}/{len(SPOT_CHECKS)} (informational)")

    print("\n" + ("ALL CHECKS PASSED" if not failures else f"{len(failures)} CHECK(S) FAILED: {failures}"))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())

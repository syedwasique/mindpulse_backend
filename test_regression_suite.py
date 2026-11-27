"""
MindPulse Tier-1 Regression Suite
=================================

Measures the primary 5-class prediction of src.inference.predict() on:

  * legacy   — every labelled case from the existing test_*.py files (what the
               rule layer was originally tuned on; guards against regressions)
  * hard_dev — new tricky cases (negation, double negation, small talk, indirect
               stress, sarcasm, Roman Urdu) — may be inspected while tuning
  * holdout  — written BEFORE the arbitration change and only scored at the end;
               this is the unbiased number to report

A case may accept alternates when the sentence is genuinely ambiguous
(e.g. "it's fine" → Neutral or Happy). "NOT:<label>" means any label except that.

Usage (from backend/):
    .venv/Scripts/python.exe test_regression_suite.py --save baseline
    .venv/Scripts/python.exe test_regression_suite.py --save after --compare baseline
Results are written to evaluation/regression_<name>.json and a markdown summary.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import sys
import time
from collections import defaultdict

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
OUT_DIR = os.path.join(BASE, "evaluation")

H, N, A, D, G = "Happy/Positive", "Neutral", "Anxious/Stress", "Depressed/Sad", "Anger/Hostility"
LABELS = {H, N, A, D, G}
LABEL_ALIASES = {"Angry/Irritated": G, "Anxious/Stressed": A, "Happy": H, "Sad": D}

# (text, accepted labels, tag)
HARD_DEV = [
    # negation that keeps a positive / calm meaning
    ("I don't hate my job, it's fine", [N, H], "negation-positive"),
    ("honestly life is good, nothing to complain about", [H], "negation-positive"),
    ("it is not like I am not happy with my life I am, of course, but I remember the old days those days were real gold", [H, N], "double-negation"),
    ("I'm not worried about the exam at all, I prepared well", [H, N], "negation-positive"),
    ("Nothing bad happened today, it was a calm day", [N, H], "negation-positive"),
    ("I can't complain, things are going well", [H], "negation-positive"),
    ("I've never felt this relaxed before", [H], "negation-positive"),
    ("No stress this week, finally a proper break", [H], "negation-positive"),
    ("I'm not angry anymore, we talked it out", [H, N], "negation-positive"),
    ("don't worry about me, I'm doing great", [H], "negation-positive"),
    ("there's nothing wrong, I'm just relaxing at home", [N, H], "negation-positive"),
    ("I don't regret moving here at all, best decision ever", [H], "negation-positive"),
    # negation that IS negative
    ("I'm not okay, everything feels heavy", [D], "negation-negative"),
    ("I don't feel happy anymore", [D], "negation-negative"),
    ("I can't stop worrying about tomorrow", [A], "negation-negative"),
    ("Nobody listens to me at home", [D], "negation-negative"),
    ("I don't think I can handle another week like this", [A, D], "negation-negative"),
    ("nothing I do is ever good enough for them", [D, G], "negation-negative"),
    # small talk / neutral
    ("nothing just wanted to talk to someone", [N, D], "small-talk"),
    ("hi how are you", [N, H], "small-talk"),
    ("just checking in", [N], "small-talk"),
    ("what time does the library open", [N], "small-talk"),
    ("I had rice for lunch", [N], "small-talk"),
    ("I'm watching a movie right now", [N, H], "small-talk"),
    ("ok", [N], "small-talk"),
    # indirect stress
    ("I have three deadlines tomorrow and my boss keeps adding work", [A], "indirect-stress"),
    ("two exams on the same day and I haven't started studying", [A], "indirect-stress"),
    ("rent is due friday and my salary hasn't come yet", [A], "indirect-stress"),
    ("my manager wants the report by tonight and I'm only halfway done", [A], "indirect-stress"),
    # indirect sadness / anger
    ("I eat alone every day and nobody texts me", [D], "indirect-sad"),
    ("my dog died this morning", [D], "indirect-sad"),
    ("everyone forgot my birthday", [D], "indirect-sad"),
    ("they cancelled my order again without telling me", [G], "indirect-anger"),
    ("my brother broke my laptop and laughed about it", [G], "indirect-anger"),
    ("the shopkeeper overcharged me and then shouted at me", [G], "indirect-anger"),
    # plain positive
    ("I just got my admission to the university of my dreams, I'm very excited to start my new journey", [H], "positive"),
    ("my exam went better than I expected", [H], "positive"),
    ("we had a lovely family dinner tonight", [H], "positive"),
    ("I miss my school days but I love my life now", [H, N], "mixed"),
    # sarcasm
    ("Oh great, my laptop crashed again. Just perfect.", ["NOT:" + H], "sarcasm"),
    ("wow another 3 hour traffic jam, I just love this city", ["NOT:" + H], "sarcasm"),
    # Roman Urdu
    ("yaar aaj bohot khush hoon, result acha aaya", [H], "roman-urdu"),
    ("bohot tension hai exams ki", [A], "roman-urdu"),
    ("mujhe koi samajhta nahi, akela feel hota hai", [D], "roman-urdu"),
    ("us ne mera kaam kharab kar diya, bohot gussa aa raha hai", [G], "roman-urdu"),
    ("kal subah 9 baje class hai", [N], "roman-urdu"),
]

# Written before any code change; do not tune rules against these.
HOLDOUT = [
    ("I don't dislike my roommate, we get along okay", [N, H], "negation-positive"),
    ("work has been nothing but smooth this month", [H, N], "negation-positive"),
    ("I'm not stressed about the move, everything is packed", [N, H], "negation-positive"),
    ("there's no reason to be upset, the problem got fixed", [H, N], "negation-positive"),
    ("I never thought I'd enjoy cooking this much", [H], "negation-positive"),
    ("not a single bad thing happened on the trip", [H], "negation-positive"),
    ("I couldn't be happier with how the project turned out", [H], "negation-positive"),
    ("no complaints from me, the service was excellent", [H], "negation-positive"),
    ("I'm not sad that it ended, it was time to move on", [N, H], "double-negation"),
    ("it's not that I don't like my job, I just want a change", [N, A], "double-negation"),
    ("I don't feel like myself lately and nothing helps", [D], "negation-negative"),
    ("I can't sleep no matter what I try", [A, D], "negation-negative"),
    ("no one even noticed I was gone", [D], "negation-negative"),
    ("I'm not fine, I'm just pretending to be", [D], "negation-negative"),
    ("I never get a break from all this pressure", [A], "negation-negative"),
    ("hey, what's up", [N, H], "small-talk"),
    ("I'm on my way to the bus stop", [N], "small-talk"),
    ("can you recommend a good book?", [N], "small-talk"),
    ("I just finished my tea", [N, H], "small-talk"),
    ("nothing much, just sitting here", [N], "small-talk"),
    ("my thesis is due monday and my laptop keeps crashing", [A, G], "indirect-stress"),
    ("I have to pay the fees tomorrow and I'm still short", [A], "indirect-stress"),
    ("the interview is in an hour and my hands are shaking", [A], "indirect-stress"),
    ("so many emails piled up while I was sick", [A], "indirect-stress"),
    ("my best friend moved abroad and I feel so empty", [D], "indirect-sad"),
    ("I failed the course again even after studying every day", [D, A], "indirect-sad"),
    ("I sat in my car and cried after the call", [D], "indirect-sad"),
    ("someone keyed my car in the parking lot", [G], "indirect-anger"),
    ("my landlord kept my deposit for no reason", [G], "indirect-anger"),
    ("he lied to my face and then blamed me", [G], "indirect-anger"),
    ("the referee was completely unfair to our team", [G], "indirect-anger"),
    ("my sister had a healthy baby girl today", [H], "positive"),
    ("I finally paid off my student loan", [H], "positive"),
    ("the sunset at the beach was beautiful", [H], "positive"),
    ("we won the cricket match in the last over", [H], "positive"),
    ("I got promoted and my team threw me a party", [H], "positive"),
    ("I used to hate mornings but now I enjoy my walks", [H], "mixed"),
    ("the exam was hard but I think I passed", [H, N], "mixed"),
    ("yeah thanks a lot for waking me up at 4am, really kind of you", ["NOT:" + H], "sarcasm"),
    ("fantastic, the power went out right before my presentation", ["NOT:" + H], "sarcasm"),
    ("aaj ka din bohot acha guzra, sab ke saath maza aaya", [H], "roman-urdu"),
    ("dimag kharab ho gaya hai kaam ki wajah se", [A, G], "roman-urdu"),
    ("dil bohot udaas hai aaj", [D], "roman-urdu"),
    ("mujhe bohot gussa aa raha hai us par", [G], "roman-urdu"),
    ("main market ja raha hoon", [N], "roman-urdu"),
]

LEGACY_FILES = ["test_edge_cases.py", "test_all_classes.py", "test_depression.py",
                "test_balance.py", "test_positive_non_happy.py"]


def _norm(label):
    label = LABEL_ALIASES.get(label, label)
    return label if label in LABELS else None


def load_legacy() -> list:
    """Collect (text, expected[, alternates]) tuples from existing test files via AST (no execution)."""
    cases, seen = [], set()
    for fname in LEGACY_FILES:
        path = os.path.join(BASE, fname)
        if not os.path.exists(path):
            continue
        tree = ast.parse(open(path, encoding="utf-8").read())
        for node in ast.walk(tree):
            if not isinstance(node, ast.Tuple) or len(node.elts) < 2:
                continue
            if not all(isinstance(e, ast.Constant) or isinstance(e, (ast.List, ast.Tuple)) for e in node.elts[:3]):
                continue
            text, exp = node.elts[0], node.elts[1]
            if not (isinstance(text, ast.Constant) and isinstance(text.value, str)
                    and isinstance(exp, ast.Constant) and isinstance(exp.value, str)):
                continue
            label = _norm(exp.value)
            if not label or len(text.value.split()) < 1:
                continue
            accepted = [label]
            if len(node.elts) >= 3 and isinstance(node.elts[2], (ast.List, ast.Tuple)):
                accepted += [l for l in (_norm(e.value) for e in node.elts[2].elts if isinstance(e, ast.Constant)) if l]
            key = text.value.strip().lower()
            if key in seen:
                continue
            seen.add(key)
            cases.append((text.value, accepted, f"legacy:{fname[5:-3]}"))

    # Files whose list holds plain strings with one implicit expected label.
    for fname, var, label in IMPLICIT_LABEL_FILES:
        path = os.path.join(BASE, fname)
        if not os.path.exists(path):
            continue
        tree = ast.parse(open(path, encoding="utf-8").read())
        for node in ast.walk(tree):
            if (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == var for t in node.targets)
                    and isinstance(node.value, ast.List)):
                for e in node.value.elts:
                    if isinstance(e, ast.Constant) and isinstance(e.value, str):
                        key = e.value.strip().lower()
                        if key not in seen:
                            seen.add(key)
                            cases.append((e.value, [label], f"legacy:{fname[5:-3]}"))
    return cases


IMPLICIT_LABEL_FILES = [
    ("test_depression.py", "test_suite", D),
    ("test_positive_non_happy.py", "sentences", H),
]


def is_correct(pred: str, accepted: list) -> bool:
    for a in accepted:
        if a.startswith("NOT:"):
            if pred != a[4:]:
                return True
        elif pred == a:
            return True
    return False


def run(cases: list, predict) -> list:
    out = []
    for text, accepted, tag in cases:
        r = predict(text)
        pred = r.get("predicted_label", "ERROR") if isinstance(r, dict) else "ERROR"
        out.append({"text": text, "accepted": accepted, "tag": tag, "pred": pred,
                    "confidence": r.get("confidence") if isinstance(r, dict) else None,
                    "ok": is_correct(pred, accepted)})
    return out


def summarize(results: dict) -> dict:
    s = {}
    for split, rows in results.items():
        by_tag = defaultdict(lambda: [0, 0])
        for r in rows:
            by_tag[r["tag"]][0] += r["ok"]
            by_tag[r["tag"]][1] += 1
        s[split] = {"correct": sum(r["ok"] for r in rows), "total": len(rows),
                    "by_tag": {t: {"correct": c, "total": n} for t, (c, n) in sorted(by_tag.items())}}
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", default="latest", help="name for this run's results file")
    ap.add_argument("--compare", default=None, help="name of an earlier run to diff against")
    ap.add_argument("--no-holdout", action="store_true", help="skip the holdout split (use while tuning)")
    args = ap.parse_args()

    from src.inference import predict
    predict("warm up")
    splits = {"legacy": load_legacy(), "hard_dev": HARD_DEV}
    if not args.no_holdout:
        splits["holdout"] = HOLDOUT

    t0 = time.time()
    results = {name: run(cases, predict) for name, cases in splits.items()}
    summary = summarize(results)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, f"regression_{args.save}.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2)

    print(f"\n=== Regression suite '{args.save}' ({time.time() - t0:.0f}s) ===")
    for split, s in summary.items():
        print(f"{split:<9} {s['correct']:>3}/{s['total']:<3} = {100 * s['correct'] / max(s['total'], 1):5.1f}%")

    if args.compare:
        path = os.path.join(OUT_DIR, f"regression_{args.compare}.json")
        old = json.load(open(path, encoding="utf-8"))
        print(f"\n--- vs '{args.compare}' ---")
        for split, rows in results.items():
            if split not in old["results"]:
                continue
            prev = {r["text"]: r for r in old["results"][split]}
            o = old["summary"][split]
            print(f"{split:<9} {o['correct']}/{o['total']} -> {summary[split]['correct']}/{summary[split]['total']}")
            for r in rows:
                p = prev.get(r["text"])
                if p and p["ok"] != r["ok"]:
                    mark = "FIXED " if r["ok"] else "BROKE "
                    print(f"   {mark}[{r['tag']}] {p['pred']} -> {r['pred']} (want {'/'.join(r['accepted'])}) | {r['text'][:80]}")

    print("\nFailures:")
    for split, rows in results.items():
        for r in rows:
            if not r["ok"]:
                print(f"  [{split}/{r['tag']}] got {r['pred']} want {'/'.join(r['accepted'])} | {r['text'][:90]}")


if __name__ == "__main__":
    main()

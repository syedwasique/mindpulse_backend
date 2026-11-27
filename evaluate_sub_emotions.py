"""
MindPulse — Tier-2 Sub-Emotion Evaluation on Google GoEmotions
==============================================================

GoEmotions (Demszky et al., ACL 2020) contains 58k Reddit comments labelled with 27
fine-grained emotions + neutral. 19 of those labels correspond directly to 17 of
our 25 sub-emotions, so we can measure Tier-2 on real, human-labelled text.

Protocol (no test-set leakage):
  * Only comments with exactly ONE GoEmotions label that maps to our taxonomy.
  * Each label capped per split (default 400) so 'neutral' doesn't dominate.
  * Hyper-parameters (softmax temperature, keyword boost) are tuned on the DEV split.
  * Final numbers are reported once on the held-out TEST split.

Two evaluations:
  1. Tier-2 isolated ("oracle category"): given the true primary category, does
     Tier-2 pick the right sub-emotion among its 5?  Chance = 20%.
  2. End-to-end (--e2e): full predict() pipeline — Tier-1 category AND Tier-2
     sub-emotion must both be correct.

Ablation rows: embedding-only, keyword-only, and combined (production).

Usage (from backend/):
    .venv/Scripts/python.exe evaluate_sub_emotions.py              # Tier-2 isolated
    .venv/Scripts/python.exe evaluate_sub_emotions.py --e2e 300    # + end-to-end on 300 test items

Outputs: evaluation/sub_emotion_eval_report.md and evaluation/sub_emotion_eval_results.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

import torch  # noqa: E402

from src import sub_emotions as se  # noqa: E402

DATA_DIR = os.path.join(BASE, "data", "goemotions")
OUT_DIR = os.path.join(BASE, "evaluation")

GOEMOTIONS_TO_SUB = se.GOEMOTIONS_TO_SUB


# Hand-written MindPulse check set: 2 NEW sentences for every one of the 25 sub-emotions
# (not used as anchors) - covers the 7 sub-emotions GoEmotions cannot measure.
CHECK_SET = [
    ("Happy/Positive", "Joy & Excitement", "OMG we're going to Hunza next week, I can't contain myself"),
    ("Happy/Positive", "Joy & Excitement", "Eid shopping with my cousins was the most fun ever"),
    ("Happy/Positive", "Gratitude & Thankfulness", "My neighbour drove me to the hospital at midnight, I owe him so much"),
    ("Happy/Positive", "Gratitude & Thankfulness", "Thanks everyone for the birthday wishes, it means a lot"),
    ("Happy/Positive", "Hope & Optimism", "Next semester is a fresh start and I think I'll do well"),
    ("Happy/Positive", "Hope & Optimism", "The doctor said recovery is possible, so I'm staying positive"),
    ("Happy/Positive", "Contentment & Relief", "The biopsy came back benign, I can finally sleep tonight"),
    ("Happy/Positive", "Contentment & Relief", "Quiet Sunday morning, chai and a book, life feels gentle"),
    ("Happy/Positive", "Pride & Accomplishment", "I cleared my CSS exam after three attempts"),
    ("Happy/Positive", "Pride & Accomplishment", "Built my first website from scratch and it actually works"),
    ("Depressed/Sad", "Hopelessness & Despair", "Whatever I try, my life stays the same mess, there's no point"),
    ("Depressed/Sad", "Hopelessness & Despair", "I don't think things will ever be okay for me again"),
    ("Depressed/Sad", "Loneliness & Isolation", "I eat lunch alone every day, nobody even asks how I am"),
    ("Depressed/Sad", "Loneliness & Isolation", "Even in a house full of people I feel completely unseen"),
    ("Depressed/Sad", "Grief & Heartbreak", "My uncle passed away last week and I keep crying at night"),
    ("Depressed/Sad", "Grief & Heartbreak", "Five years together and she just ended it, my heart is in pieces"),
    ("Depressed/Sad", "Guilt & Regret", "I yelled at my little sister and now I feel horrible about it"),
    ("Depressed/Sad", "Guilt & Regret", "I wish I had visited my grandfather before he died"),
    ("Depressed/Sad", "Emptiness & Burnout", "I don't feel sad or happy, just nothing, like I'm on autopilot"),
    ("Depressed/Sad", "Emptiness & Burnout", "Can't even get out of bed, everything feels heavy and pointless"),
    ("Anxious/Stress", "Panic & Acute Fear", "I suddenly couldn't breathe in the lift and thought I was going to die"),
    ("Anxious/Stress", "Panic & Acute Fear", "There was a loud bang outside and I'm still shaking with fear"),
    ("Anxious/Stress", "Overwhelm & Workload", "Two exams, a project and my part-time job all this week, I'm drowning"),
    ("Anxious/Stress", "Overwhelm & Workload", "My boss dumped another report on me and I haven't finished yesterday's"),
    ("Anxious/Stress", "Worry & Overthinking", "What if my parents find out and they're disappointed in me?"),
    ("Anxious/Stress", "Worry & Overthinking", "I keep thinking about what I said in the meeting, did they hate it?"),
    ("Anxious/Stress", "Restlessness & Agitation", "It's 4am and my brain won't stop, I've been awake all night"),
    ("Anxious/Stress", "Restlessness & Agitation", "I can't sit still today, my leg keeps bouncing and I feel wired"),
    ("Anxious/Stress", "Insecurity & Self-Doubt", "Everyone in my class is smarter, I don't belong here"),
    ("Anxious/Stress", "Insecurity & Self-Doubt", "I'm afraid they'll laugh at me if I speak up in class"),
    ("Anger/Hostility", "Frustration & Annoyance", "Load shedding again during my online class, so irritating"),
    ("Anger/Hostility", "Frustration & Annoyance", "The printer jammed for the tenth time today, ugh"),
    ("Anger/Hostility", "Resentment & Bitterness", "My parents always praise my brother and never notice me"),
    ("Anger/Hostility", "Resentment & Bitterness", "I did all the work and my groupmate got the credit, I can't let it go"),
    ("Anger/Hostility", "Indignation & Outrage", "How dare that shopkeeper insult an old woman like that"),
    ("Anger/Hostility", "Indignation & Outrage", "This injustice is outrageous, the guilty walk free every time"),
    ("Anger/Hostility", "Betrayal & Disappointment", "My closest friend told everyone my secret"),
    ("Anger/Hostility", "Betrayal & Disappointment", "He swore he'd come to my graduation and never showed up"),
    ("Anger/Hostility", "Contempt & Disgust", "Those people who mock the poor are absolutely disgusting"),
    ("Anger/Hostility", "Contempt & Disgust", "Such a fake hypocrite, it makes me sick to look at him"),
    ("Neutral", "Calm & Objective", "I went to the bank and then picked up my brother from school"),
    ("Neutral", "Calm & Objective", "It rained a little in the evening"),
    ("Neutral", "Curiosity & Inquiry", "How do noise-cancelling headphones actually work?"),
    ("Neutral", "Curiosity & Inquiry", "Does anyone know a good place to learn Python for free?"),
    ("Neutral", "Contemplation & Insight", "I realized I only feel stressed when I skip breakfast"),
    ("Neutral", "Contemplation & Insight", "Looking back, moving cities taught me to be independent"),
    ("Neutral", "Pragmatic & Informational", "Class is cancelled tomorrow, assignment due Monday at 5pm"),
    ("Neutral", "Pragmatic & Informational", "Please bring two passport photos for the application"),
    ("Neutral", "Ambivalent & Uncertain", "I don't know if I should take the job or not, both have pros and cons"),
    ("Neutral", "Ambivalent & Uncertain", "Maybe I'll go, maybe I won't, I haven't decided"),
]

TEMPERATURES = [0.03, 0.05, 0.07, 0.10, 0.15, 0.20, 0.30]
BOOSTS = [0.0, 0.03, 0.06, 0.10, 0.15, 0.20, 0.30]


def load_split(split: str, cap: int, seed: int = 13) -> list:
    with open(os.path.join(DATA_DIR, "emotions.txt"), encoding="utf-8") as f:
        names = [l.strip() for l in f if l.strip()]
    rows = []
    with open(os.path.join(DATA_DIR, f"{split}.tsv"), encoding="utf-8") as f:
        for text, labels, _id in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            ids = labels.split(",")
            if len(ids) != 1:
                continue
            lab = names[int(ids[0])]
            if lab in GOEMOTIONS_TO_SUB:
                cat, sub = GOEMOTIONS_TO_SUB[lab]
                rows.append({"text": text, "go_label": lab, "category": cat, "sub": sub})
    rng = random.Random(seed)
    rng.shuffle(rows)
    per, out = Counter(), []
    for r in rows:
        if per[r["go_label"]] < cap:
            per[r["go_label"]] += 1
            out.append(r)
    return out


def metrics(golds: list, preds: list) -> dict:
    labels = sorted(set(golds))
    acc = sum(g == p for g, p in zip(golds, preds)) / max(len(golds), 1)
    per = {}
    f1s = []
    for lab in labels:
        tp = sum(1 for g, p in zip(golds, preds) if g == lab and p == lab)
        fp = sum(1 for g, p in zip(golds, preds) if g != lab and p == lab)
        fn = sum(1 for g, p in zip(golds, preds) if g == lab and p != lab)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[lab] = {"precision": prec, "recall": rec, "f1": f1, "support": tp + fn}
        f1s.append(f1)
    return {"accuracy": acc, "macro_f1": sum(f1s) / max(len(f1s), 1), "per_class": per, "n": len(golds)}


def predict_isolated(rows, embs, temperature, boost, keyword_only=False):
    preds = []
    for r, e in zip(rows, embs):
        if keyword_only:
            hits = se._keyword_hits(r["category"], r["text"])
            names = se.sub_emotion_names(r["category"])
            preds.append(names[max(range(len(hits)), key=lambda i: hits[i])] if max(hits) > 0 else "(no keyword: abstain)")
            continue
        bd = se.score_category(r["category"], e, r["text"], temperature=temperature, keyword_boost=boost)
        preds.append(next(iter(bd)))
    return preds


def top2_accuracy(rows, embs, temperature, boost):
    ok = 0
    for r, e in zip(rows, embs):
        bd = se.score_category(r["category"], e, r["text"], temperature=temperature, keyword_boost=boost)
        ok += r["sub"] in list(bd)[:2]
    return ok / max(len(rows), 1)


def mean_confidence(rows, embs, temperature, boost):
    tops = [next(iter(se.score_category(r["category"], e, r["text"], temperature, boost).values()))
            for r, e in zip(rows, embs)]
    return sum(tops) / max(len(tops), 1)


def nll(rows, embs, temperature, boost):
    """Negative log-likelihood of the gold sub-emotion — used to calibrate temperature."""
    import math
    tot = 0.0
    for r, e in zip(rows, embs):
        bd = se.score_category(r["category"], e, r["text"], temperature, boost)
        tot -= math.log(max(bd.get(r["sub"], 0.0), 0.05) / 100.0)
    return tot / max(len(rows), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=400, help="max examples per GoEmotions label per split")
    ap.add_argument("--e2e", type=int, default=0, help="also run full end-to-end predict() on N test items")
    args = ap.parse_args()

    from src import inference
    print("Loading model + Tier-2 prototypes ...", flush=True)
    inference._load_models()
    if not se.is_ready():
        sys.exit("Tier-2 prototypes not available")

    dev, test = load_split("dev", args.cap), load_split("test", args.cap)
    print(f"dev={len(dev)}  test={len(test)}  (single-label, mapped, cap {args.cap}/label)", flush=True)

    t0 = time.time()
    dev_emb = inference.embed_texts([r["text"] for r in dev])
    test_emb = inference.embed_texts([r["text"] for r in test])
    print(f"embedded in {time.time() - t0:.0f}s", flush=True)

    # ── tune on DEV ───────────────────────────────────────────────────────────
    # Ranking (accuracy / macro-F1) depends only on the keyword boost; temperature only
    # changes how confident the percentages are, so it is calibrated separately by NLL.
    grid = []
    for b in BOOSTS:
        m = metrics([r["sub"] for r in dev], predict_isolated(dev, dev_emb, 0.10, b))
        grid.append({"boost": b, "dev_macro_f1": m["macro_f1"], "dev_accuracy": m["accuracy"]})
    # Occam rule: smallest boost within 1 macro-F1 point of the best (keeps distributions soft,
    # so cue words cannot single-handedly force 100% onto one sub-emotion).
    top_f1 = max(g["dev_macro_f1"] for g in grid)
    best_boost = min(g["boost"] for g in grid if g["dev_macro_f1"] >= top_f1 - 0.01)
    calib = [{"temperature": t, "dev_nll": nll(dev, dev_emb, t, best_boost)} for t in TEMPERATURES]
    best_temp = min(calib, key=lambda c: c["dev_nll"])["temperature"]
    print(f"best on dev: keyword_boost={best_boost}, temperature={best_temp}", flush=True)

    # ── report once on TEST ───────────────────────────────────────────────────
    golds = [r["sub"] for r in test]
    rows_out = {}
    rows_out["Embedding only (no keywords)"] = metrics(golds, predict_isolated(test, test_emb, best_temp, 0.0))
    rows_out["Keyword only (no embedding)"] = metrics(golds, predict_isolated(test, test_emb, best_temp, 0.0, keyword_only=True))
    final = metrics(golds, predict_isolated(test, test_emb, best_temp, best_boost))
    rows_out["Hybrid: embedding + keywords (MindPulse)"] = final
    maj = Counter(golds)
    by_cat_major = {}
    for r in test:
        by_cat_major.setdefault(r["category"], Counter())[r["sub"]] += 1
    majority_preds = [by_cat_major[r["category"]].most_common(1)[0][0] for r in test]
    rows_out["Majority-class baseline"] = metrics(golds, majority_preds)

    # Hand-written 25-way coverage check (oracle category, production settings)
    chk_emb = inference.embed_texts([t for _, _, t in CHECK_SET])
    chk_rows = [{"category": c, "sub": sub, "text": t} for c, sub, t in CHECK_SET]
    chk_golds = [r["sub"] for r in chk_rows]
    chk = {
        "Embedding only": metrics(chk_golds, predict_isolated(chk_rows, chk_emb, best_temp, 0.0)),
        "Hybrid (MindPulse)": metrics(chk_golds, predict_isolated(chk_rows, chk_emb, best_temp, best_boost)),
    }
    chk_preds = predict_isolated(chk_rows, chk_emb, best_temp, best_boost)
    chk_miss = [(r["text"], r["sub"], p) for r, p in zip(chk_rows, chk_preds) if p != r["sub"]]
    top2 = top2_accuracy(test, test_emb, best_temp, best_boost)

    per_cat = {}
    preds_final = predict_isolated(test, test_emb, best_temp, best_boost)
    for cat in se.CATEGORIES:
        idx = [i for i, r in enumerate(test) if r["category"] == cat]
        if idx:
            per_cat[cat] = metrics([golds[i] for i in idx], [preds_final[i] for i in idx])

    confusion = defaultdict(Counter)
    for g, p in zip(golds, preds_final):
        confusion[g][p] += 1

    e2e = None
    if args.e2e:
        sample = test[: args.e2e]
        cat_ok = both_ok = 0
        t1 = time.time()
        for r in sample:
            res = inference.predict(r["text"])
            if "error" in res:
                continue
            cat_ok += res["predicted_label"] == r["category"]
            both_ok += res["predicted_label"] == r["category"] and res.get("dominant_sub_emotion") == r["sub"]
        e2e = {"n": len(sample), "tier1_category_accuracy": cat_ok / len(sample),
               "end_to_end_accuracy": both_ok / len(sample),
               "tier2_accuracy_given_tier1_correct": both_ok / cat_ok if cat_ok else 0.0,
               "seconds": time.time() - t1}

    # ── write report ──────────────────────────────────────────────────────────
    os.makedirs(OUT_DIR, exist_ok=True)
    results = {
        "dataset": "GoEmotions (Demszky et al., 2020), single-label subset mapped to MindPulse sub-emotions",
        "mapping": GOEMOTIONS_TO_SUB, "dev_size": len(dev), "test_size": len(test),
        "tuning_grid_dev": grid, "temperature_calibration_dev": calib,
        "selected": {"keyword_boost": best_boost, "temperature": best_temp},
        "test": rows_out, "test_top2_accuracy": top2, "test_per_category": per_cat,
        "confusion": {g: dict(c) for g, c in confusion.items()}, "end_to_end": e2e,
        "check_set_25": {k: {"accuracy": v["accuracy"], "macro_f1": v["macro_f1"]} for k, v in chk.items()},
        "check_set_misses": chk_miss,
        "chance_level_accuracy": 0.20,
    }
    with open(os.path.join(OUT_DIR, "sub_emotion_eval_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    L = ["# Tier-2 Sub-Emotion Evaluation — GoEmotions", "",
         f"- Test items: **{len(test)}** single-label GoEmotions comments (dev {len(dev)} used only for tuning)",
         f"- Coverage: 19 GoEmotions labels → {len(set(v[1] for v in GOEMOTIONS_TO_SUB.values()))} of 25 MindPulse sub-emotions",
         f"- Selected on dev: keyword boost = {best_boost}, softmax temperature = {best_temp}",
         "- Setting: Tier-2 isolated — the true primary category is given; Tier-2 chooses 1 of its 5 sub-emotions (chance = 20%)",
         "", "| Method | Accuracy | Macro-F1 |", "|---|---|---|"]
    for name, m in rows_out.items():
        L.append(f"| {name} | {m['accuracy']*100:.1f}% | {m['macro_f1']*100:.1f}% |")
    L += [f"| Random chance | 20.0% | — |", "",
          f"**Top-2 accuracy (hybrid):** {top2*100:.1f}%", "",
          "## Per primary category (hybrid)", "", "| Category | n | Accuracy | Macro-F1 |", "|---|---|---|---|"]
    for cat, m in per_cat.items():
        L.append(f"| {cat} | {m['n']} | {m['accuracy']*100:.1f}% | {m['macro_f1']*100:.1f}% |")
    L += ["", "## Per sub-emotion (hybrid)", "", "| Sub-emotion | Support | Precision | Recall | F1 |", "|---|---|---|---|---|"]
    for lab, pc in sorted(final["per_class"].items(), key=lambda kv: -kv[1]["f1"]):
        L.append(f"| {lab} | {pc['support']} | {pc['precision']*100:.1f}% | {pc['recall']*100:.1f}% | {pc['f1']*100:.1f}% |")
    if e2e:
        L += ["", "## End-to-end (full pipeline, Tier-1 + Tier-2)", "",
              f"- Items: {e2e['n']}",
              f"- Tier-1 primary category correct: {e2e['tier1_category_accuracy']*100:.1f}%",
              f"- Tier-2 correct when Tier-1 correct: {e2e['tier2_accuracy_given_tier1_correct']*100:.1f}%",
              f"- Both correct (end-to-end): {e2e['end_to_end_accuracy']*100:.1f}%",
              "", "_Note: GoEmotions is Reddit text whose labels were not designed for MindPulse's categories, "
              "so Tier-1 category agreement here is lower than the 91.4% in-domain accuracy._"]
    L += ["", "## Hand-written check set (all 25 sub-emotions, 2 sentences each)", "",
          "| Method | Accuracy | Macro-F1 |", "|---|---|---|"]
    for name, m in chk.items():
        L.append(f"| {name} | {m['accuracy']*100:.1f}% | {m['macro_f1']*100:.1f}% |")
    if chk_miss:
        L += ["", "Misclassified check sentences:", ""]
        L += [f'- "{t}" - expected *{g}*, got *{p}*' for t, g, p in chk_miss]
    L += ["", "## Notes / limitations", "",
          "- 7 sub-emotions have no GoEmotions equivalent (Hopelessness & Despair, Loneliness & Isolation, "
          "Emptiness & Burnout, Overwhelm & Workload, Restlessness & Agitation, Resentment & Bitterness, "
          "Pragmatic & Informational); they are covered only by the hand-written check set. "
          "Hope & Optimism is approximated by GoEmotions 'optimism'.",
          "- Several mappings are approximate (e.g. GoEmotions 'disappointment' → Betrayal & Disappointment, "
          "'neutral' → Calm & Objective).",
          "- Errors in Tier-1 propagate to Tier-2 (inherent to hierarchical classification)."]
    with open(os.path.join(OUT_DIR, "sub_emotion_eval_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()

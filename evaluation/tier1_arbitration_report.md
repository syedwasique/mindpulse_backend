# Tier-1 Confidence-Gated Arbitration — Before / After

## Problem

`predict()` combines the fine-tuned hybrid RoBERTa model with a large keyword
rule layer. The rules could force a negative class to 85–99 % regardless of the
model, and their trigger words (`nothing`, `never`, `don't`, `hate`, `worry`, …)
were not negation-aware. Diagnostic run on our own labelled cases:

| System | Legacy cases (167) | Hard-dev cases (46) |
|---|---|---|
| Rules + model (original) | 144 (86.2 %) | 27 (58.7 %) |
| Neural model alone (no rules) | 158 (94.6 %) | 32 (69.6 %) |

In 18 legacy cases the model was correct at ≥ 97 % confidence and a rule
flipped it to a wrong label. In 3 cases the reverse held (model confidently
wrong on negated positives such as *"Nothing makes me feel good"*).

## Change (src/inference.py)

1. **Confidence gate (0.90).** If the neural model is ≥ 90 % confident, the rule
   layer may not change its label.
2. **High-precision veto.** The rules may still override a confident model when a
   narrow signal fires: negated positives (*"can't seem to feel happy"*), strong
   distress (*"hate myself"*, *"not good enough"*, *"hopeless"*), Roman-Urdu
   distress markers (the model has little Roman-Urdu exposure), or explicit sarcasm.
3. **Negation-aware rules.** Idioms whose negation carries a positive or calm
   meaning (*"nothing to complain about"*, *"don't hate"*, *"no stress"*, *"don't
   worry"*, *"not a single bad thing"*, double negation *"not like I'm not happy"*)
   are neutralised before the keyword rules run. Self-directed hate (*"hate
   myself"*, *"hate my life"*) is treated as a depressive marker, not anger.
4. Below the gate the original rule layer is unchanged. Model weights are untouched.

The gate threshold was chosen from a sweep on legacy + hard-dev only
(0.80–0.95 performed equally; 0.97+ degraded towards the original behaviour).

## Results

`holdout` was written before the change and scored once, after tuning finished.

| Split | Before | After | Change |
|---|---|---|---|
| Legacy (existing project tests, 167) | 86.2 % | **97.6 %** | +11.4 pts, 0 regressions |
| Hard-dev (46) | 58.7 % | **78.3 %** | +19.6 pts, 0 regressions |
| **Holdout (45, unseen)** | 71.1 % | **77.8 %** | +6.7 pts (4 fixed, 1 broken) |

### By phenomenon

| Category | Before | After |
|---|---|---|
| Negation with positive meaning (dev + holdout) | 8 / 19 | **19 / 19** |
| Double negation (dev + holdout) | 1 / 3 | 2 / 3 |
| Mixed (positive resolution) | 2 / 3 | 3 / 3 |
| Legacy cases that failed before: "emotion mentioned, neutral event" (e.g. *"I felt nervous, but the presentation started on time"*) | 0 / 6 | **6 / 6** |
| Legacy cases that failed before: positive with contrast / reverse sarcasm (e.g. *"I can't stand how beautiful this place is"*) | 0 / 12 | 10 / 12 |
| Indirect stress (no emotion words) | 3 / 8 | 3 / 8 |
| Indirect sadness | 3 / 6 | 2 / 6 |

### Independent check — GoEmotions (300 Reddit comments, not written by us)

| | Before | After |
|---|---|---|
| Tier-1 category agreement | 51.3 % | 51.7 % |
| Tier-1 + Tier-2 both correct | 29.0 % | 28.7 % |

No measurable change on general out-of-domain text: the gate does not hurt broad
performance; its gains are concentrated on the phenomena it targets (negation,
contrast clauses, emotion words used in neutral reports).

## Known limitations

- **One holdout regression:** *"I sat in my car and cried after the call"* — the
  model is confidently Neutral, so the gate now overrides the rule that read
  "cried". It was deliberately *not* patched, to keep the holdout unbiased.
- **Remaining errors are model errors, not rule errors:** indirect stress
  (*"rent is due Friday and my salary hasn't come"*), indirect sadness
  (*"everyone forgot my birthday"*), some small talk. These need more training
  data with such examples (future work: fine-tune with hard examples).
- **Overlap with fine-tuning data:** 83 of the 167 legacy sentences also appear in
  `finetune_dataset.csv` (the model was fine-tuned on them), so the legacy split is a
  regression check, not an estimate of accuracy on new text. Hard-dev and holdout have
  zero overlap with any training or fine-tuning data.
- The hand-written suites are small (258 sentences total); numbers indicate
  direction and size of the effect, not population accuracy.

## Reproduce

```
.venv/Scripts/python.exe test_regression_suite.py --save after --compare baseline
```
Raw results: `evaluation/regression_baseline.json`, `evaluation/regression_after.json`.

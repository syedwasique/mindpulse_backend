# Tier-2 Sub-Emotion Evaluation — GoEmotions

- Test items: **1928** single-label GoEmotions comments (dev 1852 used only for tuning)
- Coverage: 19 GoEmotions labels → 18 of 25 MindPulse sub-emotions
- Selected on dev: keyword boost = 0.15, softmax temperature = 0.1
- Setting: Tier-2 isolated — the true primary category is given; Tier-2 chooses 1 of its 5 sub-emotions (chance = 20%)

| Method | Accuracy | Macro-F1 |
|---|---|---|
| Embedding only (no keywords) | 55.3% | 51.4% |
| Keyword only (no embedding) | 24.2% | 31.4% |
| Hybrid: embedding + keywords (MindPulse) | 59.8% | 56.7% |
| Majority-class baseline | 49.9% | 20.4% |
| Random chance | 20.0% | — |

**Top-2 accuracy (hybrid):** 79.1%

## Per primary category (hybrid)

| Category | n | Accuracy | Macro-F1 |
|---|---|---|---|
| Happy/Positive | 531 | 75.5% | 56.0% |
| Depressed/Sad | 46 | 91.3% | 64.9% |
| Anxious/Stress | 100 | 71.0% | 67.0% |
| Anger/Hostility | 489 | 47.0% | 47.7% |
| Neutral | 762 | 53.5% | 54.6% |

## Per sub-emotion (hybrid)

| Sub-emotion | Support | Precision | Recall | F1 |
|---|---|---|---|---|
| Guilt & Regret | 44 | 100.0% | 93.2% | 96.5% |
| Gratitude & Thankfulness | 260 | 91.3% | 88.5% | 89.8% |
| Panic & Acute Fear | 65 | 88.9% | 73.8% | 80.7% |
| Hope & Optimism | 107 | 64.6% | 86.9% | 74.1% |
| Curiosity & Inquiry | 176 | 63.6% | 74.4% | 68.6% |
| Insecurity & Self-Doubt | 23 | 63.6% | 60.9% | 62.2% |
| Joy & Excitement | 150 | 89.5% | 45.3% | 60.2% |
| Worry & Overthinking | 12 | 47.4% | 75.0% | 58.1% |
| Calm & Objective | 400 | 81.0% | 43.8% | 56.8% |
| Ambivalent & Uncertain | 97 | 47.3% | 63.9% | 54.4% |
| Contempt & Disgust | 76 | 42.3% | 61.8% | 50.3% |
| Frustration & Annoyance | 194 | 49.2% | 50.0% | 49.6% |
| Indignation & Outrage | 131 | 58.2% | 40.5% | 47.7% |
| Betrayal & Disappointment | 88 | 50.8% | 37.5% | 43.1% |
| Contemplation & Insight | 89 | 33.9% | 44.9% | 38.6% |
| Pride & Accomplishment | 7 | 22.2% | 85.7% | 35.3% |
| Grief & Heartbreak | 2 | 25.0% | 50.0% | 33.3% |
| Contentment & Relief | 7 | 12.5% | 57.1% | 20.5% |

## End-to-end (full pipeline, Tier-1 + Tier-2)

- Items: 300
- Tier-1 primary category correct: 51.7%
- Tier-2 correct when Tier-1 correct: 55.5%
- Both correct (end-to-end): 28.7%

_Note: GoEmotions is Reddit text whose labels were not designed for MindPulse's categories, so Tier-1 category agreement here is lower than the 91.4% in-domain accuracy._

## Hand-written check set (all 25 sub-emotions, 2 sentences each)

| Method | Accuracy | Macro-F1 |
|---|---|---|
| Embedding only | 90.0% | 89.3% |
| Hybrid (MindPulse) | 92.0% | 91.5% |

Misclassified check sentences:

- "My neighbour drove me to the hospital at midnight, I owe him so much" - expected *Gratitude & Thankfulness*, got *Pride & Accomplishment*
- "I wish I had visited my grandfather before he died" - expected *Guilt & Regret*, got *Grief & Heartbreak*
- "I'm afraid they'll laugh at me if I speak up in class" - expected *Insecurity & Self-Doubt*, got *Panic & Acute Fear*
- "My closest friend told everyone my secret" - expected *Betrayal & Disappointment*, got *Resentment & Bitterness*

## Notes / limitations

- 7 sub-emotions have no GoEmotions equivalent (Hopelessness & Despair, Loneliness & Isolation, Emptiness & Burnout, Overwhelm & Workload, Restlessness & Agitation, Resentment & Bitterness, Pragmatic & Informational); they are covered only by the hand-written check set. Hope & Optimism is approximated by GoEmotions 'optimism'.
- Several mappings are approximate (e.g. GoEmotions 'disappointment' → Betrayal & Disappointment, 'neutral' → Calm & Objective).
- Errors in Tier-1 propagate to Tier-2 (inherent to hierarchical classification).
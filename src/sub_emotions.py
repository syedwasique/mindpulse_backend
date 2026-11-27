"""
MindPulse — Tier-2 Granular Sub-Emotion Engine (Hierarchical Coarse-to-Fine).

Tier-1 (best_hybrid_model.pt, untouched) predicts one of 5 primary categories.
Tier-2 (this module) breaks that category into 5 granular sub-emotions (25 total)
using the SAME RoBERTa sentence embedding Tier-1 already computed:

  1. Prototypes: every sub-emotion has ~10 curated anchor sentences. Where Google's
     GoEmotions dataset has a matching label, ~120 human-labelled training comments
     are added. Sentences are embedded with the SAME fine-tuned RoBERTa encoder
     (mean-pooled hidden states of intermediate layer 6 — the final layer is
     specialised for the 5 coarse classes, while middle layers keep finer
     semantic distinctions) and averaged into one prototype per sub-emotion
     (anchor centroid and GoEmotions centroid blended 50/50).
  2. Anisotropy correction: transformer embeddings all point in a similar
     direction (cosine ≈ 0.9 for unrelated sentences), so we subtract the global
     mean anchor embedding before comparing ("mean-centering").
  3. Scoring: cosine similarity between the message and the 5 prototypes of its
     category, plus a small lexical boost for clinically salient cue words
     (English + Roman Urdu), turned into a probability distribution with a
     temperature-scaled softmax. Percentages always sum to 100.

No neural weights are trained or modified. Prototypes are cached on disk and
rebuilt automatically if the anchors or the model weights change.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from typing import Callable, Dict, List, Optional

import torch

CATEGORIES = [
    "Happy/Positive",
    "Depressed/Sad",
    "Anxious/Stress",
    "Anger/Hostility",
    "Neutral",
]

# ── Taxonomy: 5 categories × 5 sub-emotions ───────────────────────────────────
# Each entry: description (shown in UI tooltips/reports), anchor sentences used to
# build the semantic prototype, and cue-word regexes (English + Roman Urdu).
TAXONOMY: Dict[str, List[dict]] = {
    "Happy/Positive": [
        {
            "name": "Joy & Excitement",
            "description": "Celebrating good news, high positive energy.",
            "examples": [
                "I'm so excited, this is the best day ever!",
                "We won the match and I can't stop smiling!",
                "Just got tickets to the concert, I'm thrilled!",
                "This is amazing, I'm jumping with happiness right now",
                "Yay! My best friend is coming to visit tomorrow!",
                "I'm so pumped for the trip this weekend",
                "Best news ever, I literally screamed with joy",
                "Today was so much fun, I loved every minute",
                "I can't wait for the party tonight, so hyped",
                "Feeling on top of the world right now!",
            ],
            "keywords": [r"excit\w*", r"thrill\w*", r"yay+", r"woo+h?o+", r"pumped", r"hyped?", r"so happy",
                         r"best day", r"can'?t wait", r"ecstatic", r"overjoyed", r"so much fun", r"khushi",
                         r"maza aa gaya", r"bohot khush"],
        },
        {
            "name": "Gratitude & Thankfulness",
            "description": "Appreciating help, feeling blessed.",
            "examples": [
                "Thank you so much for helping me today",
                "I'm really grateful for my family's support",
                "So thankful for friends who check on me",
                "I appreciate everything you've done for me",
                "Feeling blessed to have such kind people around me",
                "Thanks a lot, you saved my day",
                "I'm grateful for another healthy year",
                "Big thanks to my teacher for believing in me",
                "Really appreciate you listening to me",
                "Alhamdulillah, I'm thankful for everything I have",
            ],
            "keywords": [r"thank\w*", r"grateful", r"gratitude", r"appreciat\w*", r"blessed", r"shukriya",
                         r"shukar", r"alhamdulillah", r"jazakallah"],
        },
        {
            "name": "Hope & Optimism",
            "description": "Looking forward to the future with positive expectation.",
            "examples": [
                "I really think things are going to get better from here",
                "Tomorrow is a new start and I'm hopeful",
                "I believe I can pass this exam if I keep trying",
                "Things are looking up for me lately",
                "I'm optimistic about my new job",
                "Hopefully next year will be amazing",
                "I have a good feeling about the interview",
                "I know it will all work out in the end",
                "Looking forward to what the future brings",
                "Insha'Allah everything will be fine soon",
            ],
            "keywords": [r"hope\w*", r"optimis\w*", r"looking forward", r"will get better", r"looking up",
                         r"work out", r"good feeling", r"inshallah", r"insha'?allah", r"umeed"],
        },
        {
            "name": "Contentment & Relief",
            "description": "A weight lifted, calm and peaceful satisfaction.",
            "examples": [
                "Finally done with exams, what a relief",
                "I feel so peaceful sitting here with my tea",
                "The test results came back fine, I can breathe again",
                "Everything is calm and I'm content with my life",
                "Such a relief that the problem is finally solved",
                "Feeling relaxed after a long quiet weekend",
                "I'm at peace with how things turned out",
                "Glad that stressful week is over",
                "A cozy evening at home, I feel so comfortable",
                "Sukoon mil gaya, sab theek ho gaya",
            ],
            "keywords": [r"relie(f|ved)", r"peace\w*", r"content(ed|ment)?", r"relax\w*", r"calm", r"at ease",
                         r"finally (over|done)", r"can breathe", r"sukoon", r"sakoon", r"cozy"],
        },
        {
            "name": "Pride & Accomplishment",
            "description": "Proud of hard work, achieving goals.",
            "examples": [
                "I finally finished my project and I'm proud of myself",
                "Got promoted today after years of hard work",
                "I passed my driving test on the first try!",
                "I ran my first 5k today, so proud",
                "My hard work paid off, I got an A",
                "I did it! I completed the whole course",
                "I'm proud of how far I've come this year",
                "Nailed the presentation in front of everyone",
                "I got accepted into the university I wanted",
                "Achieved my goal of saving money this month",
            ],
            "keywords": [r"proud", r"pride", r"accomplish\w*", r"achiev\w*", r"promot\w*", r"passed",
                         r"nailed it", r"i did it", r"paid off", r"got (an a|accepted|the job)", r"completed", r"fakhar"],
        },
    ],
    "Depressed/Sad": [
        {
            "name": "Hopelessness & Despair",
            "description": "Feeling nothing will ever improve.",
            "examples": [
                "Nothing is ever going to get better for me",
                "What's the point of trying anymore",
                "I feel like there is no way out of this",
                "No matter what I do it never works out",
                "I've given up hope on everything",
                "My future feels completely dark",
                "It's hopeless, I'll always be a failure",
                "I don't see any reason to keep going",
                "Every day is the same misery, it will never change",
                "Kuch theek nahi hoga, sab bekaar hai",
            ],
            "keywords": [r"hopeless", r"no point", r"what'?s the point", r"give up", r"given up", r"never get better",
                         r"no way out", r"despair", r"pointless", r"no future", r"mayus", r"mayoos", r"naumeed",
                         r"kuch theek nahi"],
        },
        {
            "name": "Loneliness & Isolation",
            "description": "Feeling detached, unseen, nobody understands.",
            "examples": [
                "I feel so alone even when I'm around people",
                "Nobody really understands me",
                "I have no one to talk to",
                "Everyone has friends except me",
                "I spend every weekend by myself in my room",
                "Nobody ever texts me first",
                "I feel invisible to everyone around me",
                "No one would notice if I disappeared",
                "I miss having someone who cares about me",
                "Main bilkul akela hoon, koi samajhta nahi",
            ],
            "keywords": [r"alone", r"lonely", r"loneliness", r"isolat\w*", r"no one (to talk|cares|understands)",
                         r"nobody (understands|cares|texts)", r"invisible", r"no friends", r"by myself",
                         r"akela", r"akeli", r"tanha", r"tanhaai", r"koi samajhta nahi"],
        },
        {
            "name": "Grief & Heartbreak",
            "description": "Deep sorrow over loss, death or a breakup.",
            "examples": [
                "I still can't believe my grandmother is gone",
                "My heart is broken after the breakup",
                "I miss my dad so much since he passed away",
                "Losing my dog destroyed me",
                "She left me and I can't stop crying",
                "It's been a year since he died and it still hurts",
                "I lost my best friend and nothing feels the same",
                "My heart aches every time I see our old photos",
                "The funeral was today, I'm devastated",
                "Dil toot gaya, woh chali gayi",
            ],
            "keywords": [r"grie\w*", r"heartbr\w*", r"broken heart", r"heart (is )?broken", r"passed away", r"died",
                         r"funeral", r"lost my", r"breakup", r"broke up", r"miss (him|her|my)", r"devastat\w*",
                         r"dil toot", r"dil tut", r"inteqal", r"wafat"],
        },
        {
            "name": "Guilt & Regret",
            "description": "Blaming oneself for past actions or mistakes.",
            "examples": [
                "It's all my fault that things went wrong",
                "I regret saying those things to my mother",
                "I should have been there for him",
                "I feel so guilty for letting everyone down",
                "I keep blaming myself for the accident",
                "If only I had studied harder I wouldn't have failed",
                "I hurt someone I love and I can't forgive myself",
                "I'm so sorry, I ruined everything",
                "I wasted so many years and I regret it",
                "Meri ghalti thi, mujhe aisa nahi karna chahiye tha",
            ],
            "keywords": [r"guilt\w*", r"regret\w*", r"my fault", r"blame myself", r"blaming myself", r"should have",
                         r"shouldn'?t have", r"if only", r"forgive myself", r"ashamed", r"remorse", r"meri ghalti",
                         r"pachtawa"],
        },
        {
            "name": "Emptiness & Burnout",
            "description": "Numbness and a complete lack of energy or motivation.",
            "examples": [
                "I feel empty inside, like nothing matters",
                "I'm completely numb, I don't feel anything anymore",
                "I have no energy to even get out of bed",
                "I just go through the motions every day",
                "Nothing excites me anymore",
                "I'm emotionally drained and tired of everything",
                "I feel hollow and disconnected from myself",
                "I can't find motivation to do anything",
                "I sleep all day and still feel exhausted",
                "Dil nahi lagta kisi cheez mein",
            ],
            "keywords": [r"empty", r"emptiness", r"numb\w*", r"hollow", r"no energy", r"no motivation",
                         r"drained", r"exhausted", r"burn(ed|t)? ?out", r"going through the motions",
                         r"tired of everything", r"dil nahi lagta", r"thak gaya", r"thak gayi"],
        },
    ],
    "Anxious/Stress": [
        {
            "name": "Panic & Acute Fear",
            "description": "Sudden terror, racing heart, feeling unsafe.",
            "examples": [
                "My heart is racing and I can't breathe",
                "I think I'm having a panic attack",
                "I'm terrified something bad is about to happen",
                "My hands are shaking and I feel like I'm dying",
                "I'm so scared I can't stop trembling",
                "Suddenly I couldn't breathe and the room was spinning",
                "I'm frightened to go outside alone",
                "My chest is tight and I'm freaking out",
                "Pure fear, I froze completely",
                "Bohot darr lag raha hai, ghabrahat ho rahi hai",
            ],
            "keywords": [r"panic\w*", r"terrif\w*", r"scared", r"frighten\w*", r"afraid", r"fear\w*", r"can'?t breathe",
                         r"heart (is )?racing", r"shaking", r"trembl\w*", r"freaking out", r"darr", r"dar lag",
                         r"khauf", r"ghabrahat"],
        },
        {
            "name": "Overwhelm & Workload",
            "description": "Too many responsibilities: exams, work, deadlines.",
            "examples": [
                "I have three deadlines tomorrow and I can't cope",
                "My manager keeps adding tasks and I'm drowning",
                "Exams, assignments and work all at once, it's too much",
                "There aren't enough hours in the day",
                "I'm juggling so many things I can't keep up",
                "So much work piled up, I don't know where to start",
                "My to-do list keeps growing and I'm overwhelmed",
                "Working 14 hour shifts is crushing me",
                "Between my job and family I have no time to breathe",
                "Kaam bohot zyada hai, sar pe bojh hai",
            ],
            "keywords": [r"overwhelm\w*", r"deadline\w*", r"workload", r"too much (work|to do)", r"so much work",
                         r"can'?t cope", r"can'?t keep up", r"juggl\w*", r"drowning", r"piled up", r"multitask\w*",
                         r"exams?", r"assignments?", r"shifts?", r"kaam bohot", r"bojh"],
        },
        {
            "name": "Worry & Overthinking",
            "description": "Obsessing over 'what if' scenarios.",
            "examples": [
                "What if I fail and everyone is disappointed in me?",
                "I can't stop overthinking every little thing",
                "I keep worrying about my results",
                "My mind keeps replaying the conversation over and over",
                "I'm nervous about the interview tomorrow",
                "I'm worried something will go wrong",
                "I keep imagining the worst case scenario",
                "I'm anxious about what people will say",
                "What if he's angry with me?",
                "Soch soch ke dimag kharab ho gaya hai",
            ],
            "keywords": [r"worr\w*", r"overthink\w*", r"what if", r"nervous", r"anxious", r"anxiety",
                         r"worst case", r"can'?t stop thinking", r"replay\w*", r"soch soch", r"fikar", r"fikr",
                         r"tension"],
        },
        {
            "name": "Restlessness & Agitation",
            "description": "Can't sleep, racing thoughts, can't sit still.",
            "examples": [
                "I can't sleep, my mind won't shut off",
                "It's 3am and I'm still awake",
                "I can't sit still, I feel so on edge",
                "I keep tossing and turning all night",
                "My thoughts are racing and I can't relax",
                "I feel jittery and restless all day",
                "I'm so wired I can't focus on anything",
                "I keep pacing around the room",
                "I wake up at night and can't fall back asleep",
                "Neend nahi aati, bechaini ho rahi hai",
            ],
            "keywords": [r"can'?t sleep", r"insomnia", r"sleepless", r"awake", r"restless\w*", r"on edge", r"jitter\w*",
                         r"tossing", r"racing thoughts", r"can'?t (sit still|relax|focus)", r"pacing", r"neend nahi",
                         r"bechaini", r"beqarar"],
        },
        {
            "name": "Insecurity & Self-Doubt",
            "description": "Imposter syndrome, fear of judgment, not good enough.",
            "examples": [
                "I'm not good enough for this job",
                "Everyone is smarter than me",
                "I feel like a fraud and they'll find out",
                "I'm scared people will judge me",
                "I doubt myself all the time",
                "What if they think I'm stupid?",
                "I'm so embarrassed, everyone saw me mess up",
                "I don't deserve to be here",
                "I compare myself to others and feel worthless",
                "Mujh mein koi qabiliyat nahi",
            ],
            "keywords": [r"not good enough", r"insecur\w*", r"self[- ]doubt", r"doubt myself", r"fraud", r"impost[eo]r",
                         r"judg\w*", r"embarrass\w*", r"don'?t deserve", r"compare myself", r"worthless",
                         r"stupid", r"sharminda"],
        },
    ],
    "Anger/Hostility": [
        {
            "name": "Frustration & Annoyance",
            "description": "Irritation at delays, broken tech, traffic, small obstacles.",
            "examples": [
                "Ugh, my laptop crashed again in the middle of work",
                "Stuck in traffic for two hours, so annoying",
                "The wifi keeps disconnecting, I'm so irritated",
                "Why does this app never work properly",
                "My flight got delayed again, seriously?",
                "This is so frustrating, nothing is going right",
                "People who chew loudly drive me crazy",
                "I've explained this five times already, ugh",
                "Customer service put me on hold for an hour",
                "Bijli phir chali gayi, bohot irritating hai",
            ],
            "keywords": [r"annoy\w*", r"irritat\w*", r"frustrat\w*", r"ugh+", r"so done with", r"drives? me crazy",
                         r"crash\w*", r"delay\w*", r"traffic", r"stuck", r"seriously\?", r"pagal kar"],
        },
        {
            "name": "Resentment & Bitterness",
            "description": "Lingering grudges about unfair treatment.",
            "examples": [
                "I'll never forget how they treated me",
                "It's not fair, they always favour my brother",
                "I still hold a grudge against my old boss",
                "Everyone else gets credit for my work",
                "I'm bitter about how unfairly I was treated",
                "They took credit for my project in front of everyone",
                "After everything I did, they gave the promotion to someone else",
                "I can't let go of what they did to me",
                "I'm sick of always being the one who sacrifices",
                "Hamesha mere saath hi na-insafi hoti hai",
            ],
            "keywords": [r"grudge", r"bitter\w*", r"resent\w*", r"not fair", r"unfair\w*", r"took credit", r"credit for my",
                         r"never forget", r"favou?r\w*", r"na-?insafi", r"always me"],
        },
        {
            "name": "Indignation & Outrage",
            "description": "Moral fury at injustice, rudeness or cruelty.",
            "examples": [
                "This is outrageous, how can they get away with it?",
                "I'm furious about the injustice happening",
                "How dare he speak to my mother like that",
                "This corruption makes my blood boil",
                "I'm so angry I could scream",
                "It's disgraceful how they treat poor people",
                "I'm livid, this is completely unacceptable",
                "Absolutely furious at how rude that man was",
                "I'm enraged that nobody is doing anything about it",
                "Bohot gussa aa raha hai, yeh zulm hai",
            ],
            "keywords": [r"outrag\w*", r"furious", r"livid", r"enrag\w*", r"rage", r"how dare", r"blood boil\w*",
                         r"unacceptable", r"injustice", r"angry", r"gh?ussa", r"zulm"],
        },
        {
            "name": "Betrayal & Disappointment",
            "description": "Let down by someone trusted.",
            "examples": [
                "I trusted him and he lied to me",
                "My best friend betrayed me behind my back",
                "I can't believe she shared my secret",
                "I'm so disappointed in you",
                "He promised he'd be there but he never showed up",
                "My partner cheated on me",
                "They stabbed me in the back after everything",
                "I expected better from my own family",
                "You let me down again",
                "Usne dhoka diya, mujhe us pe bharosa tha",
            ],
            "keywords": [r"betray\w*", r"lied to me", r"cheat\w*", r"backstab\w*", r"stabbed me", r"let me down",
                         r"disappoint\w*", r"broke (my|his|her) promise", r"trusted", r"dhoka", r"bharosa"],
        },
        {
            "name": "Contempt & Disgust",
            "description": "Repulsion at unethical or vile behaviour.",
            "examples": [
                "That's absolutely disgusting behaviour",
                "People like that make me sick",
                "I can't stand how fake they are",
                "Gross, I can't believe someone would do that",
                "He is a pathetic liar",
                "Their hypocrisy is revolting",
                "I have zero respect for cheaters",
                "What a vile thing to say",
                "Such shameless people, it's sickening",
                "Ghatiya log hain, sharam nahi aati",
            ],
            "keywords": [r"disgust\w*", r"gross", r"revolting", r"sicken\w*", r"make me sick", r"vile", r"pathetic",
                         r"hypocri\w*", r"shameless", r"can'?t stand", r"ghatiya", r"besharam"],
        },
    ],
    "Neutral": [
        {
            "name": "Calm & Objective",
            "description": "Everyday facts and routine statements.",
            "examples": [
                "I had lunch and then went back to work",
                "The weather is cloudy today",
                "I watched a movie with my brother last night",
                "Went to the market to buy vegetables",
                "It's a normal day, nothing special",
                "I usually wake up at seven",
                "The bus was on time this morning",
                "I'm at home right now",
                "We have a family dinner on Sunday",
                "Aaj normal din tha",
            ],
            "keywords": [r"normal day", r"nothing special", r"as usual", r"usually", r"today i", r"weather",
                         r"normal din"],
        },
        {
            "name": "Curiosity & Inquiry",
            "description": "Asking questions, exploring ideas.",
            "examples": [
                "How does this app actually work?",
                "I wonder why the sky looks orange at sunset",
                "Can anyone recommend a good book?",
                "What's the difference between these two options?",
                "I'm curious how other people handle this",
                "Does anyone know when the store opens?",
                "Why do we dream at night?",
                "I'd love to learn more about psychology",
                "What do you think about this idea?",
                "Yeh kaise kaam karta hai?",
            ],
            "keywords": [r"curious", r"wonder\w*", r"how does", r"why do", r"what is", r"what'?s the difference",
                         r"does anyone", r"can anyone", r"recommend", r"\?$", r"kaise", r"kyun"],
        },
        {
            "name": "Contemplation & Insight",
            "description": "Realising something, reflecting and thinking aloud.",
            "examples": [
                "I just realized I've been too hard on myself",
                "Looking back, that experience taught me a lot",
                "I've been thinking about what really matters in life",
                "It finally makes sense why I reacted that way",
                "Maybe happiness is about small things",
                "I learned that I need more balance",
                "Reflecting on this year, I've changed a lot",
                "Now I understand why my parents worried",
                "Sometimes you need to step back to see clearly",
                "Ab samajh aaya ke asal baat kya thi",
            ],
            "keywords": [r"realiz\w*", r"realis\w*", r"looking back", r"reflect\w*", r"i learned", r"makes sense",
                         r"now i understand", r"thinking about", r"insight", r"samajh aaya"],
        },
        {
            "name": "Pragmatic & Informational",
            "description": "Work/schedule updates, instructions, plans.",
            "examples": [
                "The meeting has been moved to 3pm",
                "I need to submit the form by Friday",
                "Remember to bring your ID card tomorrow",
                "The project report is attached",
                "I'll call you after my class",
                "Please send me the updated file",
                "Our exam schedule was posted online",
                "I need to buy groceries and pay the bills",
                "The update will be installed tonight",
                "Kal subah 9 baje meeting hai",
            ],
            "keywords": [r"meeting", r"schedul\w*", r"submit", r"deadline is", r"attached", r"please send",
                         r"remember to", r"reminder", r"update\w*", r"by (monday|tuesday|wednesday|thursday|friday)",
                         r"\d+ ?(am|pm)", r"baje"],
        },
        {
            "name": "Ambivalent & Uncertain",
            "description": "'Not sure yet' — balanced, mixed or undecided thoughts.",
            "examples": [
                "I'm not sure how I feel about it",
                "Maybe, I haven't decided yet",
                "I don't know, it could go either way",
                "Part of me wants to go and part of me doesn't",
                "It's okay I guess, not good not bad",
                "I'm confused about which option to choose",
                "Hmm, I'll have to think about it",
                "I have mixed feelings about the move",
                "Idk, whatever happens happens",
                "Pata nahi, dekhte hain",
            ],
            "keywords": [r"not sure", r"unsure", r"don'?t know", r"\bidk\b", r"maybe", r"mixed feelings", r"confus\w*",
                         r"either way", r"i guess", r"undecided", r"hmm+", r"pata nahi", r"dekhte hain"],
        },
    ],
}

# Scoring hyper-parameters (tuned on GoEmotions dev split — see evaluate_sub_emotions.py).
TEMPERATURE = 0.10        # softmax temperature (calibrated on GoEmotions dev by NLL)
KEYWORD_BOOST = 0.15      # cosine-units added per cue-word hit (capped) — tuned on GoEmotions dev
KEYWORD_BOOST_CAP = 2     # max hits counted per sub-emotion
EMBED_LAYER = 6           # RoBERTa hidden layer used for Tier-2 (0 = embeddings, 12 = final)
GOEMOTIONS_PER_LABEL = 120

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_PATH = os.path.join(BASE_DIR, "models", "sub_emotion_prototypes.pt")
GOEMOTIONS_TRAIN = os.path.join(BASE_DIR, "data", "goemotions", "train.tsv")
GOEMOTIONS_NAMES = os.path.join(BASE_DIR, "data", "goemotions", "emotions.txt")

# GoEmotions label -> (MindPulse primary category, sub-emotion). 19 labels -> 18 sub-emotions.
GOEMOTIONS_TO_SUB = {
    "joy":            ("Happy/Positive", "Joy & Excitement"),
    "excitement":     ("Happy/Positive", "Joy & Excitement"),
    "gratitude":      ("Happy/Positive", "Gratitude & Thankfulness"),
    "optimism":       ("Happy/Positive", "Hope & Optimism"),
    "relief":         ("Happy/Positive", "Contentment & Relief"),
    "pride":          ("Happy/Positive", "Pride & Accomplishment"),
    "grief":          ("Depressed/Sad", "Grief & Heartbreak"),
    "remorse":        ("Depressed/Sad", "Guilt & Regret"),
    "fear":           ("Anxious/Stress", "Panic & Acute Fear"),
    "nervousness":    ("Anxious/Stress", "Worry & Overthinking"),
    "embarrassment":  ("Anxious/Stress", "Insecurity & Self-Doubt"),
    "annoyance":      ("Anger/Hostility", "Frustration & Annoyance"),
    "anger":          ("Anger/Hostility", "Indignation & Outrage"),
    "disappointment": ("Anger/Hostility", "Betrayal & Disappointment"),
    "disgust":        ("Anger/Hostility", "Contempt & Disgust"),
    "curiosity":      ("Neutral", "Curiosity & Inquiry"),
    "realization":    ("Neutral", "Contemplation & Insight"),
    "confusion":      ("Neutral", "Ambivalent & Uncertain"),
    "neutral":        ("Neutral", "Calm & Objective"),
}


def load_goemotions_examples(path: str = GOEMOTIONS_TRAIN, per_label: int = GOEMOTIONS_PER_LABEL,
                             seed: int = 7) -> Dict[tuple, List[str]]:
    """Single-label GoEmotions TRAIN comments grouped by (category, sub-emotion). Empty if data missing."""
    import csv
    import random
    if not (os.path.exists(path) and os.path.exists(GOEMOTIONS_NAMES)):
        return {}
    with open(GOEMOTIONS_NAMES, encoding="utf-8") as f:
        names = [l.strip() for l in f if l.strip()]
    by_label: Dict[str, List[str]] = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(row) < 2 or "," in row[1]:
                continue
            lab = names[int(row[1])]
            if lab in GOEMOTIONS_TO_SUB:
                by_label.setdefault(lab, []).append(row[0])
    rng = random.Random(seed)
    out: Dict[tuple, List[str]] = {}
    for lab, texts in sorted(by_label.items()):
        rng.shuffle(texts)
        out.setdefault(GOEMOTIONS_TO_SUB[lab], []).extend(texts[:per_label])
    return out

_COMPILED_KEYWORDS = {
    cat: [[re.compile(r"(?<![\w'])" + kw + r"(?![\w'])", re.IGNORECASE) for kw in sub["keywords"]]
          for sub in subs]
    for cat, subs in TAXONOMY.items()
}

_state: Dict[str, object] = {}


def sub_emotion_names(category: str) -> List[str]:
    return [s["name"] for s in TAXONOMY.get(category, [])]


def _signature(weights_path: Optional[str], extra: Dict[tuple, List[str]]) -> str:
    h = hashlib.sha256()
    h.update(json.dumps({c: [s["examples"] for s in subs] for c, subs in TAXONOMY.items()},
                        sort_keys=True).encode("utf-8"))
    h.update(json.dumps(sorted([list(k), v] for k, v in extra.items())).encode("utf-8"))
    h.update(f"layer={EMBED_LAYER}".encode())
    if weights_path and os.path.exists(weights_path):
        st = os.stat(weights_path)
        h.update(f"{st.st_size}".encode())  # size only: mtime changes on git clone/copy
    return h.hexdigest()


def build_prototypes(embed_fn: Callable[[List[str]], torch.Tensor],
                     weights_path: Optional[str] = None,
                     use_cache: bool = True,
                     extra_examples: Optional[Dict[tuple, List[str]]] = None) -> None:
    """
    Build mean-centred, L2-normalised prototypes. embed_fn must return Tier-2 embeddings
    (layer EMBED_LAYER). extra_examples defaults to GoEmotions train comments if the
    dataset is present; the cached file makes the dataset unnecessary at runtime.
    """
    if use_cache and extra_examples is None and os.path.exists(CACHE_PATH):
        try:
            cached = torch.load(CACHE_PATH, map_location="cpu")
            if cached.get("signature") == _signature(weights_path, cached.get("extra_examples", {})):
                _state.update(cached)
                return
        except Exception as e:  # corrupt/old cache -> rebuild
            print(f"[SubEmotions] cache unusable, rebuilding: {e}")

    extra = load_goemotions_examples() if extra_examples is None else extra_examples
    sig = _signature(weights_path, extra)
    if _state.get("signature") == sig:
        return

    print("[SubEmotions] Building Tier-2 prototypes "
          f"({sum(len(v) for v in extra.values())} GoEmotions examples + anchors)...", flush=True)
    all_texts, owners, is_anchor = [], [], []
    for cat, subs in TAXONOMY.items():
        for sub in subs:
            for ex in sub["examples"]:
                all_texts.append(ex); owners.append((cat, sub["name"])); is_anchor.append(True)
            for ex in extra.get((cat, sub["name"]), []):
                all_texts.append(ex); owners.append((cat, sub["name"])); is_anchor.append(False)

    with torch.no_grad():
        emb = embed_fn(all_texts).float().cpu()          # [N, 768]
    center = emb.mean(dim=0)                              # global mean (anisotropy fix)
    N = torch.nn.functional.normalize
    emb_c = N(emb - center, dim=1)

    prototypes = {}
    for cat, subs in TAXONOMY.items():
        rows = []
        for sub in subs:
            key = (cat, sub["name"])
            a_idx = [k for k, o in enumerate(owners) if o == key and is_anchor[k]]
            g_idx = [k for k, o in enumerate(owners) if o == key and not is_anchor[k]]
            proto = N(emb_c[a_idx].mean(dim=0), dim=0)
            if g_idx:   # blend anchors and real data 50/50 so neither dominates
                proto = N(proto + N(emb_c[g_idx].mean(dim=0), dim=0), dim=0)
            rows.append(proto)
        prototypes[cat] = torch.stack(rows)               # [5, 768]

    payload = {"signature": sig, "center": center, "prototypes": prototypes,
               "extra_examples": extra, "embed_layer": EMBED_LAYER}
    _state.update(payload)
    if use_cache and extra_examples is None:
        try:
            os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
            torch.save(payload, CACHE_PATH)
        except Exception as e:
            print(f"[SubEmotions] could not write cache: {e}")
    print("[SubEmotions] Prototypes ready.", flush=True)


def is_ready() -> bool:
    return "prototypes" in _state


def _keyword_hits(category: str, text: str) -> List[int]:
    text = text or ""
    return [min(sum(1 for rx in sub_rx if rx.search(text)), KEYWORD_BOOST_CAP)
            for sub_rx in _COMPILED_KEYWORDS.get(category, [])]


def score_category(category: str, embedding: torch.Tensor, text: str = "",
                   temperature: float = TEMPERATURE, keyword_boost: float = KEYWORD_BOOST) -> Dict[str, float]:
    """Return {sub_emotion: percentage} for ONE primary category (sums to 100)."""
    names = sub_emotion_names(category)
    if not names or not is_ready():
        return {}
    v = embedding.detach().float().cpu().reshape(-1) - _state["center"]
    v = torch.nn.functional.normalize(v, dim=0)
    sims = (_state["prototypes"][category] @ v).tolist()
    hits = _keyword_hits(category, text)
    logits = [(s + keyword_boost * h) / temperature for s, h in zip(sims, hits)]
    m = max(logits)
    exps = [math.exp(l - m) for l in logits]
    z = sum(exps)
    pct = [100.0 * e / z for e in exps]
    # round to 1 decimal while keeping the total at exactly 100.0
    rounded = [round(p, 1) for p in pct]
    rounded[pct.index(max(pct))] = round(rounded[pct.index(max(pct))] + (100.0 - sum(rounded)), 1)
    return dict(sorted(zip(names, rounded), key=lambda kv: kv[1], reverse=True))


def score_all(embedding: torch.Tensor, text: str = "") -> Dict[str, Dict[str, float]]:
    """Breakdown for every primary category (cheap: 25 dot products)."""
    return {cat: score_category(cat, embedding, text) for cat in CATEGORIES}


def package(primary: str, breakdown: Dict[str, float]) -> dict:
    """Standard API shape for the 'sub_emotions' response field."""
    if not breakdown:
        return {"primary": primary, "breakdown": {}, "dominant": None, "dominant_score": 0.0}
    dominant, score = next(iter(breakdown.items()))
    return {
        "primary": primary,
        "breakdown": breakdown,
        "dominant": dominant,
        "dominant_score": score,
        "method": "hierarchical-prototype-v1",
    }


def for_label(result: dict, label: str) -> dict:
    """Pick the breakdown matching a (possibly post-processed) primary label from predict()."""
    by_cat = (result or {}).get("sub_emotions_by_category") or {}
    return package(label, by_cat.get(label) or {})


def aggregate(items: List[dict], weights: Optional[List[float]] = None) -> dict:
    """
    Session-level profile from many per-message 'sub_emotions' packages.
    Each message contributes its category's breakdown, weighted; the result lists
    the top sub-emotions across ALL categories (shares sum to 100).
    """
    totals: Dict[str, float] = {}
    parent: Dict[str, str] = {}
    counts: Dict[str, int] = {}
    total_w = 0.0
    for i, item in enumerate(items):
        if not isinstance(item, dict) or not item.get("breakdown"):
            continue
        w = float(weights[i]) if weights and i < len(weights) else 1.0
        if w <= 0:
            continue
        total_w += w
        for name, pct in item["breakdown"].items():
            totals[name] = totals.get(name, 0.0) + w * float(pct)
            parent[name] = item.get("primary", "")
        dom = item.get("dominant")
        if dom:
            counts[dom] = counts.get(dom, 0) + 1
    if total_w <= 0:
        return {"profile": [], "dominant": None, "message_count": 0}
    grand = sum(totals.values()) or 1.0
    profile = sorted(
        ({"name": n, "category": parent[n], "share": round(100.0 * v / grand, 1),
          "dominant_in_messages": counts.get(n, 0)} for n, v in totals.items()),
        key=lambda d: d["share"], reverse=True,
    )
    return {
        "profile": profile[:8],
        "dominant": profile[0]["name"] if profile else None,
        "message_count": sum(1 for it in items if isinstance(it, dict) and it.get("breakdown")),
    }

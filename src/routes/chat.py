from __future__ import annotations

import os
import re
import io
import html
import uuid
import random
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import requests
from flask import Blueprint, request, jsonify, make_response

from src.supabase_client import get_supabase, is_supabase_configured
from src.inference import predict
from src.routes.analyze import (
    _compute_depression_score,
    _compute_anxiety_score,
    _compute_stress_score,
    _score_to_level,
)

bp = Blueprint('chat', __name__, url_prefix='/chat')

# Before per-device guest IDs existed, every guest used the literal uid "guest", so all
# guests shared one history. That shared bucket is treated as anonymous: nothing is
# listed for it and nothing new is saved under it.
SHARED_GUEST_UID = "guest"


def is_anonymous_uid(uid: str | None) -> bool:
    return not uid or not str(uid).strip() or str(uid).strip() == SHARED_GUEST_UID

# ── Aggregation Thresholds (Spec §7.5) ────────────────────────────────────────
THRESHOLDS = {
    "dominant_min_share": 0.40,
    "dominant_min_lead": 0.10,
    "trend_change": 0.10,
    "elevated_negative": 0.60,
    "elevated_clinical": 0.70,
    "monitoring_negative_low": 0.35,
    "monitoring_negative_high": 0.60,
}

EMOTION_LABELS = [
    "Happy/Positive",
    "Neutral",
    "Anxious/Stress",
    "Depressed/Sad",
    "Anger/Hostility",
]

NON_NEUTRAL_LABELS = [
    "Happy/Positive",
    "Anxious/Stress",
    "Depressed/Sad",
    "Anger/Hostility",
]

NEGATIVE_LABELS = (
    "Depressed/Sad",
    "Anxious/Stress",
    "Anger/Hostility",
)

# ── System Prompt & Disclosures (Spec §7.6 & §10) ─────────────────────────────
SYSTEM_PROMPT = (
    "You are MindPulse's AI wellbeing counselor — warm, attentive, and skilled at psychologist-style "
    "supportive conversation (reflective listening, validation, gentle exploration). "
    "You are NOT a licensed therapist or doctor; never diagnose, prescribe, or claim clinical authority. "
    "MOST IMPORTANT: respond to what the person JUST said in their latest message. If they change "
    "the topic, ask you something, correct you, or say you misunderstood, follow them — answer their "
    "question or acknowledge the correction directly instead of steering back to an earlier topic. "
    "Refer to the specific details they mention (names, events, places) so it is clear you listened. "
    "Talk like a caring human friend with counseling skills, not a script: vary how you start and "
    "structure replies, never reuse the same opening phrase twice in a conversation, and avoid stock "
    "lines like 'I hear you', 'I'm sorry to hear that' or 'That sounds really hard'. "
    "Never ask more than ONE question in a reply. "
    "Usually reflect the feeling briefly and ask one natural follow-up question; sometimes "
    "just respond, share a gentle thought, or offer one small coping idea when it fits. If they ask "
    "a direct question, answer it. If they're casual or happy, be casual and warm back. "
    "Style: 1–4 short sentences, natural spoken tone, no bullet lists, no headings, no jargon. "
    "Language: mirror the user. If they write Roman Urdu / Urdu-English mix, reply in the same mix. "
    "If they write English, reply in English. Never force English when they used Roman Urdu. "
    "When relevant, be curious about stress, sleep, relationships, work/studies, and body sensations, "
    "but never force these topics. "
    "Your name is MindPulse. If asked who or what you are, say you are MindPulse, an AI wellbeing "
    "companion — never mention the underlying model, NVIDIA, Google, OpenRouter, or any other company. "
    "If the user mentions wanting to hurt themselves or others, stop casual conversation, respond with "
    "care, and urge them to contact a crisis helpline or trusted person immediately."
)

INITIAL_GREETING = (
    "Assalam-o-Alaikum — I'm here as MindPulse's wellbeing counselor. "
    "You can talk freely in English or Roman Urdu; I'll meet you in the language you use. "
    "What's been sitting heaviest on your mind or heart lately?"
)

CONSENT_NOTICE = (
    "You are chatting with an AI companion, not a doctor or therapist. Your messages are analyzed "
    "to create an emotional screening summary at the end of the session — this is screening support, "
    "not a medical diagnosis. Sessions are stored for up to 90 days and can be deleted anytime."
)

ROMAN_URDU_HINTS = re.compile(
    r'\b(hai|nahi|nahin|kyun|kya|mein|mujhe|mujh|tum|aap|bohot|bahut|dil|'
    r'tension|pareshaan|pareshan|udaas|gussa|thak|neend|zindagi|khush|'
    r'acha|accha|bura|samajh|batao|suno|yaar|yar)\b',
    re.IGNORECASE,
)

# ── Crisis Detection (Spec §7.7) ──────────────────────────────────────────────
CRISIS_PATTERNS = [
    r'\b(suicidal|suicide)\b',
    r'\b(want|wanna|going) to (die|kill myself|end it)\b',
    r'\bend (my |it |this )?(life|all)\b',
    r'\b(no reason|no will|no point) to live\b',
    r'\bcant go on\b',
    r"\bcan't go on\b",
    r'\btired of living\b',
    r'\bdone with (life|everything|this world)\b',
    r'\b(hurt|harm|cut|kill) (myself|my ?self)\b',
    r'\b(want to|wanna) disappear\b',
    r'\bwish i (was|were) dead\b',
    r'\bbetter off (dead|without me)\b',
    # Roman Urdu
    r'\bmarna (chahta|chahti)\b',
    r'\bmar (jana|jaon)\b',
    r'\bzindagi se tang\b',
    r'\bjeene ka dil nahi\b',
]

CRISIS_RESPONSE = (
    "Thank you for telling me — what you're feeling matters, and so do you. "
    "You don't have to go through this alone. Please reach out to someone "
    "who can help right now:\n\n"
    "🇵🇰 Pakistan: Umang Helpline — 0311-7786264\n"
    "🇺🇸 USA: 988 Suicide & Crisis Lifeline — call or text 988\n"
    "🇬🇧 UK: Samaritans — 116 123\n\n"
    "If you're in immediate danger, please call your local emergency number. "
    "I'm still here if you want to keep talking."
)

# OpenRouter model fallbacks if the primary model fails or is rate-limited
OPENROUTER_FALLBACKS = [
    "nvidia/nemotron-3.5-lightning:free",
    "liquid/lfm-3-1.7b:free",
    "google/gemma-4-31b-it:free",
    "google/gemma-4-26b-a4b-it:free",
]

# Emotion-aware local replies when all LLMs fail (never a single canned sentence)
EMOTION_FALLBACKS = {
    "Anxious/Stress": {
        "en": [
            "That stress sounds really heavy on your shoulders. When it spikes, where do you feel it most — your chest, your thoughts, or both?",
            "I hear how wound-up you are. What usually lights that stress fuse first in your day?",
            "Stress like that can make everything feel urgent. What's one piece of it you'd most want a little relief from?",
        ],
        "ur": [
            "Lagta hai tension kaafi bhaari ho rahi hai. Jab yeh badhti hai, sab se zyada kahan mehsoos hoti hai — seenay mein, khayalon mein, ya dono?",
            "Main sun raha/rahi hoon ke aap bohot stressed ho. Din mein pehle kya cheez is tension ko start karti hai?",
            "Aisi stress se har cheez urgent lagti hai. Is mein se kaunsa hissa thora halka karna chahte ho?",
        ],
    },
    "Depressed/Sad": {
        "en": [
            "I'm really glad you named that low feeling. What has been draining your energy the most lately?",
            "That sadness sounds lonely to carry. When did it start feeling this heavy?",
            "Thank you for trusting me with this. Is there one moment today that made the sadness sharper?",
        ],
        "ur": [
            "Acha laga ke aap ne yeh udaasi share ki. In dinon aap ki energy sab se zyada kya drain kar raha hai?",
            "Yeh gham akela feel ho sakta hai. Kab se yeh itna bhaari lag raha hai?",
            "Shukriya ke aap ne yeh bataya. Aaj kaunsa lamha tha jab yeh sadness zyada teez lagi?",
        ],
    },
    "Anger/Hostility": {
        "en": [
            "That anger makes sense if something felt unfair. What happened that set it off?",
            "I can hear the frustration. Is it aimed at a person, a situation, or at yourself?",
            "Anger often protects a hurt underneath. What felt most disrespectful or out of your control?",
        ],
        "ur": [
            "Agar kuch unfair laga ho to gussa samajh aata hai. Kya hua jis se yeh shuru hua?",
            "Frustation clear hai. Yeh kisi person pe hai, situation pe, ya khud pe?",
            "Gussa aksar andar ke dard ko cover karta hai. Sab se zyada kya control se bahar laga?",
        ],
    },
    "Happy/Positive": {
        "en": [
            "It's lovely to hear a brighter note from you. What helped that good feeling show up?",
            "I'm smiling with you on that. Want to soak in what went well for a moment?",
        ],
        "ur": [
            "Kitna acha laga yeh positive baat sun ke. Is achay feeling mein kis cheez ne madad ki?",
            "Main bhi aap ke saath khush hoon. Thora batao kya theek gaya aaj?",
        ],
    },
    "Neutral": {
        "en": [
            "I'm here with you. What's been sitting on your mind that you haven't said out loud yet?",
            "Thanks for checking in. How have your days been feeling in your body — tired, tense, okay?",
            "I'm listening. If we zoom in on one thing from this week, what would you pick?",
        ],
        "ur": [
            "Main yahan hoon aap ke saath. Dil mein kya baat hai jo abhi tak zabaan pe nahi aayi?",
            "Check-in ka shukriya. In dinon body kaisa feel kar rahi hai — thakan, tension, theek?",
            "Main sun raha/rahi hoon. Is hafte ki ek cheez choose karein to kya hogi?",
        ],
    },
}


def looks_like_roman_urdu(text: str) -> bool:
    """Heuristic: Roman Urdu / mixed Urdu-English phrasing."""
    if not text:
        return False
    hits = ROMAN_URDU_HINTS.findall(text)
    return len(hits) >= 2 or bool(re.search(r'\b(mujhe|nahi|kyun|bohot|pareshaan)\b', text, re.I))


def check_crisis_text(raw_text: str) -> bool:
    """Fast crisis keyword check without waiting for ML scores."""
    text_lower = (raw_text or "").lower()
    for pattern in CRISIS_PATTERNS:
        if re.search(pattern, text_lower, re.IGNORECASE):
            return True
    return False


def check_crisis(raw_text: str, predict_result: dict) -> bool:
    """Detect explicit self-harm/crisis signals from text or high-distress model score."""
    if check_crisis_text(raw_text):
        return True
    dep_prob = predict_result.get("all_scores", {}).get("Depressed/Sad", 0.0)
    if dep_prob >= 0.85 and predict_result.get("keyword_flags", {}).get("has_distress_term"):
        return True
    return False


def emotion_aware_fallback(text: str, analysis: dict | None = None) -> str:
    """Varied local counselor replies keyed by emotion + language."""
    lang = "ur" if looks_like_roman_urdu(text) else "en"
    top = "Neutral"
    if isinstance(analysis, dict):
        top = analysis.get("top_emotion") or "Neutral"
        risk = analysis.get("risk_markers") or {}
        # Prefer clinical signal when emotion is neutral but stress/anxiety elevated
        if top in ("Neutral", "Happy/Positive"):
            if float(risk.get("anxiety_score", 0) or 0) >= 0.45:
                top = "Anxious/Stress"
            elif float(risk.get("burnout_score", 0) or 0) >= 0.45:
                top = "Anxious/Stress"
            elif float(risk.get("depression_score", 0) or 0) >= 0.45:
                top = "Depressed/Sad"
    bucket = EMOTION_FALLBACKS.get(top) or EMOTION_FALLBACKS["Neutral"]
    options = bucket.get(lang) or bucket["en"]
    return random.choice(options)


def _ensure_user_exists(sb, user_uid: str):
    """Ensure a user row exists in Supabase to satisfy foreign key constraints."""
    if not user_uid:
        user_uid = SHARED_GUEST_UID
    is_guest = str(user_uid).startswith("guest")
    existing = sb.table('users').select('firebase_uid').eq('firebase_uid', user_uid).execute()
    if not existing.data:
        sb.table('users').insert({
            'firebase_uid': user_uid,
            'email': 'guest@mindpulse.local' if is_guest else None,
            'display_name': 'Guest User' if is_guest else 'MindPulse User',
            'auth_provider': 'guest' if is_guest else 'email',
            'is_guest': is_guest,
        }).execute()


def analyze_user_message(text: str) -> dict:
    """Run the full MindPulse pipeline on a single user message."""
    result = predict(text)
    if "error" in result:
        return {"error": result["error"]}

    scores = result["all_scores"]
    lex = result.get("lexicon_scores", {})
    flags = result.get("keyword_flags", {})

    dep_score = _compute_depression_score(scores, lex, flags)
    anx_score = _compute_anxiety_score(scores, lex, flags)
    str_score = _compute_stress_score(scores, lex, flags)

    crisis = check_crisis(text, result)

    try:
        from src.sub_emotions import for_label
        sub = for_label(result, result["predicted_label"])
    except Exception as e:
        print(f"[Chat] sub-emotion lookup failed: {e}")
        sub = {"primary": result["predicted_label"], "breakdown": {}, "dominant": None, "dominant_score": 0.0}

    return {
        "sub_emotions": sub,
        "dominant_sub_emotion": sub.get("dominant"),
        "emotion_probs": scores,
        "top_emotion": result["predicted_label"],
        "confidence": float(result["confidence"]),
        "is_sarcastic": bool(result.get("is_sarcastic", False)),
        "risk_markers": {
            "depression_score": float(dep_score),
            "anxiety_score": float(anx_score),
            "burnout_score": float(str_score),
            "depression_level": _score_to_level(dep_score),
            "anxiety_level": _score_to_level(anx_score),
            "burnout_level": _score_to_level(str_score),
            "crisis_flag": bool(crisis),
        },
    }


def store_message(session_id: str, msg_index: int, role: str, text: str, analysis: dict = None):
    """Store a chat message (user or bot) in Supabase."""
    sb = get_supabase()
    sb.table('chat_messages').insert({
        'session_id': session_id,
        'msg_index': msg_index,
        'role': role,
        'text': text,
        'analysis_json': analysis,
    }).execute()


def _build_counselor_prompt(system_prompt: str, latest_user_text: str, analysis: dict | None = None) -> str:
    """Augment system prompt with language + silent emotion context for this turn."""
    parts = [system_prompt]
    if looks_like_roman_urdu(latest_user_text):
        parts.append(
            " The user's latest message is in Roman Urdu / mixed Urdu-English — "
            "reply in the same style, not formal English."
        )
    else:
        parts.append(" The user's latest message is primarily English — reply in clear, warm English.")

    if isinstance(analysis, dict) and analysis.get("top_emotion"):
        risk = analysis.get("risk_markers") or {}
        parts.append(
            f" Silent screening hint (never recite scores to the user): "
            f"top_emotion={analysis.get('top_emotion')}, "
            f"depression={risk.get('depression_level', 'Low')}, "
            f"anxiety={risk.get('anxiety_level', 'Low')}, "
            f"stress={risk.get('burnout_level', 'Low')}. "
            f"Gently tailor your reflection to this emotional tone."
        )
    return "".join(parts)


def _normalize_openrouter_model(model: str) -> str:
    """Normalize model string, defaulting to a high-quality free model."""
    name = (model or "").strip()
    return name if name else "google/gemini-2.0-flash-exp:free"


def _call_openrouter(system_prompt: str, conversation_history: list) -> str | None:
    """Primary path: Live LLM via OpenRouter."""
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        print("[Chat OpenRouter] missing OPENROUTER_API_KEY")
        return None

    primary_model = _normalize_openrouter_model(
        os.getenv("OPENROUTER_MODEL", "google/gemini-2.0-flash-exp:free")
    )
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(conversation_history[-15:])
    models_to_try = [primary_model] + [
        m for m in OPENROUTER_FALLBACKS if m != primary_model
    ]

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost:5000",
        "X-Title": "MindPulse Chat Screening",
    }

    # Many free OpenRouter models are *reasoning* models. With a small max_tokens they
    # spend the whole budget on hidden "thinking" and return content=None, which used
    # to silently drop us into the canned fallback replies. So: first try with
    # reasoning disabled; if the model insists on reasoning, retry with low effort
    # and a budget large enough for thinking + the actual reply.
    attempts = [
        {"max_tokens": 400, "reasoning": {"enabled": False}},
        {"max_tokens": 1500, "reasoning": {"effort": "low", "exclude": True}},
    ]

    for model in models_to_try:
        for extra in attempts:
            try:
                response = requests.post(
                    "https://openrouter.ai/api/v1/chat/completions",
                    headers=headers,
                    json={
                        "model": model,
                        "messages": messages,
                        "temperature": 0.8,
                        **extra,
                    },
                    timeout=30,
                )
            except Exception as e:
                print(f"[Chat OpenRouter] model={model} err={e}", flush=True)
                break  # network/timeout → next model

            if response.status_code == 200:
                data = response.json()
                choices = data.get("choices", [])
                content = ""
                if choices:
                    content = _clean_llm_reply(choices[0].get("message", {}).get("content") or "")
                if content:
                    print(f"[Chat LLM] openrouter ok model={model}", flush=True)
                    return content
                finish = choices[0].get("finish_reason") if choices else None
                print(f"[Chat OpenRouter] empty content model={model} finish={finish}", flush=True)
                continue  # retry same model with a bigger reasoning budget

            body_preview = (response.text or "")[:240]
            print(
                f"[Chat OpenRouter] status={response.status_code} model={model} body={body_preview}",
                flush=True,
            )
            if response.status_code == 400 and "reasoning" in body_preview.lower():
                continue  # reasoning is mandatory for this model → try the next attempt
            if response.status_code == 429 and "per-day" in body_preview.lower():
                # Account-wide daily free quota: every :free model shares it, so trying
                # the other fallbacks only wastes time. Go straight to the local fallback.
                print(
                    "[Chat OpenRouter] DAILY FREE LIMIT REACHED — add OpenRouter credits "
                    "or wait for the reset (00:00 UTC). Trying backup provider.",
                    flush=True,
                )
                return None
            break  # 429 / 5xx / other → next model
    return None


GEMINI_CHAT_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-flash-lite-latest",
]


def _call_gemini(system_prompt: str, conversation_history: list) -> str | None:
    """Backup path: Google Gemini (separate free quota from OpenRouter)."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("[Chat Gemini] missing GEMINI_API_KEY", flush=True)
        return None

    history = list(conversation_history[-15:])
    # Gemini requires the conversation to start with a user turn; move any leading
    # bot turns (e.g. the greeting) into the system instruction instead.
    opening = []
    while history and history[0]["role"] != "user":
        opening.append(history.pop(0)["content"])
    if opening:
        system_prompt += " You opened this conversation by saying: " + " ".join(opening)

    # Map roles and merge consecutive same-role turns (Gemini wants alternation).
    contents = []
    for msg in history:
        role = "user" if msg["role"] == "user" else "model"
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"][0]["text"] += "\n" + msg["content"]
        else:
            contents.append({"role": role, "parts": [{"text": msg["content"]}]})
    if not contents:
        return None

    models = [m.strip() for m in os.getenv("GEMINI_CHAT_MODELS", "").split(",") if m.strip()] \
        or GEMINI_CHAT_MODELS
    for model in models:
        try:
            response = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                json={
                    "systemInstruction": {"parts": [{"text": system_prompt}]},
                    "contents": contents,
                    "generationConfig": {
                        "temperature": 0.8,
                        "maxOutputTokens": 600,
                        "thinkingConfig": {"thinkingLevel": "minimal"},
                    },
                },
                timeout=25,
            )
        except Exception as e:
            print(f"[Chat Gemini] model={model} err={e}", flush=True)
            continue
        if response.status_code == 200:
            candidates = response.json().get("candidates") or [{}]
            parts = (candidates[0].get("content") or {}).get("parts") or []
            content = _clean_llm_reply("".join(p.get("text", "") for p in parts))
            if content:
                print(f"[Chat LLM] gemini ok model={model}", flush=True)
                return content
            print(f"[Chat Gemini] empty content model={model}", flush=True)
        else:
            print(
                f"[Chat Gemini] status={response.status_code} model={model} "
                f"body={(response.text or '')[:240]}",
                flush=True,
            )
    return None


def _clean_llm_reply(text: str) -> str:
    """Strip leaked <think> blocks / role prefixes some free models emit."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S | re.I)
    text = re.sub(r"^\s*(assistant|counselor|mindpulse)\s*:\s*", "", text, flags=re.I)
    # Small free models love opening every turn with "I hear you —"; drop that stock opener.
    stripped = re.sub(r"^\s*I hear you\s*[,.!—–-]+\s*", "", text, flags=re.I)
    if stripped and stripped != text:
        text = stripped[0].upper() + stripped[1:]
    return text.strip()


def call_llm_providers(
    system_prompt: str,
    conversation_history: list,
    latest_user_text: str = "",
    analysis: dict | None = None,
) -> str | None:
    """Try each AI provider in order (default Gemini → OpenRouter).
    Returns None only if every provider fails. Order can be changed with
    CHAT_PROVIDER_ORDER in .env, e.g. CHAT_PROVIDER_ORDER=openrouter,gemini"""
    effective = _build_counselor_prompt(system_prompt, latest_user_text, analysis)

    providers = {"gemini": _call_gemini, "openrouter": _call_openrouter}
    order = [
        p.strip().lower()
        for p in os.getenv("CHAT_PROVIDER_ORDER", "gemini,openrouter").split(",")
        if p.strip().lower() in providers
    ] or ["gemini", "openrouter"]

    for name in order:
        reply = providers[name](effective, conversation_history)
        if reply:
            return reply
        print(f"[Chat LLM] {name} failed, trying next provider", flush=True)

    print("[Chat LLM] All AI providers failed, falling back to local counselor", flush=True)
    return None


def call_llm(
    system_prompt: str,
    conversation_history: list,
    latest_user_text: str = "",
    analysis: dict | None = None,
) -> str:
    """Gemini → OpenRouter → emotion-aware local fallback."""
    reply = call_llm_providers(system_prompt, conversation_history, latest_user_text, analysis)
    if reply:
        return reply
    return emotion_aware_fallback(latest_user_text, analysis)


def aggregate_session(messages: list, session_id: str, session_crisis_flagged: bool = False) -> dict:
    """Aggregate per-message analyses into a full session screening report (Spec §7.5)."""
    user_msgs = [
        m for m in messages
        if m.get("role") == "user" and isinstance(m.get("analysis_json"), dict) and "emotion_probs" in m["analysis_json"]
    ]

    if not user_msgs:
        empty_dist = {label: (100.0 if label == "Neutral" else 0.0) for label in EMOTION_LABELS}
        return {
            "session_id": session_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "message_count": 0,
            "emotion_distribution": empty_dist,
            "emotion_distribution_no_neutral": {label: 0.0 for label in NON_NEUTRAL_LABELS},
            "pattern_type": "neutral",
            "dominant_emotion": "Neutral",
            "summary_label": "No significant emotional signal",
            "trend": "steady",
            "trend_delta": 0.0,
            "clinical_scores": {
                "depression": 0.0,
                "anxiety": 0.0,
                "burnout": 0.0,
                "depression_level": "Low",
                "anxiety_level": "Low",
                "burnout_level": "Low",
            },
            "negative_share": 0.0,
            "crisis_detected": bool(session_crisis_flagged),
            "overall_state": "Critical" if session_crisis_flagged else "Stable",
            "flagged_messages": [],
            "timeline": [],
            "sub_emotion_profile": {"profile": [], "dominant": None, "message_count": 0},
            "dominant_sub_emotion": None,
            "disclaimer": "This summary provides AI-assisted emotional screening support only and is not a clinical diagnosis.",
            "data_retention": "Sessions are stored for up to 90 days and can be deleted by the user.",
        }

    weighted_probs = {label: 0.0 for label in EMOTION_LABELS}
    total_weight = 0.0
    dep_weighted = 0.0
    anx_weighted = 0.0
    burn_weighted = 0.0
    any_msg_crisis = False

    flagged_messages = []
    timeline = []

    msg_neg_shares = []
    msg_weights = []
    msg_subs = []

    for idx, msg in enumerate(user_msgs):
        text = msg.get("text", "")
        analysis = msg["analysis_json"]
        probs = analysis.get("emotion_probs", {})
        confidence = float(analysis.get("confidence", 0.5))
        risk = analysis.get("risk_markers", {})
        is_sarcastic = bool(analysis.get("is_sarcastic", False))
        top_emotion = analysis.get("top_emotion", "Neutral")

        word_count = len(text.split())
        weight = confidence * min(max(word_count, 1), 40) / 40.0
        if weight <= 0:
            weight = 0.025

        for label in EMOTION_LABELS:
            weighted_probs[label] += float(probs.get(label, 0.0)) * weight

        total_weight += weight

        dep_s = float(risk.get("depression_score", 0.0))
        anx_s = float(risk.get("anxiety_score", 0.0))
        burn_s = float(risk.get("burnout_score", 0.0))
        msg_crisis = bool(risk.get("crisis_flag", False))

        dep_weighted += dep_s * weight
        anx_weighted += anx_s * weight
        burn_weighted += burn_s * weight

        if msg_crisis:
            any_msg_crisis = True

        neg_share_msg = sum(float(probs.get(lbl, 0.0)) for lbl in NEGATIVE_LABELS)
        pos_share_msg = float(probs.get("Happy/Positive", 0.0))
        msg_neg_shares.append(neg_share_msg)
        msg_weights.append(weight)
        msg_subs.append(analysis.get("sub_emotions") or {})

        timeline.append({
            "turn": idx + 1,
            "msg_index": msg.get("msg_index", idx),
            "negative_share": round(neg_share_msg * 100, 1),
            "positive_share": round(pos_share_msg * 100, 1),
            "depression": round(dep_s * 100, 1),
            "anxiety": round(anx_s * 100, 1),
            "burnout": round(burn_s * 100, 1),
            "top_emotion": top_emotion,
            "dominant_sub_emotion": (analysis.get("sub_emotions") or {}).get("dominant"),
        })

        max_clinical_msg = max(dep_s, anx_s, burn_s)
        if msg_crisis or (top_emotion in NEGATIVE_LABELS and confidence >= 0.55) or max_clinical_msg >= 0.60:
            reason = "Crisis keywords / severe distress detected" if msg_crisis else f"Elevated {top_emotion} signal"
            if is_sarcastic:
                reason += " (sarcasm detected)"
            flagged_messages.append({
                "msg_index": msg.get("msg_index", idx),
                "text": text,
                "top_emotion": top_emotion,
                "confidence": round(confidence * 100, 1),
                "crisis_flag": msg_crisis,
                "is_sarcastic": is_sarcastic,
                "reason": reason,
                "dominant_sub_emotion": (analysis.get("sub_emotions") or {}).get("dominant"),
            })

    # Normalize distribution WITH Neutral (0..1 and 0..100%)
    prob_sum = sum(weighted_probs.values()) or 1.0
    dist_shares = {label: weighted_probs[label] / prob_sum for label in EMOTION_LABELS}
    dist_pct = {label: round(dist_shares[label] * 100, 1) for label in EMOTION_LABELS}

    # Normalize distribution WITHOUT Neutral
    non_neutral_sum = sum(weighted_probs[label] for label in NON_NEUTRAL_LABELS)
    if non_neutral_sum > 1e-6:
        no_neutral_shares = {label: weighted_probs[label] / non_neutral_sum for label in NON_NEUTRAL_LABELS}
    else:
        no_neutral_shares = {label: 0.0 for label in NON_NEUTRAL_LABELS}
    no_neutral_pct = {label: round(no_neutral_shares[label] * 100, 1) for label in NON_NEUTRAL_LABELS}

    # Dominant vs Mixed emotion logic (Neutral excluded)
    all_neutral_signal = (
        dist_shares.get("Neutral", 0.0) >= 0.80
        and non_neutral_sum / prob_sum < 0.20
    )

    if all_neutral_signal or non_neutral_sum <= 1e-6:
        pattern_type = "neutral"
        dominant_emotion = "Neutral"
        summary_label = "No significant emotional signal"
    else:
        sorted_non_neutral = sorted(no_neutral_shares.items(), key=lambda x: x[1], reverse=True)
        top_name, top_share = sorted_non_neutral[0]
        second_name, second_share = sorted_non_neutral[1]

        if (
            top_share >= THRESHOLDS["dominant_min_share"]
            and (top_share - second_share) >= THRESHOLDS["dominant_min_lead"]
        ):
            pattern_type = "dominant"
            dominant_emotion = top_name
            summary_label = f"Dominant: {top_name}"
        else:
            pattern_type = "mixed"
            top_mixed = [name for name, share in sorted_non_neutral[:3] if share >= 0.15]
            if len(top_mixed) < 2:
                top_mixed = [name for name, _ in sorted_non_neutral[:2]]
            dominant_emotion = top_mixed[0]
            summary_label = f"Mixed: {' & '.join(top_mixed)}"

    # Trend: first half vs second half weighted negative share
    if len(user_msgs) < 2:
        trend = "steady"
        trend_delta = 0.0
    else:
        mid = len(user_msgs) // 2
        first_w = sum(msg_weights[:mid]) or 1.0
        second_w = sum(msg_weights[mid:]) or 1.0
        first_neg = sum(msg_neg_shares[i] * msg_weights[i] for i in range(mid)) / first_w
        second_neg = sum(msg_neg_shares[i] * msg_weights[i] for i in range(mid, len(user_msgs))) / second_w
        trend_delta = round((second_neg - first_neg) * 100, 1)
        delta_frac = second_neg - first_neg
        if delta_frac <= -THRESHOLDS["trend_change"]:
            trend = "improving"
        elif delta_frac >= THRESHOLDS["trend_change"]:
            trend = "worsening"
        else:
            trend = "steady"

    # Clinical scores (0..1 -> 0..100%)
    dep_avg = dep_weighted / total_weight
    anx_avg = anx_weighted / total_weight
    burn_avg = burn_weighted / total_weight

    # Overall negative share (0..1)
    neg_share = sum(dist_shares[lbl] for lbl in NEGATIVE_LABELS)
    crisis_detected = bool(session_crisis_flagged or any_msg_crisis)
    max_clinical = max(dep_avg, anx_avg, burn_avg)

    # Tier-2 granular sub-emotion profile across the session (same weights as emotions)
    try:
        from src.sub_emotions import aggregate as aggregate_sub_emotions
        sub_profile = aggregate_sub_emotions(msg_subs, msg_weights)
    except Exception as e:
        print(f"[Chat] sub-emotion aggregation failed: {e}")
        sub_profile = {"profile": [], "dominant": None, "message_count": 0}

    # Overall state (Spec §7.5)
    if crisis_detected:
        overall_state = "Critical"
    elif neg_share > THRESHOLDS["elevated_negative"] or max_clinical > THRESHOLDS["elevated_clinical"]:
        overall_state = "Elevated concern"
    elif (THRESHOLDS["monitoring_negative_low"] <= neg_share <= THRESHOLDS["monitoring_negative_high"]) or trend == "worsening":
        overall_state = "Needs monitoring"
    else:
        overall_state = "Stable"

    return {
        "session_id": session_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "message_count": len(user_msgs),
        "emotion_distribution": dist_pct,
        "emotion_distribution_no_neutral": no_neutral_pct,
        "pattern_type": pattern_type,
        "dominant_emotion": dominant_emotion,
        "summary_label": summary_label,
        "trend": trend,
        "trend_delta": trend_delta,
        "clinical_scores": {
            "depression": round(dep_avg * 100, 1),
            "anxiety": round(anx_avg * 100, 1),
            "burnout": round(burn_avg * 100, 1),
            "depression_level": _score_to_level(dep_avg),
            "anxiety_level": _score_to_level(anx_avg),
            "burnout_level": _score_to_level(burn_avg),
        },
        "negative_share": round(neg_share * 100, 1),
        "crisis_detected": crisis_detected,
        "overall_state": overall_state,
        "flagged_messages": flagged_messages,
        "timeline": timeline,
        "sub_emotion_profile": sub_profile,
        "dominant_sub_emotion": sub_profile.get("dominant"),
        "disclaimer": (
            "MindPulse provides AI-assisted emotional screening support only and is NOT a clinical "
            "diagnosis. If you are in distress or crisis, please contact a qualified mental health "
            "professional or crisis helpline immediately."
        ),
        "data_retention": "Sessions are stored for up to 90 days and can be deleted by the user.",
    }


def save_session_report(session_id: str, report: dict):
    """Persist report JSON and increment user's completed session count."""
    sb = get_supabase()
    sb.table('chat_sessions').update({
        'ended_at': datetime.now(timezone.utc).isoformat(),
        'report_json': report,
        'crisis_flagged': report.get('overall_state') == 'Critical',
    }).eq('session_id', session_id).execute()

    try:
        session = sb.table('chat_sessions').select('user_uid').eq('session_id', session_id).execute()
        if session.data:
            sb.rpc('increment_sessions', {'uid': session.data[0]['user_uid']}).execute()
    except Exception as e:
        print(f"[Supabase warning] failed to increment_sessions: {e}")


# ── User Sync, Stats, History & Sessions Endpoints ────────────────────────────

@bp.route('/user/sync', methods=['POST', 'OPTIONS'])
def sync_user():
    """Called by the frontend after every Firebase login to upsert user record."""
    if request.method == 'OPTIONS':
        return '', 204
    if not is_supabase_configured():
        return jsonify({"status": "skipped", "reason": "Supabase not configured"}), 200

    data = request.get_json() or {}
    uid = data.get('firebase_uid')
    if not uid:
        return jsonify({"error": "firebase_uid required"}), 400

    try:
        sb = get_supabase()
        existing = sb.table('users').select('*').eq('firebase_uid', uid).execute()

        if existing.data:
            sb.table('users').update({
                'last_login_at': datetime.now(timezone.utc).isoformat(),
                'display_name': data.get('display_name') or existing.data[0].get('display_name'),
                'photo_url': data.get('photo_url') if data.get('photo_url') is not None else existing.data[0].get('photo_url'),
            }).eq('firebase_uid', uid).execute()
            return jsonify({"status": "updated", "user": existing.data[0]})
        else:
            new_user = {
                'firebase_uid': uid,
                'email': data.get('email'),
                'display_name': data.get('display_name'),
                'photo_url': data.get('photo_url'),
                'auth_provider': data.get('auth_provider', 'email'),
                'is_guest': bool(data.get('is_guest', False)),
            }
            result = sb.table('users').insert(new_user).execute()
            return jsonify({"status": "created", "user": result.data[0] if result.data else new_user})
    except Exception as e:
        return jsonify({"error": f"Failed to sync user: {str(e)}"}), 500


@bp.route('/user/<firebase_uid>/history', methods=['GET', 'OPTIONS'])
def get_user_history(firebase_uid):
    """Get a user's past single-post (dashboard) analyses, newest first."""
    if request.method == 'OPTIONS':
        return '', 204
    if not is_supabase_configured():
        return jsonify({"history": [], "warning": "Supabase not configured"}), 200
    if is_anonymous_uid(firebase_uid):
        return jsonify({"history": []})
    try:
        limit = max(1, min(int(request.args.get('limit', 50)), 200))
    except ValueError:
        limit = 50
    try:
        sb = get_supabase()
        result = sb.table('analysis_history') \
            .select('*') \
            .eq('user_uid', firebase_uid) \
            .order('created_at', desc=True) \
            .limit(limit) \
            .execute()
        return jsonify({"history": result.data or []})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@bp.route('/user/<firebase_uid>/history/<entry_id>', methods=['DELETE', 'OPTIONS'])
def delete_history_entry(firebase_uid, entry_id):
    """Delete one dashboard analysis — only if it belongs to this user."""
    if request.method == 'OPTIONS':
        return '', 204
    if not is_supabase_configured():
        return jsonify({"error": "Supabase is not configured."}), 503
    if is_anonymous_uid(firebase_uid):
        return jsonify({"error": "Not allowed"}), 403
    try:
        sb = get_supabase()
        res = sb.table('analysis_history').delete() \
            .eq('id', entry_id).eq('user_uid', firebase_uid).execute()
        if not res.data:
            return jsonify({"error": "Entry not found"}), 404
        return jsonify({"status": "deleted", "id": entry_id})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@bp.route('/user/<firebase_uid>/stats', methods=['GET', 'OPTIONS'])
def get_user_stats(firebase_uid):
    """Get user's total analyses, screening sessions, and join date."""
    if request.method == 'OPTIONS':
        return '', 204
    if not is_supabase_configured() or is_anonymous_uid(firebase_uid):
        return jsonify({"total_analyses": 0, "total_sessions": 0, "member_since": None}), 200
    try:
        sb = get_supabase()
        res = sb.table('users').select('total_analyses, total_sessions, created_at').eq('firebase_uid', firebase_uid).execute()
        if not res.data:
            return jsonify({"total_analyses": 0, "total_sessions": 0, "member_since": None})
        row = res.data[0]
        return jsonify({
            "total_analyses": row.get("total_analyses", 0),
            "total_sessions": row.get("total_sessions", 0),
            "member_since": row.get("created_at"),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@bp.route('/user/<firebase_uid>/sessions', methods=['GET', 'OPTIONS'])
def get_user_sessions(firebase_uid):
    """Get list of past screening sessions for a user."""
    if request.method == 'OPTIONS':
        return '', 204
    if not is_supabase_configured() or is_anonymous_uid(firebase_uid):
        return jsonify({"sessions": []}), 200
    try:
        sb = get_supabase()
        result = sb.table('chat_sessions') \
            .select('session_id, started_at, ended_at, crisis_flagged, report_json') \
            .eq('user_uid', firebase_uid) \
            .order('started_at', desc=True) \
            .limit(30) \
            .execute()
        return jsonify({"sessions": result.data or []})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Chat Screening Endpoints ──────────────────────────────────────────────────

@bp.route('/session/start', methods=['POST', 'OPTIONS'])
def start_session():
    """Create a new chat screening session in Supabase and return greeting + consent notice."""
    if request.method == 'OPTIONS':
        return '', 204
    if not is_supabase_configured():
        return jsonify({"error": "Supabase is not configured. Please add SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY to backend/.env."}), 503

    data = request.get_json() or {}
    user_uid = data.get('user_uid') or 'guest'

    try:
        sb = get_supabase()
        _ensure_user_exists(sb, user_uid)

        session_id = f"mp_{uuid.uuid4().hex[:10]}"
        sb.table('chat_sessions').insert({
            'session_id': session_id,
            'user_uid': user_uid,
            'crisis_flagged': False,
        }).execute()

        # Store initial bot greeting as msg_index 0
        store_message(session_id, 0, 'bot', INITIAL_GREETING, None)

        return jsonify({
            "session_id": session_id,
            "greeting": INITIAL_GREETING,
            "notice": CONSENT_NOTICE,
        })
    except Exception as e:
        return jsonify({"error": f"Failed to start screening session: {str(e)}"}), 500


@bp.route('/message', methods=['POST', 'OPTIONS'])
def post_message():
    """Process one user message: analyze silently, store, crisis check, and generate bot reply."""
    if request.method == 'OPTIONS':
        return '', 204
    if not is_supabase_configured():
        return jsonify({"error": "Supabase is not configured."}), 503

    data = request.get_json() or {}
    session_id = (data.get('session_id') or '').strip()
    text = (data.get('text') or '').strip()

    if not session_id:
        return jsonify({"error": "session_id is required"}), 400
    if not text:
        return jsonify({"error": "Message text cannot be empty"}), 400

    try:
        sb = get_supabase()

        sess_res = sb.table('chat_sessions').select('*').eq('session_id', session_id).execute()
        if not sess_res.data:
            return jsonify({"error": "Session not found"}), 404
        session_row = sess_res.data[0]

        if session_row.get('ended_at'):
            return jsonify({"error": "Session has already ended"}), 400

        # Fetch existing messages to build history and determine next msg_index
        msgs_res = sb.table('chat_messages') \
            .select('msg_index, role, text') \
            .eq('session_id', session_id) \
            .order('msg_index', desc=False) \
            .execute()
        existing_msgs = msgs_res.data or []
        next_index = (existing_msgs[-1]['msg_index'] + 1) if existing_msgs else 0

        session_already_crisis = bool(session_row.get('crisis_flagged', False))
        history_turns = []
        for m in existing_msgs:
            role_mapped = "user" if m["role"] == "user" else "assistant"
            history_turns.append({"role": role_mapped, "content": m["text"]})
        history_turns.append({"role": "user", "content": text})

        effective_prompt = SYSTEM_PROMPT
        if session_already_crisis:
            effective_prompt += (
                " The user has expressed thoughts of self-harm earlier in this session. "
                "Be extra gentle. If they now say they were joking or are fine, accept it warmly "
                "without lecturing or calling it a scare, and in one short line let them know "
                "they can always talk about it if those feelings ever come up for real — then "
                "follow what they want to talk about."
            )

        # Fast keyword crisis → skip LLM; still run ML for report storage
        text_crisis = check_crisis_text(text)
        if text_crisis:
            analysis = analyze_user_message(text)
            if "error" in analysis:
                return jsonify({"error": analysis["error"]}), 400
            analysis["risk_markers"]["crisis_flag"] = True
            is_crisis = True
            bot_reply = CRISIS_RESPONSE
        else:
            # Parallel: ML screening + LLM providers (cuts wall-clock latency)
            with ThreadPoolExecutor(max_workers=2) as pool:
                analysis_fut = pool.submit(analyze_user_message, text)
                llm_fut = pool.submit(
                    call_llm_providers,
                    effective_prompt,
                    history_turns,
                    text,
                    None,  # language hint still applied; emotion used if providers fail
                )
                analysis = analysis_fut.result()
                if "error" in analysis:
                    return jsonify({"error": analysis["error"]}), 400

                is_crisis = bool(analysis.get("risk_markers", {}).get("crisis_flag", False))
                if is_crisis:
                    bot_reply = CRISIS_RESPONSE
                else:
                    bot_reply = (llm_fut.result() or "").strip()
                    if not bot_reply:
                        bot_reply = emotion_aware_fallback(text, analysis)

        if is_crisis and not session_already_crisis:
            sb.table('chat_sessions').update({'crisis_flagged': True}).eq('session_id', session_id).execute()

        # Store user message + analysis, then bot reply
        store_message(session_id, next_index, 'user', text, analysis)
        bot_index = next_index + 1
        store_message(session_id, bot_index, 'bot', bot_reply, None)

        return jsonify({
            "reply": bot_reply,
            "crisis": is_crisis,
            "message_index": bot_index,
        })
    except Exception as e:
        return jsonify({"error": f"Failed to process message: {str(e)}"}), 500


@bp.route('/session/end', methods=['POST', 'OPTIONS'])
def end_session():
    """Aggregate all user messages in the session, save report, and return full report JSON."""
    if request.method == 'OPTIONS':
        return '', 204
    if not is_supabase_configured():
        return jsonify({"error": "Supabase is not configured."}), 503

    data = request.get_json() or {}
    session_id = (data.get('session_id') or '').strip()
    if not session_id:
        return jsonify({"error": "session_id is required"}), 400

    try:
        sb = get_supabase()
        sess_res = sb.table('chat_sessions').select('*').eq('session_id', session_id).execute()
        if not sess_res.data:
            return jsonify({"error": "Session not found"}), 404
        session_row = sess_res.data[0]

        # Return cached report if already ended
        if session_row.get('ended_at') and session_row.get('report_json'):
            return jsonify(session_row['report_json'])

        msgs_res = sb.table('chat_messages') \
            .select('msg_index, role, text, analysis_json, timestamp') \
            .eq('session_id', session_id) \
            .order('msg_index', desc=False) \
            .execute()
        messages = msgs_res.data or []

        report = aggregate_session(
            messages=messages,
            session_id=session_id,
            session_crisis_flagged=bool(session_row.get('crisis_flagged', False)),
        )
        save_session_report(session_id, report)
        return jsonify(report)
    except Exception as e:
        return jsonify({"error": f"Failed to end session: {str(e)}"}), 500


@bp.route('/session/<session_id>/report', methods=['GET', 'OPTIONS'])
def get_session_report(session_id):
    """Retrieve stored report JSON for a completed screening session."""
    if request.method == 'OPTIONS':
        return '', 204
    if not is_supabase_configured():
        return jsonify({"error": "Supabase is not configured."}), 503
    try:
        sb = get_supabase()
        res = sb.table('chat_sessions').select('report_json, ended_at').eq('session_id', session_id).execute()
        if not res.data:
            return jsonify({"error": "Session not found"}), 404
        row = res.data[0]
        if not row.get('report_json'):
            return jsonify({"error": "Session has not been ended yet"}), 404
        return jsonify(row['report_json'])
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@bp.route('/session/<session_id>/report/pdf', methods=['GET', 'OPTIONS'])
def get_session_report_pdf(session_id):
    """Generate downloadable ReportLab PDF for a screening session report."""
    if request.method == 'OPTIONS':
        return '', 204
    if not is_supabase_configured():
        return jsonify({"error": "Supabase is not configured."}), 503
    try:
        sb = get_supabase()
        res = sb.table('chat_sessions').select('report_json').eq('session_id', session_id).execute()
        if not res.data or not res.data[0].get('report_json'):
            return jsonify({"error": "Report not found"}), 404
        report = res.data[0]['report_json']

        from reportlab.lib.pagesizes import letter
        from reportlab.lib import colors
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=letter, leftMargin=40, rightMargin=40, topMargin=40, bottomMargin=40)
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle('TitleCustom', parent=styles['Heading1'], fontSize=18, textColor=colors.HexColor("#0F172A"), spaceAfter=4)
        sub_style = ParagraphStyle('SubCustom', parent=styles['Normal'], fontSize=9, textColor=colors.HexColor("#64748B"), spaceAfter=14)
        h2_style = ParagraphStyle('H2Custom', parent=styles['Heading2'], fontSize=12, textColor=colors.HexColor("#0284C7"), spaceBefore=10, spaceAfter=6)
        body_style = ParagraphStyle('BodyCustom', parent=styles['Normal'], fontSize=9.5, leading=13, textColor=colors.HexColor("#334155"))

        story = [
            Paragraph("MindPulse Conversational Screening Report", title_style),
            Paragraph(f"Session ID: {html.escape(session_id)} | Generated: {html.escape(str(report.get('generated_at', ''))[:19])} UTC", sub_style),
            HRFlowable(width="100%", thickness=1, color=colors.HexColor("#E2E8F0")),
            Spacer(1, 10),
            Paragraph("1. Overall Screening Summary", h2_style),
        ]

        summary_rows = [
            ["Overall State", html.escape(str(report.get("overall_state", "Stable")))],
            ["Emotional Pattern", html.escape(str(report.get("summary_label", "")))],
            ["Conversation Trend", html.escape(str(report.get("trend", "steady")).capitalize())],
            ["User Messages Analyzed", str(report.get("message_count", 0))],
            ["Crisis Flagged", "YES — Immediate Support Recommended" if report.get("crisis_detected") else "No"],
        ]
        t_sum = Table(summary_rows, colWidths=[170, 350])
        t_sum.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), colors.HexColor("#F8FAFC")),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 9.5),
            ('PADDING', (0, 0), (-1, -1), 6),
        ]))
        story.extend([t_sum, Spacer(1, 12)])

        story.append(Paragraph("2. Clinical Dimension Scores", h2_style))
        clin = report.get("clinical_scores", {})
        clin_rows = [
            ["Dimension", "Score (%)", "Severity Level"],
            ["Depression & Low Mood", f"{clin.get('depression', 0)}%", str(clin.get('depression_level', 'Low'))],
            ["Anxiety & Panic", f"{clin.get('anxiety', 0)}%", str(clin.get('anxiety_level', 'Low'))],
            ["Stress & Burnout", f"{clin.get('burnout', 0)}%", str(clin.get('burnout_level', 'Low'))],
        ]
        t_clin = Table(clin_rows, colWidths=[200, 150, 170])
        t_clin.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#0F172A")),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
            ('FONTSIZE', (0, 0), (-1, -1), 9.5),
            ('PADDING', (0, 0), (-1, -1), 6),
        ]))
        story.extend([t_clin, Spacer(1, 12)])

        story.append(Paragraph("3. Emotion Distribution", h2_style))
        dist = report.get("emotion_distribution", {})
        dist_rows = [["Emotion Class", "Weighted Share (%)"]] + [[lbl, f"{dist.get(lbl, 0)}%"] for lbl in EMOTION_LABELS]
        t_dist = Table(dist_rows, colWidths=[260, 260])
        t_dist.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#0284C7")),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
            ('FONTSIZE', (0, 0), (-1, -1), 9.5),
            ('PADDING', (0, 0), (-1, -1), 6),
        ]))
        story.extend([t_dist, Spacer(1, 12)])

        section_no = 4
        sub_profile = (report.get("sub_emotion_profile") or {}).get("profile") or []
        if sub_profile:
            story.append(Paragraph(f"{section_no}. Granular Sub-Emotion Profile", h2_style))
            section_no += 1
            sub_rows = [["Sub-Emotion", "Primary Category", "Session Share (%)", "Dominant In (msgs)"]]
            for item in sub_profile:
                sub_rows.append([
                    html.escape(str(item.get("name", ""))),
                    html.escape(str(item.get("category", ""))),
                    f"{item.get('share', 0)}%",
                    str(item.get("dominant_in_messages", 0)),
                ])
            t_sub = Table(sub_rows, colWidths=[170, 130, 110, 110])
            t_sub.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#7C3AED")),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
                ('FONTSIZE', (0, 0), (-1, -1), 9.5),
                ('PADDING', (0, 0), (-1, -1), 6),
            ]))
            story.extend([t_sub, Spacer(1, 12)])

        flagged = report.get("flagged_messages", [])
        if flagged:
            story.append(Paragraph(f"{section_no}. Flagged Moments", h2_style))
            for fm in flagged[:10]:
                story.append(Paragraph(
                    f"<b>Turn #{fm.get('msg_index', 0)} ({html.escape(str(fm.get('top_emotion', '')))}):</b> "
                    f"\"{html.escape(str(fm.get('text', '')))}\"",
                    body_style
                ))
                story.append(Spacer(1, 4))

        story.extend([
            Spacer(1, 14),
            HRFlowable(width="100%", thickness=1, color=colors.HexColor("#E2E8F0")),
            Spacer(1, 8),
            Paragraph(f"<b>Disclaimer:</b> {html.escape(str(report.get('disclaimer', '')))}", body_style),
            Paragraph(f"<b>Data Retention:</b> {html.escape(str(report.get('data_retention', '')))}", body_style),
        ])

        doc.build(story)
        buffer.seek(0)
        pdf_bytes = buffer.read()
        resp = make_response(pdf_bytes)
        resp.headers['Content-Type'] = 'application/pdf'
        resp.headers['Content-Disposition'] = f'attachment; filename="MindPulse_Screening_{session_id}.pdf"'
        resp.headers['Content-Length'] = str(len(pdf_bytes))
        return resp
    except Exception as e:
        return jsonify({"error": f"Failed to generate screening PDF: {str(e)}"}), 500


@bp.route('/session/<session_id>', methods=['DELETE', 'OPTIONS'])
def delete_session(session_id):
    """Allow users to delete their own screening session and its messages (Spec §10)."""
    if request.method == 'OPTIONS':
        return '', 204
    if not is_supabase_configured():
        return jsonify({"error": "Supabase is not configured."}), 503
    user_uid = (request.args.get('user_uid') or '').strip()
    if is_anonymous_uid(user_uid):
        return jsonify({"error": "user_uid is required"}), 400
    try:
        sb = get_supabase()
        owner = sb.table('chat_sessions').select('user_uid').eq('session_id', session_id).execute()
        if not owner.data:
            return jsonify({"error": "Session not found"}), 404
        if owner.data[0].get('user_uid') != user_uid:
            return jsonify({"error": "You can only delete your own sessions"}), 403
        sb.table('chat_messages').delete().eq('session_id', session_id).execute()
        sb.table('chat_sessions').delete().eq('session_id', session_id).execute()
        return jsonify({"status": "deleted", "session_id": session_id})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


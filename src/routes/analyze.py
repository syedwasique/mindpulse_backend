from __future__ import annotations

from flask import Blueprint, request, jsonify, send_file

bp = Blueprint('analyze', __name__, url_prefix='/analyze')

# Lazy import — inference.py imports torch at the top level, which may not
# be installed yet. We defer the import to request-time so Flask can still
# start and serve the frontend even when PyTorch is missing.
def _get_predict():
    try:
        from src.inference import predict
        return predict
    except ImportError as e:
        return None
    except Exception as e:
        return None


def _sub_emotions_for(result: dict, label: str) -> dict:
    """Tier-2 granular sub-emotions matching the FINAL (post-processed) primary label."""
    try:
        from src.sub_emotions import for_label
        return for_label(result, label)
    except Exception as e:
        print(f"Non-critical: sub-emotion lookup failed: {e}")
        return {"primary": label, "breakdown": {}, "dominant": None, "dominant_score": 0.0}


def _score_to_level(score: float) -> str:
    """Converts a 0-1 composite score into a Low/Medium/High label for the UI."""
    if score >= 0.60:
        return "High"
    elif score >= 0.30:
        return "Medium"
    return "Low"


def _emotion_to_sentiment(label: str, hap_score: float = 0.0) -> str:
    """Coarse sentiment bucket derived from the psychological-state prediction."""
    if label == "Happy/Positive" or hap_score >= 0.45:
        return "Positive"
    if label in ("Anxious/Stress", "Depressed/Sad", "Anger/Hostility"):
        return "Negative"
    return "Neutral"


def _compute_depression_score(scores: dict, lex: dict, flags: dict) -> float:
    """Multi-signal independent depression score (0-1).
    Combines: model class probability + NRC sadness/negative lexicon + keyword flags.
    """
    model_signal   = scores.get("Depressed/Sad", 0.0) * 0.40
    nrc_signal     = (lex.get("sadness", 0.0) * 0.6 + lex.get("negative", 0.0) * 0.2) * 0.25
    keyword_signal = 0.0
    if flags.get("has_ru_dep"):
        keyword_signal += 0.35
    if flags.get("has_negation_of_positive"):
        keyword_signal += 0.20
    if scores.get("Depressed/Sad", 0.0) > 0.35:
        keyword_signal += 0.15
    return min(0.95, model_signal + nrc_signal + keyword_signal)


def _compute_anxiety_score(scores: dict, lex: dict, flags: dict) -> float:
    """Multi-signal independent anxiety score (0-1).
    Combines: model class probability + NRC fear/anticipation + keyword flags.
    """
    model_signal   = scores.get("Anxious/Stress", 0.0) * 0.30
    nrc_signal     = (lex.get("fear", 0.0) * 0.9 + lex.get("anticipation", 0.0) * 0.3) * 0.30
    keyword_signal = 0.0
    if flags.get("has_explicit_anxiety"):
        keyword_signal += 0.45
    if flags.get("has_ru_anx"):
        keyword_signal += 0.25
    if flags.get("has_distress_term"):
        keyword_signal += 0.15
    return min(0.95, model_signal + nrc_signal + keyword_signal)


def _compute_stress_score(scores: dict, lex: dict, flags: dict) -> float:
    """Multi-signal independent stress/burnout score (0-1).
    Combines: model class probability + NRC negative + burnout keyword flags.
    """
    model_signal   = scores.get("Anxious/Stress", 0.0) * 0.30
    nrc_signal     = (lex.get("negative", 0.0) * 0.3 + lex.get("anger", 0.0) * 0.15) * 0.20
    keyword_signal = 0.0
    if flags.get("has_burnout_term"):
        keyword_signal += 0.60
    if flags.get("has_ru_anx"):
        keyword_signal += 0.20
    if flags.get("has_distress_term"):
        keyword_signal += 0.12
    return min(0.95, model_signal + nrc_signal + keyword_signal)


def _compute_anger_score(scores: dict, anger_score: float, lex: dict, flags: dict) -> float:
    """Multi-signal independent anger/hostility score (0-1)."""
    model_signal   = scores.get("Anger/Hostility", 0.0) * 0.50
    keyword_signal = anger_score * 0.30
    nrc_signal     = lex.get("anger", 0.0) * 0.20
    if flags.get("has_anger_term"):
        keyword_signal = max(keyword_signal, 0.40)
    return min(1.0, model_signal + keyword_signal + nrc_signal)


def _compute_happiness_score(scores: dict, lex: dict, flags: dict, text: str = "") -> float:
    """Multi-signal independent happiness/positivity score (0-1)."""
    import re
    from textblob import TextBlob

    # If the text explicitly negates a positive term (e.g. "not happy", "no joy", "never good"), happiness is 0
    has_negation_of_pos = flags.get("has_negation_of_positive", False) or bool(re.search(
        r'\b(not|never|n\'t|dont|don\'t|doesn\'t|doesnt|didn\'t|didnt|wasn\'t|wasnt|weren\'t|werent|haven\'t|havent|hasn\'t|hasnt|hadn\'t|hadnt|ain\'t|aint|hardly|barely|no|cannot|cant|can\'t|without|lack\s+of|no\s+longer|stopped)\s+(even\s+|really\s+|very\s+|quite\s+|at\s+all\s+|always\s+|ever\s+|actually\s+|truly\s+|personally\s+|currently\s+|lately\s+|recently\s+|today\s+)?(been\s+|being\s+|be\s+|seem\s+|seems\s+|seemed\s+|sound\s+|sounds\s+|sounded\s+|look\s+|looks\s+|looked\s+|feel\s+|feels\s+|feeling\s+|felt\s+|do\s+|does\s+|doing\s+|did\s+|get\s+|gets\s+|getting\s+|got\s+)?(like\s+|to\s+be\s+|up\s+to\s+)?(very\s+|really\s+|ever\s+|even\s+|at\s+all\s+|too\s+|that\s+|so\s+|much\s+|any\s+|completely\s+|fully\s+|100%\s+)?(happy|good|fine|okay|ok|alright|great|joy|joyful|pleased|cheerful|excited|well|peaceful|content|satisfied|better|best|hope|hopeful|smile|smiling|laugh|laughing|relief|relieved|peace|myself|normal|healthy|health|right|positive|positivity|safe|alive|energetic|motivated|rested|sane|thriving)\b',
        text, re.IGNORECASE
    ))

    if has_negation_of_pos:
        return 0.0

    # If the model or rules detected Depressed/Sad or distress, zero out happiness completely
    if (
        scores.get("Depressed/Sad", 0.0) >= 0.35
        or scores.get("Anxious/Stress", 0.0) >= 0.60
        or scores.get("Anger/Hostility", 0.0) >= 0.60
        or flags.get("has_explicit_depression", False)
        or flags.get("has_ru_dep", False)
        or flags.get("has_distress_term", False)
        or flags.get("has_burnout_term", False)
    ):
        return 0.0

    tb_pol = TextBlob(text).sentiment.polarity if text else 0.0
    if tb_pol < 0:
        return 0.0

    pos_words = bool(re.search(r'\b(achieved|proud|talented|goal|fitness|milestone|consistency|excited|amazing|happy|great|wonderful|joy|love|success|successful|awesome|good|best|fantastic|win|winning|congrats|cheerful|difference)\b', text, re.IGNORECASE))

    model_signal   = scores.get("Happy/Positive", 0.0) * 0.50
    nrc_signal     = (lex.get("joy", 0.0) * 0.7 + lex.get("positive", 0.0) * 0.5) * 0.35
    polarity_signal = max(0.0, tb_pol) * 0.60 if tb_pol > 0 else 0.0
    keyword_signal = 0.45 if pos_words else 0.0

    return min(1.0, model_signal + nrc_signal + polarity_signal + keyword_signal)


@bp.route('', methods=['POST', 'OPTIONS'])
def analyze_text():
    """Endpoint for hybrid text sentiment & psychological analysis."""
    if request.method == 'OPTIONS':
        return '', 204
    import re
    data = request.get_json() or {}
    text = data.get('text', '')
    if not text:
        return jsonify({"error": "No text provided"}), 400

    predict = _get_predict()
    if predict is None:
        return jsonify({
            "error": "ML model not available. Please ensure PyTorch and Transformers are installed, then restart the server."
        }), 503

    result = predict(text)
    if "error" in result:
        return jsonify(result), 400

    scores         = result["all_scores"]
    predicted_label = result["predicted_label"]
    confidence     = result["confidence"]
    lex            = result.get("lexicon_scores", {})
    flags          = result.get("keyword_flags", {})
    raw_anger      = result.get("anger_score", 0.0)

    # Each dimension is scored independently from multiple signals
    dep_score = _compute_depression_score(scores, lex, flags)
    anx_score = _compute_anxiety_score(scores, lex, flags)
    str_score = _compute_stress_score(scores, lex, flags)
    ang_score = _compute_anger_score(scores, raw_anger, lex, flags)
    hap_score = _compute_happiness_score(scores, lex, flags, text)

    psychological_states = {
        "depression": _score_to_level(dep_score),
        "anxiety":    _score_to_level(anx_score),
        "stress":     _score_to_level(str_score),
        "anger":      _score_to_level(ang_score),
        "happiness":  _score_to_level(hap_score),
    }

    # Guarantee alignment between the primary predicted emotion and the psychological assessment
    if confidence >= 0.50:
        if predicted_label == "Anger/Hostility":
            psychological_states["anger"] = "High"
        elif predicted_label == "Depressed/Sad":
            psychological_states["depression"] = "High"
        elif predicted_label == "Anxious/Stress":
            psychological_states["anxiety"] = "High"
            if psychological_states["stress"] == "Low":
                psychological_states["stress"] = "Medium"
        elif predicted_label == "Happy/Positive":
            psychological_states["happiness"] = "High"

    has_negation_of_pos = flags.get("has_negation_of_positive", False) or bool(re.search(
        r'\b(not|never|n\'t|dont|don\'t|doesn\'t|doesnt|didn\'t|didnt|wasn\'t|wasnt|weren\'t|werent|haven\'t|havent|hasn\'t|hasnt|hadn\'t|hadnt|ain\'t|aint|hardly|barely|no|cannot|cant|can\'t|without|lack\s+of|no\s+longer|stopped)\s+(even\s+|really\s+|very\s+|quite\s+|at\s+all\s+|always\s+|ever\s+|actually\s+|truly\s+|personally\s+|currently\s+|lately\s+|recently\s+|today\s+)?(been\s+|being\s+|be\s+|seem\s+|seems\s+|seemed\s+|sound\s+|sounds\s+|sounded\s+|look\s+|looks\s+|looked\s+|feel\s+|feels\s+|feeling\s+|felt\s+|do\s+|does\s+|doing\s+|did\s+|get\s+|gets\s+|getting\s+|got\s+)?(like\s+|to\s+be\s+|up\s+to\s+)?(very\s+|really\s+|ever\s+|even\s+|at\s+all\s+|too\s+|that\s+|so\s+|much\s+|any\s+|completely\s+|fully\s+|100%\s+)?(happy|good|fine|okay|ok|alright|great|joy|joyful|pleased|cheerful|excited|well|peaceful|content|satisfied|better|best|hope|hopeful|smile|smiling|laugh|laughing|relief|relieved|peace|myself|normal|healthy|health|right|positive|positivity|safe|alive|energetic|motivated|rested|sane|thriving)\b',
        text, re.IGNORECASE
    ))

    is_pragmatic_task = flags.get("has_pragmatic_task", False) or flags.get("has_uncertainty_anticipation", False)

    is_positive_post = (
        (predicted_label == "Happy/Positive" or hap_score >= 0.35)
        and not result.get("is_sarcastic", False)
        and not has_negation_of_pos
        and not is_pragmatic_task
        and predicted_label not in ("Depressed/Sad", "Anxious/Stress")
    )

    final_predicted_label = "Happy/Positive" if is_positive_post else predicted_label

    if is_pragmatic_task:
        sentiment_val = "Neutral"
        risk_level = "None"
        flagged = False
    elif is_positive_post:
        sentiment_val = "Positive"
        risk_level = "None"
        flagged = False
    else:
        sentiment_val = _emotion_to_sentiment(final_predicted_label, hap_score)
        max_dim_score = max(dep_score, anx_score, str_score, ang_score)
        is_concerning = final_predicted_label in ("Anxious/Stress", "Depressed/Sad") or max_dim_score >= 0.50
        flagged = is_concerning and (confidence >= 0.5 or max_dim_score >= 0.5)

        if not is_concerning:
            risk_level = "None"
        elif confidence >= 0.75 or max_dim_score >= 0.70:
            risk_level = "High"
        elif confidence >= 0.5 or max_dim_score >= 0.45:
            risk_level = "Medium"
        else:
            risk_level = "Low"

    response_data = {
        "text": text,
        "sentiment": sentiment_val,
        "sentiment_score": max(confidence, hap_score) if is_positive_post else confidence,
        "predicted_label": final_predicted_label,
        "all_scores": scores,
        "psychological_states": psychological_states,
        "flagged": flagged,
        "risk_level": risk_level,
        "is_sarcastic": result.get("is_sarcastic", False),
        "keyword_flags": flags,
    }
    sub = _sub_emotions_for(result, final_predicted_label)
    response_data["sub_emotions"] = sub
    response_data["dominant_sub_emotion"] = sub.get("dominant")

    # Persist analysis history to Supabase (non-critical if unconfigured)
    try:
        from src.supabase_client import get_supabase, is_supabase_configured
        from src.routes.chat import _ensure_user_exists, is_anonymous_uid
        user_uid = (data.get('user_uid') or '').strip()
        # save_history=false: re-opening a past entry must not create a duplicate.
        # Anonymous/shared "guest" uid: nothing is saved (it would be visible to nobody).
        should_save = data.get('save_history', True) is not False and not is_anonymous_uid(user_uid)
        if should_save and is_supabase_configured():
            sb = get_supabase()
            _ensure_user_exists(sb, user_uid)

            sb.table('analysis_history').insert({
                'user_uid': user_uid,
                'input_text': text,
                'predicted_label': response_data['predicted_label'],
                'confidence': response_data['sentiment_score'],
                'sentiment': response_data['sentiment'],
                'risk_level': response_data['risk_level'],
                'is_sarcastic': response_data['is_sarcastic'],
                'depression_level': response_data['psychological_states']['depression'],
                'anxiety_level': response_data['psychological_states']['anxiety'],
                'stress_level': response_data['psychological_states']['stress'],
                'all_scores': response_data['all_scores'],
                'keyword_flags': response_data.get('keyword_flags', {}),
            }).execute()

            sb.rpc('increment_analyses', {'uid': user_uid}).execute()
    except Exception as e:
        print(f"Non-critical: failed to save analysis to Supabase: {e}")

    return jsonify(response_data)


@bp.route('/pdf', methods=['POST', 'OPTIONS'])
def generate_pdf_endpoint():
    """Generates a downloadable PDF report for a given text or result payload."""
    if request.method == 'OPTIONS':
        return '', 204
    data = request.get_json() or {}
    
    # If full analysis result isn't passed, analyze the text first
    if "psychological_states" not in data or "all_scores" not in data:
        text = data.get("text", "")
        if not text:
            return jsonify({"error": "No text provided"}), 400
        
        predict = _get_predict()
        if predict is None:
            return jsonify({"error": "ML model not available"}), 503
        
        result = predict(text)
        if "error" in result:
            return jsonify(result), 400

        scores = result["all_scores"]
        predicted_label = result["predicted_label"]
        confidence = result["confidence"]
        lex = result.get("lexicon_scores", {})
        flags = result.get("keyword_flags", {})
        raw_anger = result.get("anger_score", 0.0)

        dep_score = _compute_depression_score(scores, lex, flags)
        anx_score = _compute_anxiety_score(scores, lex, flags)
        str_score = _compute_stress_score(scores, lex, flags)
        ang_score = _compute_anger_score(scores, raw_anger, lex, flags)
        hap_score = _compute_happiness_score(scores, lex, flags, text)

        psychological_states = {
            "depression": _score_to_level(dep_score),
            "anxiety":    _score_to_level(anx_score),
            "stress":     _score_to_level(str_score),
            "anger":      _score_to_level(ang_score),
            "happiness":  _score_to_level(hap_score),
        }

        has_negation_of_pos = flags.get("has_negation_of_positive", False)
        is_positive_post = (
            (predicted_label == "Happy/Positive" or hap_score >= 0.35)
            and not result.get("is_sarcastic", False)
            and not has_negation_of_pos
            and predicted_label not in ("Depressed/Sad", "Anxious/Stress")
        )

        final_predicted_label = "Happy/Positive" if is_positive_post else predicted_label

        if is_positive_post:
            risk_level = "None"
            flagged = False
        else:
            max_dim_score = max(dep_score, anx_score, str_score, ang_score)
            is_concerning = final_predicted_label in ("Anxious/Stress", "Depressed/Sad") or max_dim_score >= 0.50
            flagged = is_concerning and (confidence >= 0.5 or max_dim_score >= 0.5)

            if not is_concerning:
                risk_level = "None"
            elif confidence >= 0.75 or max_dim_score >= 0.70:
                risk_level = "High"
            elif confidence >= 0.5 or max_dim_score >= 0.45:
                risk_level = "Medium"
            else:
                risk_level = "Low"

        analysis_payload = {
            "text": text,
            "sentiment": _emotion_to_sentiment(final_predicted_label, hap_score),
            "sentiment_score": max(confidence, hap_score) if is_positive_post else confidence,
            "predicted_label": final_predicted_label,
            "all_scores": scores,
            "psychological_states": psychological_states,
            "flagged": flagged,
            "risk_level": risk_level,
            "is_sarcastic": result.get("is_sarcastic", False),
        }
        sub = _sub_emotions_for(result, final_predicted_label)
        analysis_payload["sub_emotions"] = sub
        analysis_payload["dominant_sub_emotion"] = sub.get("dominant")
    else:
        analysis_payload = data

    from src.pdf_generator import generate_pdf_report
    pdf_buffer = generate_pdf_report(analysis_payload)
    pdf_buffer.seek(0)

    from flask import make_response
    pdf_data = pdf_buffer.read()
    response = make_response(pdf_data)
    response.headers['Content-Type'] = 'application/pdf'
    response.headers['Content-Disposition'] = 'inline; filename="MindPulse_Analysis_Report.pdf"'
    response.headers['Content-Length'] = str(len(pdf_data))
    response.headers['Cache-Control'] = 'no-store'
    return response


# ── RAG Module Lazy Loader & Chatbot Endpoints ──────────────────────────────
_rag_instance = None

def _get_rag_instance():
    global _rag_instance
    if _rag_instance is None:
        try:
            from src.rag_module import MindPulseRAG
            _rag_instance = MindPulseRAG()
        except Exception as e:
            print(f"[RAG Init Warning]: Could not initialize RAG pipeline: {e}")
            return None
    return _rag_instance


@bp.route('/rag/status', methods=['GET', 'OPTIONS'])
def rag_status_endpoint():
    """Returns the operational status of the MindPulse RAG Clinical pipeline."""
    if request.method == 'OPTIONS':
        return '', 204
    rag = _get_rag_instance()
    if rag is None:
        return jsonify({
            "status": "unavailable",
            "error": "RAG module not initialized"
        }), 503
    return jsonify({
        "status": "operational",
        "details": rag.get_status()
    })


@bp.route('/chat', methods=['POST', 'OPTIONS'])
def rag_chat_endpoint():
    """
    RAG-powered interactive clinical coping advisor endpoint.
    Fuses user query, real-time diagnostic report context, and retrieved clinical CBT manuals.
    """
    if request.method == 'OPTIONS':
        return '', 204
    data = request.get_json() or {}
    user_message = data.get("message", "").strip()
    if not user_message:
        return jsonify({"error": "No message provided"}), 400

    report_context = data.get("report_context", None)
    history = data.get("history", None)

    rag = _get_rag_instance()
    if rag is None:
        return jsonify({
            "error": "RAG pipeline currently unavailable.",
            "response": "I am temporarily unable to connect to the clinical knowledge base. Please practice deep diaphragmatic breathing (4s in, 4s hold, 4s out) while the service reconnects."
        }), 503

    try:
        result = rag.chat(user_message=user_message, report_context=report_context, history=history)
        return jsonify({
            "success": True,
            "response": result.get("response", ""),
            "retrieved_sources": [],
            "safety_alert": result.get("safety_alert", False),
            "model_used": ""
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e),
            "response": "An error occurred during response generation. If you are experiencing distress, please reach out to local emergency services or 988."
        }), 500


def _parse_mindpulse_report_text(txt: str) -> dict:
    """Parses text extracted from a MindPulse PDF report or pasted summary into structured diagnostic context."""
    import re
    import json

    clean = txt.strip()
    # Check if pasted content is raw JSON
    if clean.startswith('{') and clean.endswith('}'):
        try:
            j = json.loads(clean)
            if "sentiment" in j or "predicted_label" in j or "psychological_states" in j:
                return {
                    "report_ref": j.get("report_ref", "MP-JSON"),
                    "text": j.get("text", "Pasted Assessment Report"),
                    "sentiment": j.get("sentiment", "Neutral"),
                    "sentiment_score": float(j.get("sentiment_score", 0.75)),
                    "predicted_label": j.get("predicted_label", "Neutral"),
                    "risk_level": j.get("risk_level", "None"),
                    "flagged": bool(j.get("flagged", False)),
                    "is_sarcastic": bool(j.get("is_sarcastic", False)),
                    "psychological_states": j.get("psychological_states", {
                        "depression": "Low", "anxiety": "Low", "stress": "Low", "anger": "Low", "happiness": "Low"
                    }),
                    "raw_text": clean
                }
        except Exception:
            pass

    # Extract Report Reference
    ref_m = re.search(r'Report Ref:\s*([A-Za-z0-9\-]+)', clean, re.IGNORECASE)
    report_ref = ref_m.group(1).strip() if ref_m else "MP-REPORT"

    # Extract Analyzed User Input
    input_m = re.search(r'(?:1\.\s*Analyzed User Input|User Input|Analyzed Input)[:\s\n]*["“\']?(.*?)(?:["”\']?\s*(?:2\.|Executive Summary|Overall Sentiment|\Z))', clean, re.DOTALL | re.IGNORECASE)
    analyzed_text = input_m.group(1).strip().strip('"').strip('”').strip('“').strip() if input_m else ""
    if not analyzed_text:
        q_m = re.search(r'"([^"\n]{12,})"', clean)
        if q_m:
            analyzed_text = q_m.group(1).strip()

    # Overall Sentiment
    sent_m = re.search(r'(?:Overall Sentiment|Sentiment)[:\s\n]+(Positive|Negative|Neutral)', clean, re.IGNORECASE)
    sentiment = sent_m.group(1).capitalize() if sent_m else "Negative"

    # Risk Level
    risk_m = re.search(r'(?:Risk Level|Risk)[:\s\n]+(High|Medium|Low|None)', clean, re.IGNORECASE)
    risk_level = risk_m.group(1).capitalize() if risk_m else ("High" if "HIGH RISK" in clean.upper() else "Medium")

    # Primary Model Class
    class_m = re.search(r'(?:Primary Model Class|Primary Class|Predicted Class)[:\s\n]+([^\n\r]+)', clean, re.IGNORECASE)
    predicted_label = class_m.group(1).strip() if class_m else "Anxious/Stress"

    # Confidence Score
    conf_m = re.search(r'(?:Confidence Score|Confidence)[:\s\n]+([\d\.]+)%?', clean, re.IGNORECASE)
    confidence = float(conf_m.group(1)) if conf_m else 85.0
    if confidence > 1.0:
        confidence = confidence / 100.0

    # Sarcasm Detected
    sarc_m = re.search(r'Sarcasm Detected[:\s\n]+(YES|NO)', clean, re.IGNORECASE)
    is_sarcastic = bool(sarc_m and sarc_m.group(1).upper() == "YES")

    # Flagged Status
    flagged = risk_level == "High" or bool(re.search(r'FLAGGED FOR REVIEW', clean, re.IGNORECASE))

    # Psychological Dimensions
    def find_level(patterns: list) -> str:
        for pat in patterns:
            m = re.search(pat, clean, re.IGNORECASE)
            if m:
                val = m.group(1).upper()
                if "HIGH" in val: return "High"
                if "MED" in val: return "Medium"
                if "LOW" in val: return "Low"
        return "Low"

    depression = find_level([
        r'Depression[^\n:]*[:\s\n]+(High|Medium|Low)',
        r'Depression & Mood Deficit\s*\n\s*(HIGH|MEDIUM|LOW)',
    ])
    anxiety = find_level([
        r'Anxiety[^\n:]*[:\s\n]+(High|Medium|Low)',
        r'Anxiety & Panic Indicators\s*\n\s*(HIGH|MEDIUM|LOW)',
    ])
    stress = find_level([
        r'Stress[^\n:]*[:\s\n]+(High|Medium|Low)',
        r'Stress & Burnout Level\s*\n\s*(HIGH|MEDIUM|LOW)',
    ])
    anger = find_level([
        r'Anger[^\n:]*[:\s\n]+(High|Medium|Low)',
        r'Anger & Hostility Signal\s*\n\s*(HIGH|MEDIUM|LOW)',
    ])
    happiness = find_level([
        r'Happiness[^\n:]*[:\s\n]+(High|Medium|Low)',
        r'Positivity & Emotional Wellness\s*\n\s*(HIGH|MEDIUM|LOW)',
    ])

    return {
        "report_ref": report_ref,
        "text": analyzed_text or clean[:200],
        "sentiment": sentiment,
        "sentiment_score": confidence,
        "predicted_label": predicted_label,
        "risk_level": risk_level,
        "flagged": flagged,
        "is_sarcastic": is_sarcastic,
        "psychological_states": {
            "depression": depression,
            "anxiety": anxiety,
            "stress": stress,
            "anger": anger,
            "happiness": happiness,
        },
        "raw_text": clean,
    }


@bp.route('/parse-report', methods=['POST', 'OPTIONS'])
def parse_report_endpoint():
    """Parses a MindPulse PDF report (uploaded file or pasted text) into structured diagnostic context."""
    if request.method == 'OPTIONS':
        return '', 204

    extracted_text = ""

    # 1. Check if a PDF file was uploaded via multipart/form-data
    if 'file' in request.files:
        uploaded_file = request.files['file']
        if uploaded_file.filename != '':
            try:
                import pypdf
                reader = pypdf.PdfReader(uploaded_file.stream)
                extracted_text = "\n".join([page.extract_text() or "" for page in reader.pages])
            except Exception as e:
                return jsonify({"error": f"Failed to extract text from PDF: {str(e)}"}), 400

    # 2. Check if text was pasted in JSON payload
    if not extracted_text:
        data = request.get_json(silent=True) or {}
        extracted_text = data.get("report_text", "").strip()

    if not extracted_text:
        return jsonify({"error": "No PDF file uploaded or report text pasted"}), 400

    parsed = _parse_mindpulse_report_text(extracted_text)
    return jsonify({
        "success": True,
        "report": parsed
    })




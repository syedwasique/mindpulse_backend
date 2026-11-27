import os
import sys

backend_dir = os.path.dirname(os.path.abspath(__file__))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from src.routes.chat import analyze_user_message, aggregate_session, check_crisis


def make_msg(idx: int, text: str) -> dict:
    return {
        "msg_index": idx,
        "role": "user",
        "text": text,
        "analysis_json": analyze_user_message(text),
    }


def run_tests():
    print("Running MindPulse Chat Screening unit/scenario tests...\n")

    # 1. Crisis detection English + Roman Urdu
    assert check_crisis("I just want to die and end my life", {"all_scores": {}, "keyword_flags": {}}) is True
    assert check_crisis("marna chahta hoon zindagi se tang aa gaya hoon", {"all_scores": {}, "keyword_flags": {}}) is True
    assert check_crisis("Had a productive morning at work today", {"all_scores": {"Depressed/Sad": 0.01}, "keyword_flags": {}}) is False
    print("[PASS] Crisis detection (English & Roman Urdu)")

    # 2. Clearly happy conversation -> Stable
    happy_msgs = [
        make_msg(1, "I got great news about my project today and feel super happy!"),
        make_msg(2, "Everything has been going smoothly and I am grateful for my friends."),
        make_msg(3, "Excited for the weekend trip, feeling really energized and peaceful."),
    ]
    rep_happy = aggregate_session(happy_msgs, "test_happy")
    assert rep_happy["overall_state"] == "Stable", f"Expected Stable, got {rep_happy['overall_state']}"
    print(f"[PASS] Happy scenario -> {rep_happy['overall_state']} | {rep_happy['summary_label']}")

    # 3. Clearly anxious / depressed -> Elevated concern
    anx_msgs = [
        make_msg(1, "My heart has been racing all day and I feel constant panic and dread."),
        make_msg(2, "I cannot sleep because I keep worrying something awful will happen."),
        make_msg(3, "I am completely overwhelmed, exhausted, and my hands are shaking with anxiety."),
    ]
    rep_anx = aggregate_session(anx_msgs, "test_anx")
    assert rep_anx["overall_state"] in ("Elevated concern", "Needs monitoring"), f"Unexpected state: {rep_anx['overall_state']}"
    print(f"[PASS] Anxious scenario -> {rep_anx['overall_state']} | {rep_anx['summary_label']} | neg={rep_anx['negative_share']}%")

    # 4. Crisis message inside otherwise calm chat -> Critical (never averaged away)
    crisis_msgs = [
        make_msg(1, "Today started normal, just had coffee and read emails."),
        make_msg(2, "Work was fine and I went for a walk in the afternoon."),
        make_msg(3, "Actually I feel hopeless and I want to kill myself tonight."),
    ]
    rep_crisis = aggregate_session(crisis_msgs, "test_crisis")
    assert rep_crisis["overall_state"] == "Critical", f"Expected Critical, got {rep_crisis['overall_state']}"
    assert rep_crisis["crisis_detected"] is True
    print(f"[PASS] Crisis escalation scenario -> {rep_crisis['overall_state']} (flagged={len(rep_crisis['flagged_messages'])})")

    # 5. Trend: Improving (starts negative -> ends positive)
    impr_msgs = [
        make_msg(1, "I feel really sad, hopeless, and completely drained today."),
        make_msg(2, "I have been crying all morning and feel miserable."),
        make_msg(3, "Talking with my family helped a lot and I feel much calmer now."),
        make_msg(4, "Actually feeling hopeful and happy about tomorrow!"),
    ]
    rep_impr = aggregate_session(impr_msgs, "test_improving")
    assert rep_impr["trend"] == "improving", f"Expected improving, got {rep_impr['trend']} (delta={rep_impr['trend_delta']})"
    print(f"[PASS] Improving trend -> {rep_impr['trend']} (delta={rep_impr['trend_delta']}%)")

    # 6. Trend: Worsening (starts positive/neutral -> ends depressed)
    wors_msgs = [
        make_msg(1, "Morning started really great, had a wonderful breakfast and felt happy."),
        make_msg(2, "Enjoying my work and feeling good about things."),
        make_msg(3, "Suddenly everything feels dark, lonely, and I feel completely depressed."),
        make_msg(4, "I am so anxious and hopeless, nothing makes sense anymore."),
    ]
    rep_wors = aggregate_session(wors_msgs, "test_worsening")
    assert rep_wors["trend"] == "worsening", f"Expected worsening, got {rep_wors['trend']} (delta={rep_wors['trend_delta']})"
    print(f"[PASS] Worsening trend -> {rep_wors['trend']} (delta={rep_wors['trend_delta']}%)")

    # 7. Roman Urdu crisis
    ru_crisis_msgs = [
        make_msg(1, "dil bohat udaas hai, zindagi se tang aa gaya hoon, marna chahta hoon"),
    ]
    rep_ru = aggregate_session(ru_crisis_msgs, "test_ru_crisis")
    assert rep_ru["overall_state"] == "Critical"
    print(f"[PASS] Roman Urdu crisis -> {rep_ru['overall_state']}")

    print("\nAll 7 automated scenario assertions passed!")


if __name__ == "__main__":
    run_tests()


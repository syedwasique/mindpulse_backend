"""=============================================================================
MindPulse Knowledge Base Expansion & Ingestion Script
=============================================================================
Generates 7 new authoritative clinical coping manuals using ReportLab:
1. DBT Distress Tolerance & TIPP Skills Manual
2. CBT-I Insomnia & Circadian Sleep Recovery Manual
3. Trauma-Informed Grounding, Dissociation & Flashback Protocol
4. Social Anxiety, Public Dread & Interpersonal Confidence Manual
5. Health Anxiety & Somatosensory Amplification Protocol
6. Grief, Bereavement & Meaning Reconstruction Guide
7. Obsessive Intrusive Thoughts & Cognitive Defusion Guide (ACT/ERP)

Saves the PDFs to disk and ingests each semantic chunk into Pinecone via Google Gemini embeddings!
=============================================================================
"""

import os
import sys
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, HRFlowable, KeepTogether

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from rag_module import MindPulseRAG

MANUALS_DATA = [
    {
        "filename": "DBT_Distress_Tolerance_and_TIPP_Skills_Manual.pdf",
        "category": "DBT Crisis Intervention",
        "title": "MindPulse Clinical Manual: Dialectical Behavior Therapy (DBT) Distress Tolerance & Crisis Survival",
        "subtitle": "Standardized Clinical Crisis Survival Protocols (Marsha Linehan Model)",
        "sections": [
            {
                "heading": "1. The Neurobiology of Extreme Emotional Arousal & The Wise Mind",
                "paragraphs": [
                    "When emotional distress exceeds an individual's window of tolerance, the amygdala and autonomic nervous system initiate an acute emergency alarm response. Prefrontal cortical processing becomes inhibited, severely impairing logical problem-solving, cognitive flexibility, and impulse control. In Dialectical Behavior Therapy (DBT), patients frequently oscillate between 'Emotion Mind' (where thoughts and actions are driven entirely by intense feelings, urges, and mood-dependent behaviors) and 'Reasonable Mind' (cold, intellectualized logic that ignores emotional reality).",
                    "The therapeutic objective during acute crisis is entering 'Wise Mind'—the integration of reason and emotion. When arousal is exceptionally high (e.g., subjective units of distress SUDS 70-100/100), cognitive interventions like cognitive restructuring fail because the neurobiological hardware for complex reasoning is offline. In such states, somatic, physical-chemistry crisis survival interventions must precede any psychological dialogue."
                ]
            },
            {
                "heading": "2. The STOP Crisis De-escalation Protocol",
                "paragraphs": [
                    "The STOP skill is an immediate crisis barrier designed to prevent impulsive, destructive, or relationship-damaging behaviors when intense emotion urges arise:",
                    "• S — STOP: Do not react. Freeze. Do not say a word, send a text, or take a step. Your emotional urges want you to react impulsively; freezing keeps you in conscious control of your body.",
                    "• T — TAKE A STEP BACK: Physically step away from the trigger, room, person, or screen. Take a slow, deliberate diaphragmatic breath. Unclench your hands, jaw, and shoulders to break the somatic motor feedback loop of anger or panic.",
                    "• O — OBSERVE: Gather objective facts non-judgmentally. Notice what is occurring internally (sensations, racing thoughts, muscle tension) and externally (what is actually happening in the room versus the catastrophic story your mind is telling).",
                    "• P — PROCEED MINDFULLY: Ask your Wise Mind: 'Will acting on this urge make the situation better or worse? What action aligns with my long-term goals and self-respect?' Act with conscious intentionality."
                ]
            },
            {
                "heading": "3. The TIPP Skills (Rapid Body Chemistry Recalibration)",
                "paragraphs": [
                    "When emotional distress is extreme and cognitive skills cannot take hold, TIPP skills physically alter body chemistry and activate the parasympathetic nervous system within 30 to 90 seconds:",
                    "• T — TEMPERATURE (Cold Water Face Immersion): Leaning forward and placing the face into a bowl of cold water (10-15°C / 50-60°F) or applying a cold gel pack over the eyes and upper cheeks while holding the breath for 15-30 seconds. This triggers the evolutionary mammalian diving reflex, producing rapid vagal nerve activation, slowing heart rate by 15-25 beats per minute, and shifting blood flow away from extremities toward vital organs. Note: individuals with cardiovascular conditions should use cool water without breath holding.",
                    "• I — INTENSE AEROBIC EXERCISE: Engaging in brief, vigorous physical exertion (jumping jacks, rapid stair climbing, high-knees, stationary cycling) for 5 to 10 minutes. This provides an outlet for the massive surge of circulating adrenaline and cortisol mobilized by the sympathetic nervous system, accelerating the biological resolution of the fight-or-flight cycle.",
                    "• P — PACED DIAPHRAGMATIC BREATHING: Breathing deeply from the abdomen at an intentional cadence of roughly 5 to 6 breaths per minute. Inhaling smoothly through the nose for 4 seconds, and exhaling slowly and steadily through pursed lips for 7 seconds. The prolonged exhalation mechanically stimulates the vagus nerve, releasing acetylcholine to decelerate cardiac rhythm and signal systemic safety.",
                    "• P — PAIRED MUSCLE RELAXATION: Inhaling deeply while deliberately tensing a muscle group (e.g., fists, shoulders, calves) for 5 seconds without straining, noticing the sensation of tension. Then exhaling completely while releasing the tension entirely, silently repeating the cue word 'Relax' in the mind to anchor visceral physical relief."
                ]
            },
            {
                "heading": "4. Distress Tolerance & Radical Acceptance Protocols",
                "paragraphs": [
                    "The ACCEPTS framework provides healthy cognitive and behavioral distraction when a painful situation cannot be immediately resolved: Activities (engaging in hobbies or cleaning), Contributing (helping someone else), Comparisons (perspective taking), Emotions (opposite emotional media), Pushing away (mentally boxing the problem until tomorrow), Thoughts (counting backwards by 7s), and Sensations (holding an ice cube or tasting a sour lemon).",
                    "Radical Acceptance is the profound clinical stance of acknowledging reality exactly as it is without fighting, denying, or catastrophizing. Pain is an inevitable part of human existence; suffering is pain multiplied by non-acceptance. Radical Acceptance does not mean approving of, agreeing with, or resigning to harmful behavior; it means accepting facts so you can choose wise, effective action rather than exhausting emotional energy protesting what already exists."
                ]
            }
        ]
    },
    {
        "filename": "CBT_Insomnia_and_Circadian_Sleep_Recovery_Manual.pdf",
        "category": "CBT-I Insomnia Protocol",
        "title": "MindPulse Clinical Manual: Cognitive Behavioral Therapy for Insomnia (CBT-I) & Sleep Consolidation",
        "subtitle": "Evidence-Based Protocols for Chronic Insomnia & Circadian Rhythm Entrainment",
        "sections": [
            {
                "heading": "1. The Spielman 3P Etiological Model of Chronic Insomnia",
                "paragraphs": [
                    "Cognitive Behavioral Therapy for Insomnia (CBT-I) is the first-line, gold-standard clinical intervention for chronic sleep disturbances. The disorder is understood through the 3P Model: (1) Predisposing traits (genetic tendencies toward physiological hyperarousal, perfectionism, or worry); (2) Precipitating events (acute life stressors, illness, or bereavement that initially trigger sleepless nights); and (3) Perpetuating factors (maladaptive behavioral and cognitive compensatory habits).",
                    "Perpetuating factors are the true drivers that sustain chronic insomnia after the initial trigger resolves. Common perpetuating behaviors include spending excessive time in bed trying to force sleep, daytime napping, shifting bedtimes, consuming caffeine late in the day, and conditioned anxiety where the bed itself becomes a stimulus for frustration and hypervigilance."
                ]
            },
            {
                "heading": "2. Stimulus Control Therapy (Reconditioning the Sleep Environment)",
                "paragraphs": [
                    "Stimulus Control Therapy aims to break the conditioned association between the bed and wakefulness/frustration, re-establishing the bedroom as a conditioned stimulus for rapid sleep onset:",
                    "• Rule 1: Lie down to sleep only when genuinely drowsy-sleepy (heavy eyelids, nodding off), not merely physically exhausted or fatigued.",
                    "• Rule 2: Use the bed and bedroom exclusively for sleep and intimacy. Strictly prohibit reading, smartphone scrolling, television, laptop work, eating, and stressful rumination in bed.",
                    "• Rule 3: The 20-Minute Rule: If unable to fall asleep or return to sleep within approximately 15 to 20 minutes (do not watch the clock; estimate subjectively), immediately get out of bed. Relocate to another dimly lit, quiet room. Engage in a low-stimulation activity (reading non-exciting paper books, listening to soft music). Return to bed only when heavy drowsiness returns. Repeat as often as necessary throughout the night.",
                    "• Rule 4: Maintain a non-negotiable, fixed wake-up time 7 days a week, regardless of how few hours of sleep were obtained the previous night.",
                    "• Rule 5: Completely eliminate daytime naps. Daytime napping drains homeostatic sleep drive (Process S), guaranteeing fragmentation and delayed onset during the subsequent night."
                ]
            },
            {
                "heading": "3. Sleep Restriction Therapy (SRT) & Efficiency Titration",
                "paragraphs": [
                    "Sleep Restriction Therapy consolidates broken, shallow sleep into a continuous, deep block by temporarily restricting Time in Bed (TIB) to match actual Total Sleep Time (TST).",
                    "• Calculating Sleep Efficiency (SE): SE = (Total Sleep Time / Total Time in Bed) * 100.",
                    "• Setting the Initial Sleep Window: Average TST across a 2-week sleep diary becomes the prescribed initial TIB window (with a strict clinical minimum floor of 5.0 hours). Working backward from the fixed morning wake time determines the prescribed bedtime.",
                    "• Weekly Titration Guidelines: If weekly average SE >= 90%, advance bedtime by 15-30 minutes to increase sleep opportunity. If SE is between 85% and 89%, maintain the current window. If SE < 85%, restrict bedtime by 15 minutes to rebuild sleep pressure."
                ]
            },
            {
                "heading": "4. Bedtime Cognitive Wind-Down & Constructive Worry Journaling",
                "paragraphs": [
                    "Bedtime racing thoughts reflect delayed cognitive processing. Patients should schedule a formal 15-minute 'Constructive Worry Session' in the early evening (at least 2 hours before bed). In a notebook, create two columns: 'Current Concern' and 'Concrete Next Step / Action Plan'. When worrying occurs in bed, remind the mind: 'I have already recorded and addressed this concern; it will be picked up at my scheduled worry time tomorrow.'",
                    "Paradoxical Intention: For performance anxiety around sleep ('I must fall asleep now or tomorrow is ruined'), instruct the patient to gently lie still with eyes softly open in a dark room, letting go of the demand to sleep. Removing the effort to sleep extinguishes the autonomic arousal spike that prevents it."
                ]
            }
        ]
    },
    {
        "filename": "Trauma_Informed_Grounding_and_Flashback_Protocol.pdf",
        "category": "Trauma & Grounding",
        "title": "MindPulse Clinical Manual: Trauma-Informed Grounding, Dissociation & Flashback Recovery",
        "subtitle": "Neurobiological Regulation, Dual Awareness & Sensory Anchoring Guidelines",
        "sections": [
            {
                "heading": "1. Neurobiology of Trauma & The Window of Tolerance",
                "paragraphs": [
                    "Dr. Dan Siegel's 'Window of Tolerance' defines the optimal neurological state where an individual can process, integrate, and respond to emotional experiences effectively. Psychological trauma narrows this window, causing minor environmental triggers to thrust the nervous system into extreme regulatory disruption:",
                    "• Hyperarousal (Above the Window): Sympathetic fight-or-flight overdrive characterized by racing thoughts, tachycardia, acute panic, irritability, hypervigilance, emotional flashbacks, and somatic tension.",
                    "• The Optimal Window: Ventral vagal engagement, social connection, reflective thinking, emotional integration, and somatic presence.",
                    "• Hypoarousal (Below the Window): Dorsal vagal freeze-and-collapse state characterized by emotional numbness, dissociation, depersonalization (feeling detached from one's own body or mind), derealization (feeling the world is artificial or dreamlike), and severe lethargy."
                ]
            },
            {
                "heading": "2. The Flashback Recovery Protocol & Dual Awareness",
                "paragraphs": [
                    "During an emotional or sensory flashback, traumatic memory networks fire without explicit contextual markers, leading the amygdala to believe that the past traumatic event is occurring in the immediate physical present. The core clinical counter-measure is Dual Awareness—the capacity to maintain conscious contact with present physical safety while experiencing traumatic emotional echoes:",
                    "• Step 1: Cognitive Temporal Grounding Script: Say aloud or internally: 'I am experiencing an emotional flashback. The danger belongs to the past. Right now, in this moment, the year is [Current Year]. I am located at [Current Location], and I am physically safe.'",
                    "• Step 2: The Orienting Reflex: Slowly turn your head to scan the room 180 degrees. Visually identify solid boundaries—four corners of the walls, windows, closed doors, and floor. This visual confirmation directly signals the survival centers of the brainstem that no physical predators or threats are present.",
                    "• Step 3: Tactile Present Anchoring: Firmly press both feet flat into the floor. Feel the firmness of the earth supporting your weight. Rest hands on your thighs and press down with steady pressure. Describe the physical textures aloud."
                ]
            },
            {
                "heading": "3. Somatosensory Grounding for Dissociation & Derealization",
                "paragraphs": [
                    "When dissociation or derealization occurs, cognitive conversation is ineffective. Intense, present-moment sensory input re-anchors parietal and somatosensory cortex activity:",
                    "• The 5-4-3-2-1 Sensory Scan: Look around and name 5 distinct physical colors or objects; touch 4 distinct textures (smooth glass, coarse fabric, cool metal, skin); listen for 3 discrete background sounds; detect 2 scents; identify 1 taste.",
                    "• Temperature & Proprioceptive Shocks: Splash cold water on the face; hold an ice cube firmly in the palm until discomfort is felt; suck on an intensely sour lozenge or mint. Strong sensory inputs override dissociative numbing.",
                    "• Vagus Nerve Stimulation: Perform the 'Physiological Sigh'—two quick, sharp inhales through the nose followed by an extended, slow, audible exhale through open lips. Repeat 3 times to trigger immediate parasympathetic braking."
                ]
            }
        ]
    },
    {
        "filename": "Social_Anxiety_and_Interpersonal_Confidence_Manual.pdf",
        "category": "Social Anxiety CBT",
        "title": "MindPulse Clinical Manual: Social Anxiety Disorder, Public Dread & Post-Event Processing",
        "subtitle": "Cognitive Behavioral Interventions for Social Evaluation Fear (Clark & Wells Model)",
        "sections": [
            {
                "heading": "1. The Clark & Wells Cognitive Model of Social Anxiety",
                "paragraphs": [
                    "Social Anxiety Disorder is maintained by a vicious cognitive feedback loop. Prior to entering a social or performance situation, individuals engage in catastrophic anticipatory processing ('I will stumble, blush, look awkward, and everyone will despise me'). Upon entering the situation, attention shifts dramatically inward in what is known as Self-Focused Attention.",
                    "The socially anxious individual uses internal somatic cues (e.g., feeling warm in the face, trembling hands, accelerated heart rate) as factual evidence of how they appear to observers ('I feel tense and awkward, therefore everyone can see I am an incompetent mess'). This distorted internal observer perspective prevents realistic perception of benign external reality."
                ]
            },
            {
                "heading": "2. Elimination of Safety Behaviors",
                "paragraphs": [
                    "Safety behaviors are subtle covert or overt actions individuals use to prevent feared social catastrophe, but which paradoxically perpetuate social dread:",
                    "• Common Safety Behaviors: Holding a glass tightly to prevent hand tremors from being noticed, avoiding eye contact, rehearsing sentences mentally before speaking, wearing excessive makeup or layers to conceal blushing/sweating, staying silent to avoid making mistakes.",
                    "• Why Safety Behaviors Harm: When the feared social disaster does not occur, the individual attributes safety to the behavior ('I survived only because I kept quiet') rather than learning that social situations are fundamentally safe and tolerable. In therapy, patients must systematically drop these safety behaviors during behavioral experiments."
                ]
            },
            {
                "heading": "3. External Attention Retraining & Exposure Experiments",
                "paragraphs": [
                    "Attention Retraining shifts perception from inward bodily monitoring to outward task engagement. In conversations, patients are trained to focus 90% of their attention on the other person's ideas, facial expressions, tone of voice, and the surrounding room. Observing the audience reveals that people are generally focused on themselves, not hyper-analyzing the patient.",
                    "Graded Behavioral Experiments: Designing structured social challenges where patients intentionally make minor social errors (e.g., dropping a pen, pausing for 5 seconds before answering, asking for directions to an obvious location) to directly test the core fear: 'If I am imperfect, I will be rejected.' Patients invariably discover that minor flaws go unnoticed or elicit supportive, neutral reactions."
                ]
            },
            {
                "heading": "4. Managing Post-Event Rumination ('The Post-Mortem Review')",
                "paragraphs": [
                    "After social interactions, anxious individuals engage in hours or days of agonizing retrospective analysis, replaying perceived mistakes through their distorted internal emotional memory. Protocol for Halting the Post-Mortem:",
                    "• 1. Impose a strict 5-minute cap on reviewing any social event.",
                    "• 2. Apply the 'Dual Standard Rule': 'Would I judge a friend as harshly for this exact behavior as I am judging myself?'",
                    "• 3. Redirect mental focus into an absorbing physical or intellectual activity immediately after the 5-minute window expires."
                ]
            }
        ]
    },
    {
        "filename": "Health_Anxiety_and_Hypochondriasis_Protocol.pdf",
        "category": "Health Anxiety Protocol",
        "title": "MindPulse Clinical Manual: Health Anxiety, Somatosensory Amplification & Illness Dread",
        "subtitle": "Cognitive Reattribution & De-escalation Protocols (Salkovskis & Warwick Model)",
        "sections": [
            {
                "heading": "1. The Cognitive Model of Health Anxiety (Illness Anxiety Disorder)",
                "paragraphs": [
                    "Health anxiety is characterized by the persistent catastrophic misinterpretation of normal, benign bodily sensations as definitive indicators of lethal or catastrophic medical diseases (e.g., mistaking a muscle twitch for ALS, a tension headache for a brain tumor, or a transient skipped heartbeat for fatal cardiac arrest).",
                    "This cognitive misinterpretation triggers acute autonomic fight-or-flight arousal, which generates additional somatic symptoms (sweating, lightheadedness, gastrointestinal churn, palpitations). The individual takes these stress-induced symptoms as further 'proof' of medical illness, spiraling into acute panic."
                ]
            },
            {
                "heading": "2. Somatosensory Amplification & The Reassurance-Seeking Cycle",
                "paragraphs": [
                    "When attention is hyper-focused on a specific body part (e.g., continuous heart rate monitoring, lymph node palpation, pupil checking), the brain's sensory threshold lowers dramatically. Normal biological background noise is amplified into acute discomfort—a phenomenon known as Somatosensory Amplification.",
                    "Reassurance Seeking & Cyberchondria: Compulsive searching on medical websites, seeking repetitive reassurance from family members, or demanding repeated medical tests provides brief temporary relief followed by an immediate rebound of heightened doubt and hypervigilance. Reassurance acts as an addictive behavioral loop that maintains illness dread."
                ]
            },
            {
                "heading": "3. The 48-Hour Deferral Rule & Checking Elimination",
                "paragraphs": [
                    "• The 48-Hour Deferral Rule: For non-emergency symptoms (e.g., minor twitches, vague aches, digestive changes), the patient commits to a mandatory 48-hour waiting period before scheduling appointments or researching symptoms. During these 48 hours, the patient applies somatic calming. Over 90% of benign anxiety-generated sensations spontaneously dissipate once hypervigilant focus ceases.",
                    "• Elimination of Body Checking: Patients establish strict behavioral limits: zero online symptom searching, zero pulse/oxygen checks on wearable devices, and limiting physical mirror checking to once per day for routine hygiene.",
                    "• Biological Reframing Mantra: 'The human body is a noisy biological system, not a silent digital machine. Transient aches, twitches, and variations are normal physiology, not pathology.'"
                ]
            }
        ]
    },
    {
        "filename": "Grief_Bereavement_and_Loss_Compassionate_Guide.pdf",
        "category": "Grief & Bereavement",
        "title": "MindPulse Clinical Manual: Grief, Bereavement, and Meaning Reconstruction",
        "subtitle": "Clinical Protocols for Acute Grief, Loss Processing & Mindful Self-Compassion",
        "sections": [
            {
                "heading": "1. The Dual-Process Model of Coping with Bereavement (Stroebe & Schut)",
                "paragraphs": [
                    "Modern grief psychology rejects rigid linear 'stages' of grief. Instead, healthy bereavement is described by Stroebe and Schut's Dual-Process Model, which emphasizes a dynamic, flexible oscillation between two complementary orientations:",
                    "• Loss-Oriented Coping: Direct confrontation with the loss—experiencing sadness, yearning, crying, examining memories, and feeling the profound pain of absence.",
                    "• Restoration-Oriented Coping: Attending to the practical realities of life after loss—learning new daily routines, mastering new tasks, engaging in social activities, and re-establishing personal identity.",
                    "Adaptive grieving requires permission to oscillate naturally. Taking a break from grief to laugh or focus on work is not a betrayal of the deceased; it is a vital biological necessity for emotional survival and long-term psychological resilience."
                ]
            },
            {
                "heading": "2. Navigating Waves of Acute Grief & Pangs",
                "paragraphs": [
                    "Acute grief arrives in unexpected 'waves' or pangs, often triggered by a song, a smell, an anniversary, or a sudden memory. Attempting to suppress or outrun these waves causes prolonged complicated mourning.",
                    "• The Surfboard Metaphor: When an acute wave hits, do not struggle or fight the current. Drop physical resistance: relax shoulders, breathe slowly, and allow the wave of sorrow to wash over you. Intense grief waves typically peak within 3 to 7 minutes before naturally receding.",
                    "• Somatic Anchoring During Waves: Place a warm hand over the heart or upper chest, feeling the comforting warmth and physical pressure. Speak inward with gentle self-compassion: 'This hurts deeply. Grief is the natural price of having loved. I can hold this pain with kindness.'"
                ]
            },
            {
                "heading": "3. Mindful Self-Compassion in Bereavement (Kristin Neff Model)",
                "paragraphs": [
                    "Grieving individuals frequently inflict secondary suffering upon themselves through self-blame, guilt ('I should have done more'), or impatience with their own pace of recovery. Mindful Self-Compassion provides three core pillars:",
                    "• 1. Self-Kindness vs Self-Judgment: Treating oneself with the same gentle patience and warmth one would extend to a beloved grieving friend.",
                    "• 2. Common Humanity: Recognizing that loss, grief, and heartbreak are universal dimensions of the shared human condition, rather than a sign of personal failing.",
                    "• 3. Mindfulness: Holding painful emotions in balanced awareness without either exaggerating them into despair or suppressing them through emotional avoidance."
                ]
            }
        ]
    },
    {
        "filename": "Obsessive_Intrusive_Thoughts_and_Defusion_Guide.pdf",
        "category": "ACT & ERP Protocol",
        "title": "MindPulse Clinical Manual: Obsessive Thoughts, Rumination & Cognitive Defusion",
        "subtitle": "Acceptance and Commitment Therapy (ACT) & Exposure Principles for Intrusive Thoughts",
        "sections": [
            {
                "heading": "1. The Universality & Meaninglessness of Intrusive Thoughts",
                "paragraphs": [
                    "Clinical research consistently demonstrates that over 90% of the general population experiences sudden, unwanted intrusive thoughts with violent, sexual, blasphemous, or catastrophic themes. The critical difference between non-anxious individuals and those with Obsessive-Compulsive Disorder or severe anxiety is not the presence of the thoughts, but the meaning attributed to them.",
                    "Individuals with obsessive dread engage in 'Thought-Action Fusion'—falsely believing that having an intrusive thought makes it more likely to occur, or that having the thought reflects their secret moral character. In truth, intrusive thoughts are random cognitive noise produced by an overactive threat-detection system; having an upsetting thought actually demonstrates that the brain finds the scenario morally repugnant."
                ]
            },
            {
                "heading": "2. Cognitive Defusion Techniques (Acceptance & Commitment Therapy)",
                "paragraphs": [
                    "Cognitive Fusion occurs when a person is entangled in their thoughts, treating mental words as absolute literal truths. Cognitive Defusion creates psychological distance between the observer and the thought:",
                    "• Step-Back Phrasing: Change 'I am going to lose control' to 'I am having the thought that I might lose control.' Then change it to: 'I notice that my mind is generating a thought about losing control.' This shifts identity from the thought to the awareness watching the thought.",
                    "• The Leaves on a Stream Visualization: Imagine sitting beside a gently flowing woodland stream with autumn leaves floating past on the surface. When an intrusive thought arises, place the thought or mental image onto a leaf, and watch it float downstream without trying to push it faster or block it.",
                    "• The Mental Radio Metaphor: Treat intrusive thoughts like a talk-radio station playing in the corner of a room. You do not have to argue with the radio host, agree with them, or smash the radio; you simply allow the background noise to play while you continue walking your dog, washing dishes, or working."
                ]
            },
            {
                "heading": "3. Exposure and Response Prevention (ERP) Principles",
                "paragraphs": [
                    "Attempts to suppress, neutralize, or debate intrusive thoughts act as an ironic cognitive process (Wegner's White Bear phenomenon)—the harder one tries not to think of something, the more hyper-accessible it becomes in memory.",
                    "• Response Prevention: When an intrusive thought occurs, eliminate all neutralizing compulsions (mental checking, asking for reassurance, replaying past events, superstitious rituals). Sit with the physiological discomfort without performing the ritual.",
                    "• Leaning into Uncertainty: Replace catastrophic debate with non-engagement mantras: 'Maybe my fear will happen, maybe it won't. I choose to live in uncertainty and focus on what matters to me right now.'"
                ]
            }
        ]
    }
]


def generate_pdf_manual(manual_dict: dict, output_path: str):
    """Generates a professional clinical manual PDF using ReportLab Platypus."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    doc = SimpleDocTemplate(
        output_path,
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=17,
        leading=21,
        textColor=colors.HexColor('#0f172a'),
        spaceAfter=6
    )

    subtitle_style = ParagraphStyle(
        'DocSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=10,
        leading=13,
        textColor=colors.HexColor('#0284c7'),
        spaceAfter=14
    )

    heading_style = ParagraphStyle(
        'SectionHeading',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=12,
        leading=16,
        textColor=colors.HexColor('#1e293b'),
        spaceBefore=12,
        spaceAfter=6
    )

    body_style = ParagraphStyle(
        'BodyDark',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=14,
        textColor=colors.HexColor('#334155'),
        spaceAfter=8
    )

    footer_style = ParagraphStyle(
        'FooterNote',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=8,
        leading=10,
        textColor=colors.HexColor('#94a3b8'),
        spaceBefore=16
    )

    story = []

    # Title & Subtitle
    story.append(Paragraph(manual_dict["title"], title_style))
    story.append(Paragraph(manual_dict["subtitle"], subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor('#38bdf8'), spaceAfter=14))

    # Sections
    for sec in manual_dict["sections"]:
        story.append(Paragraph(sec["heading"], heading_style))
        for p in sec["paragraphs"]:
            story.append(Paragraph(p, body_style))
        story.append(Spacer(1, 4))

    # Disclaimer Footer
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor('#cbd5e1'), spaceBefore=14, spaceAfter=8))
    story.append(Paragraph(
        "MindPulse Clinical RAG Knowledge Base • Evidence-based psychological reference manual. For educational and coping guidance purposes only; not a substitute for formal psychiatric evaluation or emergency intervention.",
        footer_style
    ))

    doc.build(story)
    print(f"  ✓ Created PDF: {os.path.basename(output_path)} ({os.path.getsize(output_path):,} bytes)")


def main():
    print("=" * 70)
    print("🧠 MindPulse Knowledge Base Expansion & Ingestion")
    print("=" * 70)

    # 1. Target directories
    bundle_pdf_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "mindpulse_rag_bundle", "pdfs"))
    backend_pdf_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "pdfs"))
    os.makedirs(bundle_pdf_dir, exist_ok=True)
    os.makedirs(backend_pdf_dir, exist_ok=True)

    print(f"\n[1] Generating 7 Comprehensive Clinical Manuals...")
    generated_bundle_paths = []
    for manual in MANUALS_DATA:
        b_path = os.path.join(bundle_pdf_dir, manual["filename"])
        generate_pdf_manual(manual, b_path)
        generated_bundle_paths.append((b_path, manual["category"]))

        # Also copy to backend/pdfs
        k_path = os.path.join(backend_pdf_dir, manual["filename"])
        generate_pdf_manual(manual, k_path)

    # 2. Ingest into Pinecone
    print(f"\n[2] Connecting to Pinecone & Gemini to Ingest New Manuals...")
    rag = MindPulseRAG()
    status = rag.get_status()
    print(f"  Pinecone Connected: {status['pinecone_connected']} (Index: {status['pinecone_index']})")
    print(f"  Initial Total Vectors in Pinecone: {status['vector_count']}")
    print(f"  Gemini Embeddings Connected: {status['gemini_connected']}")

    total_new_chunks = 0
    for pdf_path, category in generated_bundle_paths:
        fname = os.path.basename(pdf_path)
        print(f"\nIngesting: {fname} (Category: {category})...")
        res = rag.ingest_pdf(pdf_path, namespace="knowledge_base", category=category)
        if res.get("success"):
            chunks_in = res.get("chunks_embedded", 0)
            total_new_chunks += chunks_in
            print(f"  -> Successfully embedded and upserted {chunks_in} semantic chunks!")
        else:
            print(f"  -> Ingestion error: {res.get('error')}")

    # 3. Final Verification
    print("\n" + "=" * 70)
    final_status = rag.get_status()
    print(f"🎉 Knowledge Base Ingestion Complete!")
    print(f"  Total New Chunks Upserted : {total_new_chunks}")
    print(f"  New Pinecone Vector Count : {final_status['vector_count']}")
    print("=" * 70)

    # 4. Clinical Query Verification Tests
    print("\n[3] Testing Clinical Semantic Retrieval on Expanded Domains:")
    test_queries = [
        "I can't fall asleep, my mind won't shut off and I've been tossing in bed for 2 hours",
        "I am having a flashback and feel completely detached and numb from my body",
        "I feel an uncontrollable rage and intense urge to scream or act destructively",
        "I keep compulsively checking my pulse and googling heart attack symptoms",
        "I lost someone close to me and the grief comes in unbearable waves",
        "I have sudden bizarre intrusive violent thoughts and feel terrified of what they mean"
    ]

    for q in test_queries:
        print(f"\nQuery: \"{q}\"")
        matches = rag.query_similar(q, top_k=2)
        if matches:
            for idx, m in enumerate(matches, 1):
                print(f"  Match #{idx} [{m.get('score', 0):.1%}] {m.get('source')} (p.{m.get('page')}) [{m.get('category')}]:")
                print(f"    \"{m.get('text', '')[:120]}...\"")
        else:
            print("  No matches returned.")


if __name__ == "__main__":
    main()


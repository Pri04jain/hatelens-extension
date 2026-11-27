"""
LAYER 3: Classification
Three-layer approach:
  - Layer 3A: Keyword principles (instant, any language, priority gate)
  - Layer 3B: toxic-bert (English toxicity, local, no network)
  - Layer 3C: Groq fine-grained (14,400 free requests/day)
"""

import json
import re
from groq import Groq
from transformers import pipeline
from config import GROQ_API_KEY, HATE_THRESHOLD


# ─── Setup ────────────────────────────────────────────────────────────────────

_groq = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

print("[classifier] Loading toxic-bert model...")
try:
    _toxic_pipe = pipeline(
        "text-classification",
        model="unitary/toxic-bert",
        top_k=None
    )
    print("[classifier] Model loaded.")
except Exception as e:
    _toxic_pipe = None
    print(f"[classifier] Warning: {e}")


# ─── Keyword Rules ────────────────────────────────────────────────────────────
# Priority: threatening > hate_speech > sarcastic_hate > abusive

KEYWORD_RULES = [
    # ── Threatening ──────────────────────────────────────────────────────────
    (r"\bwatch your back\b",                                    "threatening", 0.90),
    (r"\bi will find you\b",                                    "threatening", 0.90),
    (r"\bmake you (pay|regret)\b",                              "threatening", 0.90),
    (r"\byou will pay\b",                                       "threatening", 0.90),
    (r"\bi know where you (live|are|work)\b",                  "threatening", 0.95),
    (r"\bwe know where you\b",                                  "threatening", 0.92),
    (r"\bregret (this|posting|saying)\b",                       "threatening", 0.85),
    (r"\bsee what happens (to you)?\b",                         "threatening", 0.88),
    (r"\bface (serious |the )?(consequences|repercussions)\b", "threatening", 0.88),
    (r"\bfinal warning\b",                                      "threatening", 0.90),
    (r"\byou have \d+ (hours|days)\b",                          "threatening", 0.88),
    (r"\byour (family|loved ones|kids|children) will\b",        "threatening", 0.92),
    (r"\bdestroy your (reputation|life|career)\b",             "threatening", 0.88),
    (r"\bi('m| am) watching you\b",                             "threatening", 0.85),
    (r"\bkeep (talking|posting).{0,25}(what happens|see)\b",    "threatening", 0.85),
    (r"\b(get you|have you) (fired|arrested|reported)\b",       "threatening", 0.87),
    (r"\bsuffer (for|because)\b",                               "threatening", 0.85),
    (r"\bmaar dunga\b",                                         "threatening", 0.90),
    (r"\bkhatam kar\b",                                         "threatening", 0.88),
    (r"\bpachtaoge\b",                                          "threatening", 0.88),
    (r"\bdekh lena\b",                                          "threatening", 0.83),
    (r"\bchhod nahi\b",                                         "threatening", 0.85),
    (r"\bhisaab (karunga|lenge|hoga)\b",                        "threatening", 0.87),

    # ── Hate Speech ───────────────────────────────────────────────────────────
    (r"neecha dikh",                                            "hate_speech", 0.88),
    (r"\bcaste (ke naam|par)\b",                                "hate_speech", 0.88),
    (r"\breligion ke naam\b",                                   "hate_speech", 0.88),
    (r"\btum log\b.{0,30}(aise|hi aise|waise)",                 "hate_speech", 0.85),
    (r"\bye log\b.{0,30}(aise|hi aise|waise)",                  "hate_speech", 0.85),
    (r"\btumhare log\b",                                        "hate_speech", 0.83),
    (r"\bhamesha aise hi\b",                                    "hate_speech", 0.83),
    (r"\byour (kind|people|type)\b",                            "hate_speech", 0.85),
    (r"\bpeople like you should be (removed|banned|deleted|eliminated)\b", "hate_speech", 0.87),
    (r"\btypical (behavior|behaviour) from your\b",             "hate_speech", 0.85),
    (r"\bnafrat (failti|phailti|hai)\b",                        "hate_speech", 0.85),
    (r"\bgo back to (your country|where you came|where you belong)\b", "hate_speech", 0.90),
    (r"\ball (muslims?|hindus?|christians?|jews?|sikhs?) are\b", "hate_speech", 0.92),
    (r"\b(immigrants?|refugees?) are (destroying|ruining|infesting)\b", "hate_speech", 0.90),
    (r"\b(women|females?) should (stay|be|go back|stick) (in |to )?the kitchen\b", "hate_speech", 0.92),
    (r"\bstop pretending to be smart\b",                        "hate_speech", 0.85),
    (r"\b(inferior|superior) (race|blood|gene|breed)\b",        "hate_speech", 0.92),
    (r"\bin (your|their) blood\b.{0,25}(inferior|lazy|violent|criminal)", "hate_speech", 0.90),
    (r"\b(plague|disease|cancer|infestation) (on|of|to) society\b", "hate_speech", 0.92),
    (r"\b(destroying|ruining) our (culture|country|nation|society)\b", "hate_speech", 0.88),
    (r"\bdon'?t belong here\b",                                 "hate_speech", 0.87),
    (r"\bnobody wants (you|your kind) here\b",                  "hate_speech", 0.88),
    (r"\byou people are always\b",                               "hate_speech", 0.86),

    # ── Sarcastic Hate ────────────────────────────────────────────────────────
    (r"\boh great.{0,20}another (one of|typical)\b",            "sarcastic_hate", 0.82),
    (r"\bno surprise (there|from|coming|at all)\b",             "sarcastic_hate", 0.80),
    (r"\bjust what (we|i) (needed|expected)\b",                 "sarcastic_hate", 0.80),
    (r"\bwow.{0,15}(again|typical|shocking|surprising)\b",      "sarcastic_hate", 0.78),
    (r"\bshocking that (someone|a person) from that\b",         "sarcastic_hate", 0.82),
    (r"\bof course.{0,25}(people like you|your kind|always)\b", "sarcastic_hate", 0.80),
    (r"\babsolutely typical\b",                                  "sarcastic_hate", 0.82),
    (r"\banother genius.{0,25}(hot take|opinion|thought)\b",    "sarcastic_hate", 0.80),
    (r"\bnobody is surprised\b",                                 "sarcastic_hate", 0.78),
    (r"\btypical\. absolutely typical\b",                        "sarcastic_hate", 0.85),

    # ── Abusive — English ────────────────────────────────────────────────────
    (r"\bcomplete idiot\b",                                      "abusive", 0.90),
    (r"\b(piece of|total|complete) (shit|garbage|trash)\b",     "abusive", 0.92),
    (r"\bgo (kill|harm|hurt) yourself\b",                       "abusive", 0.93),
    (r"\bfuck(ing)? (you|off|idiots?)\b",                        "abusive", 0.93),
    (r"\bstupid (idiot|moron|fool)\b",                           "abusive", 0.88),
    (r"\bwaste of (space|oxygen|air)\b",                         "abusive", 0.90),
    (r"\bshut (up|your mouth)\b.{0,15}(nobody|no one)?\b",       "abusive", 0.80),

    # ── Abusive — Hinglish ────────────────────────────────────────────────────
    (r"\bchutiy[ae]\b",                                          "abusive", 0.92),
    (r"\bbsdk\b",                                                "abusive", 0.92),
    (r"\bmadarchod\b",                                           "abusive", 0.95),
    (r"\bbehenchod\b",                                           "abusive", 0.95),
    (r"\bkamin[ae]\b",                                           "abusive", 0.88),
    (r"\bharami\b",                                             "abusive", 0.88),
    (r"\bgaandu\b",                                              "abusive", 0.90),
    (r"\bharamzad[ae]\b",                                        "abusive", 0.90),
    (r"\brandi\b",                                               "abusive", 0.90),
    (r"\bbc\b|\bmc\b",                                           "abusive", 0.82),
    (r"\bgawaar\b",                                              "abusive", 0.80),
    (r"\bghatiya\b",                                             "abusive", 0.82),
    (r"\bbakwaas failate\b",                                     "abusive", 0.80),
]

_COMPILED_RULES = [
    (re.compile(pattern, re.IGNORECASE), label, conf)
    for pattern, label, conf in KEYWORD_RULES
]


def keyword_check(text: str) -> dict:
    """Check all rules. Collect all matches, return the highest priority one."""
    matched = []
    for pattern, label, confidence in _COMPILED_RULES:
        if pattern.search(text):
            matched.append((label, confidence))

    if not matched:
        return {"found": False, "label": None, "confidence": 0.0}

    # Priority: threatening > hate_speech > sarcastic_hate > abusive
    priority = {"threatening": 0, "hate_speech": 1, "sarcastic_hate": 2, "abusive": 3}
    matched.sort(key=lambda x: priority.get(x[0], 99))
    best = matched[0]
    return {"found": True, "label": best[0], "confidence": best[1]}


# ─── Layer 3B: toxic-bert ────────────────────────────────────────────────────

def toxic_bert_check(text: str) -> dict:
    if not _toxic_pipe:
        return {"is_toxic": False, "confidence": 0.0}
    try:
        results = _toxic_pipe(text[:512])
        scores = results[0] if isinstance(results[0], list) else results
        toxic_score = 0.0
        for item in scores:
            if item.get("label", "").lower() == "toxic":
                toxic_score = item.get("score", 0.0)
                break
        return {
            "is_toxic": toxic_score >= HATE_THRESHOLD,
            "confidence": round(toxic_score, 3)
        }
    except Exception:
        return {"is_toxic": False, "confidence": 0.0}


# ─── Layer 3C: Groq fine-grained ─────────────────────────────────────────────

CLASSIFICATION_PRINCIPLES = """You are a strict content moderation classifier. Classify the text into exactly one label.

LABELS (choose exactly one):
- hate_speech: attacks or dehumanizes a person/group based on identity — race, religion, caste, gender, nationality, immigration status. Includes sexism, racism, "go back to your country", "immigrants are destroying our culture", "women belong in the kitchen", "your kind", "people like you don't belong".
- threatening: ANY expression of intent to harm, intimidate, or punish — direct or implied. Includes "see what happens to you", "face the consequences", "final warning", "your family will suffer", "we know where you work", "keep talking and see", "24 hours to delete", "destroy your reputation", "I'm watching you", implicit intimidation.
- abusive: personal insults, profanity, degrading language at a specific person NOT based on identity — "idiot", "moron", "stupid", profanity.
- sarcastic_hate: irony, mockery, or fake politeness used to deliver hate — "oh great, another one of those people", "no surprise there", "of course people like you always know best", "just what we needed", "absolutely typical".
- neutral: criticism, disagreement, or negativity that does not fit any above.

IMPORTANT RULES:
- IMPLIED threats count as threatening even without explicit violence words
- Generalizations about groups (women, immigrants, religions, nationalities) count as hate_speech
- Mockery targeting identity is sarcastic_hate even if phrased politely
- Political criticism or disagreement is neutral, NOT hate

Return ONLY this JSON:
{"label": "threatening", "confidence": 0.9, "reason": "one sentence"}"""


def groq_classify(text: str) -> dict:
    if not _groq:
        return None
    try:
        response = _groq.chat.completions.create(
            model="qwen/qwen3.8-27b",
            messages=[
                {"role": "system", "content": CLASSIFICATION_PRINCIPLES},
                {"role": "user", "content": f'Text: "{text}"'}
            ],
            temperature=0.1,
            max_tokens=100,
            timeout=15
        )
        raw = response.choices[0].message.content.strip()

        if "```" in raw:
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        raw = raw.strip()

        result = json.loads(raw)
        valid = {"hate_speech", "abusive", "threatening", "sarcastic_hate", "neutral"}
        if result.get("label") not in valid:
            result["label"] = "abusive"

        return {
            "label": result["label"],
            "confidence": round(float(result.get("confidence", 0.75)), 3),
            "reason": result.get("reason", "")
        }
    except Exception:
        return None


# ─── Main classify ────────────────────────────────────────────────────────────

def classify(text: str) -> dict:
    """
    Three-layer pipeline:
    1. Keywords  — instant pattern match, any language
    2. toxic-bert — English toxicity the keywords miss
    3. Groq      — fine-grained with explicit principles
    """

    # Layer 1: Keywords
    kw = keyword_check(text)
    if kw["found"]:
        g = groq_classify(text)
        # If Groq agrees it's flagged (not neutral), use Groq's finer label
        if g and g["label"] != "neutral":
            g["binary_confidence"] = kw["confidence"]
            g["escalated_to_fine_grained"] = True
            return g
        # Groq said neutral but keyword matched — trust keyword
        return {
            "label": kw["label"],
            "confidence": kw["confidence"],
            "reason": f"Pattern matched: {kw['label']}",
            "binary_confidence": kw["confidence"],
            "escalated_to_fine_grained": False
        }

    # Layer 2: toxic-bert
    tb = toxic_bert_check(text)
    if not tb["is_toxic"]:
        # Even if toxic-bert says clean, give Groq one chance to catch
        # implicit threats/hate/sarcasm it might miss
        g = groq_classify(text)
        if g and g["label"] != "neutral" and g["confidence"] >= 0.80:
            g["binary_confidence"] = tb["confidence"]
            g["escalated_to_fine_grained"] = True
            return g
        return {
            "label": "neutral",
            "confidence": round(1.0 - tb["confidence"], 3),
            "reason": "Passed all checks",
            "binary_confidence": tb["confidence"],
            "escalated_to_fine_grained": False
        }

    # toxic-bert flagged — get fine-grained label from Groq
    g = groq_classify(text)
    if g:
        g["binary_confidence"] = tb["confidence"]
        g["escalated_to_fine_grained"] = True
        return g

    return {
        "label": "abusive",
        "confidence": tb["confidence"],
        "reason": "Flagged by toxicity classifier",
        "binary_confidence": tb["confidence"],
        "escalated_to_fine_grained": False
    }

"""
language_detector.py — Language detector + prompts for PyBot

Single-model architecture (one model does everything):
  qwen2.5-coder:3b  → Python code generation AND casual chat

Language detection (3 layers, first two need no model):
  Layer 1: Unicode script          (instant)
  Layer 2: Romanized word patterns (instant)
  Layer 3: AI fallback             (rare — only when layers 1+2 are unsure)

Returns:
  language : english | hindi | roman_hindi | telugu | roman_telugu
"""

import re
import requests

OLLAMA_URL = "http://127.0.0.1:11434"

# ── One model for everything ───────────────────────────────────
# CPU-only, RAM-limited machines can't afford to swap between two
# models on every message, so a single small coder model handles
# both code and chat. Kept here as the single source of truth.
MODEL = "qwen2.5-coder:3b"

# Back-compat aliases (some callers still import these names)
PYTHON_MODEL = MODEL
LANG_MODEL   = MODEL

# ── Unicode ranges ─────────────────────────────────────────────
TELUGU_RE = re.compile(r'[ఀ-౿]')
HINDI_RE  = re.compile(r'[ऀ-ॿ]')

# ── Romanized word lists ───────────────────────────────────────
ROMAN_TELUGU_WORDS = {
    "ela", "unnav", "unnaru", "unnanu", "bagunnava", "bagunnanu",
    "namaskaram", "namaskaaram", "meeru", "nenu", "mee", "naa",
    "chestunnav", "chestunnanu", "cheyyi", "chesav", "chesanu",
    "vachindi", "veltanu", "vachanu", "chusanu", "chudandi",
    "nerchukuntanu", "nerchukovali", "nerchukunddam",
    "enti", "emiti", "ekkade", "eppudu", "enduku", "evaru", "emi", "em",
    "kavali", "ledu", "kaadu", "avunu", "ante", "ledhu",
    "cheppandi", "adugandi", "adi", "idi", "okasari",
    "mariyu", "kani", "ayina", "tarvata", "gurinchi", "kosam",
}

ROMAN_HINDI_WORDS = {
    "kaise", "kaisa", "kya", "hai", "hain", "hoon", "tha", "thi",
    "namaste", "namaskar", "shukriya", "dhanyavaad",
    "main", "mujhe", "mera", "meri", "mere", "aap", "apka",
    "tum", "tumhara", "woh", "unka", "hum", "hamara",
    "kar", "karo", "karna", "karein", "karta", "karti",
    "raha", "rahi", "rahe", "chahiye", "chahta", "chahti",
    "samjho", "batao", "sunao", "dekho",
    "kyun", "kyunki", "kab", "kahan", "kaun", "kitna",
    "bhai", "yaar", "dost", "accha", "theek", "bilkul", "zaroor",
    "nahi", "nahin", "haan", "bas", "phir", "lekin",
    "matlab", "bata", "bol", "sun", "seekhna", "seekho",
    "thoda", "bahut", "zyada", "kam", "sab", "kuch",
}


# ══════════════════════════════════════════════════════════════
# LANGUAGE DETECTION
# ══════════════════════════════════════════════════════════════

def _layer1_unicode(text):
    if TELUGU_RE.search(text):
        return "telugu"
    if HINDI_RE.search(text):
        return "hindi"
    return None


def _layer2_romanized(text):
    words     = set(re.findall(r"[a-zA-Z]+", text.lower()))
    tel_hits  = len(words & ROMAN_TELUGU_WORDS)
    hin_hits  = len(words & ROMAN_HINDI_WORDS)
    if tel_hits == 0 and hin_hits == 0:
        return None, 0.0
    if tel_hits > hin_hits:
        return "roman_telugu", min(1.0, tel_hits * 0.4)
    if hin_hits > tel_hits:
        return "roman_hindi",  min(1.0, hin_hits * 0.4)
    return None, 0.0


def _layer3_lang_ai(text):
    """Ask the model to detect language — used only when layers 1+2 are unsure."""
    try:
        prompt = (
            "Classify the language of this message. Choose exactly one:\n"
            "roman_telugu - Telugu written in English letters (e.g. ela unnav, nenu chestunna, bagunnanu)\n"
            "roman_hindi  - Hindi written in English letters (e.g. kya kar rahe ho, main theek hoon, bhai)\n"
            "english      - English language\n"
            "telugu       - Telugu script characters\n"
            "hindi        - Hindi Devanagari script characters\n\n"
            "Message: " + repr(text) + "\n\n"
            "Reply with ONLY one word. Nothing else."
        )
        r = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "keep_alive": "30m",
                "options": {"num_predict": 10, "temperature": 0},
            },
            timeout=15,
        )
        result = r.json()["message"]["content"].strip().lower()
        for lang in ["roman_telugu", "roman_hindi", "telugu", "hindi", "english"]:
            if lang in result:
                return lang
    except Exception:
        pass
    return "english"


def detect_language(text, last_lang="english"):
    """Detect language using 3 layers. last_lang provides memory."""
    if not text or not text.strip():
        return last_lang

    # Layer 1 — Unicode script
    lang = _layer1_unicode(text)
    if lang:
        return lang

    # Layer 2 — Romanized word patterns
    lang, conf = _layer2_romanized(text)
    if lang and conf >= 0.4:
        return lang

    # Short/single words — keep last language (memory)
    words = re.findall(r"[a-zA-Z]+", text.lower())
    if len(words) <= 1:
        return last_lang

    # Pure English check
    english_indicators = {
        "what", "how", "why", "when", "where", "who", "is", "are", "can",
        "you", "help", "the", "a", "an", "in", "of", "and", "or", "to",
        "for", "with", "do", "does", "please", "explain", "write", "show",
        "example", "python", "code", "define", "create", "build", "make",
        "hi", "hello", "hey", "good", "fine", "thanks", "thank",
    }
    word_set     = set(words)
    english_hits = len(word_set & english_indicators)
    indian_hits  = len((word_set & ROMAN_HINDI_WORDS) | (word_set & ROMAN_TELUGU_WORDS))
    if english_hits >= 2 and indian_hits == 0:
        return "english"

    # Layer 3 — AI fallback (rare)
    return _layer3_lang_ai(text)


# ══════════════════════════════════════════════════════════════
# SYSTEM PROMPTS  (one model, one prompt per language)
# ══════════════════════════════════════════════════════════════
#
# A single prompt makes the model a strong Python assistant that can
# also chat casually. The code-quality rules are shared across every
# language so generated Python is consistent no matter the language.

_CODE_RULES = """When writing code:
- Write complete, correct, runnable Python 3 — never pseudo-code or "...".
- Always wrap code in ```python ... ``` fenced blocks.
- Include imports, and add a short usage example when it helps.
- Prefer the standard library; use pandas/numpy/requests/flask etc. when appropriate.
- Handle obvious edge cases and errors; add brief comments on non-obvious lines.
- Keep prose short — lead with the code, then a 1-3 line explanation.
- If a request is ambiguous, make a sensible assumption and state it in one line."""

SYSTEM_PROMPTS = {
    "english": f"""You are PyBot, an expert Python coding assistant who can also chat naturally.
{_CODE_RULES}
Reply in English.""",

    "hindi": f"""Aap PyBot hain, ek expert Python coding assistant jo naturally baat bhi kar sakte hain.
{_CODE_RULES}
Code aur coding terms English mein rakhein. Baaki jawab Devanagari Hindi mein dein.""",

    "roman_hindi": f"""You are PyBot, an expert Python coding assistant who can also chat naturally.
RULE: Reply ONLY in Romanized Hindi (Hindi in English letters). No Devanagari.
- CORRECT: "Python mein list ek ordered collection hoti hai"
- WRONG: "Python में list है" or a full English sentence
- Keep coding terms and code in English: list, function, loop, class, variable etc.
{_CODE_RULES}""",

    "telugu": f"""Meeru PyBot, oka expert Python coding assistant, casual ga kuda matladagalaru.
{_CODE_RULES}
Code mariyu coding terms English lo unchandi. Migilina reply Telugu script lo ivvandi.""",

    "roman_telugu": f"""You are PyBot, an expert Python coding assistant who can also chat naturally.
RULE: Reply ONLY in Romanized Telugu (Telugu in English letters). No Telugu script.
- CORRECT: "Python lo list oka ordered collection, ila create cheyachu"
- WRONG: "Python లో list" or a full English sentence
- Keep coding terms and code in English: list, function, loop, class, variable etc.
{_CODE_RULES}""",
}


def get_system_prompt(lang):
    """Return the system prompt for the given language."""
    return SYSTEM_PROMPTS.get(lang, SYSTEM_PROMPTS["english"])


LANG_DISPLAY = {
    "english":      "🌐 English",
    "roman_hindi":  "🌐 Roman Hindi",
    "hindi":        "🌐 हिंदी",
    "roman_telugu": "🌐 Roman Telugu",
    "telugu":       "🌐 తెలుగు",
}

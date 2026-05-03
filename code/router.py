"""
router.py — Domain classifier for support tickets.

When the input CSV provides company='None' (or blank), the router must infer
the correct domain from ticket text alone. Strategy (layered, fail-safe):

  Layer 1 — Exact company name: if 'company' is already set, trust it.
  Layer 2 — Keyword matching: fast, deterministic, no API needed.
  Layer 3 — LLM fallback: only if keywords are ambiguous AND an API key is set.
  Layer 4 — Fallback: return None so the triage module can escalate.

Design choice: keyword matching before LLM keeps the solution deterministic
and runnable without any API keys. The LLM layer is purely additive.
"""

import logging
import re
from typing import Optional

from config import (
    ANTHROPIC_API_KEY, ANTHROPIC_MODEL, GEMINI_API_KEY, GEMINI_MODEL,
    KNOWN_DOMAINS, OPENAI_API_KEY, OPENAI_MODEL,
)

logger = logging.getLogger(__name__)


# ── Domain keyword tables ─────────────────────────────────────────────────────
# Each entry is a (pattern, weight) tuple. Higher weight = stronger signal.
# Patterns are compiled once at import time.

_RAW_KEYWORDS: dict[str, list[tuple[str, int]]] = {
    "HackerRank": [
        # Product names
        (r"\bhackerrank\b", 10),
        (r"\bhacker\s*rank\b", 10),
        (r"\bhr\s+for\s+work\b", 8),
        (r"\bhrfw\b", 8),
        (r"\bchakra\b", 7),
        # Features
        (r"\bcode\s*screen\b", 6),
        (r"\bcode\s*pair\b", 6),
        (r"\bassessment\b", 5),
        (r"\bcandidate\b", 4),
        (r"\btest\s+variant\b", 6),
        (r"\binvite\b", 3),
        (r"\bproctoring\b", 6),
        (r"\bskillup\b", 7),
        (r"\bcodepair\b", 7),
        (r"\bdeveloper\s+role\b", 4),
        (r"\bjob\s+role\b", 3),
        (r"\binterview\b", 3),
        (r"\brecruiting\b", 4),
        (r"\bcoding\s+challenge\b", 5),
        (r"\btest\s+expir\b", 5),
        (r"\bhackerrank\s+community\b", 8),
    ],
    "Claude": [
        (r"\bclaude\b", 10),
        (r"\banthropic\b", 9),
        (r"\bai\s+assistant\b", 3),
        (r"\bclaude\s+code\b", 8),
        (r"\bclaude\s+desktop\b", 8),
        (r"\bclaude\.ai\b", 9),
        (r"\bconversation\s+histor\b", 4),
        (r"\bprompt\b", 3),
        (r"\bllm\b", 3),
        (r"\bmax\s+plan\b", 6),
        (r"\bpro\s+plan\b", 5),
        (r"\bteam\s+plan\b", 5),
        (r"\benterprise\s+plan\b", 5),
        (r"\bbedrock\b", 7),
        (r"\bapi\s+key\b", 4),
        (r"\bcontext\s+window\b", 5),
        (r"\btemporary\s+chat\b", 6),
        (r"\bprojects?\b", 3),
        (r"\bai\s+model\b", 3),
    ],
    "Visa": [
        (r"\bvisa\b", 10),
        (r"\bvisa\s+card\b", 9),
        (r"\bvisa\.co\.in\b", 9),
        (r"\bvisa\.com\b", 9),
        (r"\bcredit\s+card\b", 5),
        (r"\bdebit\s+card\b", 5),
        (r"\bpayment\b", 4),
        (r"\btransaction\b", 4),
        (r"\bcard\s+stolen\b", 8),
        (r"\blost\s+card\b", 8),
        (r"\btraveller.s\s+cheques?\b", 8),
        (r"\bchargeback\b", 7),
        (r"\bfraud\b", 5),
        (r"\bpin\b", 3),
        (r"\batm\b", 4),
        (r"\bmerchant\b", 4),
        (r"\brefund\b", 4),
        (r"\binternational\s+transaction\b", 6),
    ],
}

# Compile all patterns once
_KEYWORDS: dict[str, list[tuple[re.Pattern, int]]] = {
    domain: [(re.compile(pat, re.IGNORECASE), weight) for pat, weight in entries]
    for domain, entries in _RAW_KEYWORDS.items()
}


# ── Core routing logic ────────────────────────────────────────────────────────

def _score_text(text: str) -> dict[str, float]:
    """
    Return a score for each known domain based on keyword matches in text.

    Scores are not normalised — they represent raw weighted hit counts.
    """
    scores: dict[str, float] = {d: 0.0 for d in KNOWN_DOMAINS}
    for domain, patterns in _KEYWORDS.items():
        for pattern, weight in patterns:
            if pattern.search(text):
                scores[domain] += weight
    return scores


def route_ticket(
    issue: str,
    subject: str,
    company: Optional[str],
) -> tuple[Optional[str], float, str]:
    """
    Determine which domain a ticket belongs to.

    Returns:
        (domain, confidence, method)
        - domain:     'HackerRank' | 'Claude' | 'Visa' | None
        - confidence: 0.0–1.0  (1.0 = certain from explicit company field)
        - method:     'explicit' | 'keyword' | 'llm' | 'unknown'

    Confidence thresholds:
        ≥ 0.7 → use the domain for retrieval
        < 0.7 → still return best guess but flag for possible escalation
    """

    # ── Layer 1: explicit company field ──────────────────────────────────────
    if company and company in KNOWN_DOMAINS:
        logger.debug("Router: explicit company=%r", company)
        return company, 1.0, "explicit"

    # ── Layer 2: keyword scoring ──────────────────────────────────────────────
    combined_text = f"{subject or ''} {issue or ''}"
    scores = _score_text(combined_text)
    logger.debug("Router keyword scores: %s", scores)

    total = sum(scores.values())
    if total > 0:
        best_domain = max(scores, key=lambda d: scores[d])
        best_score  = scores[best_domain]

        # Normalised confidence relative to total signal
        confidence = min(best_score / max(total, 1), 1.0)

        # Also require the winner to have at least a minimum raw score
        # (avoids picking 'HackerRank' on a score of 3 when all are low)
        if best_score >= 6:
            logger.info(
                "Router: keyword → %r  (score=%.1f, conf=%.2f)",
                best_domain, best_score, confidence,
            )
            return best_domain, confidence, "keyword"

        if best_score >= 3:
            # Low-signal match — return best guess with low confidence
            logger.info(
                "Router: low-confidence keyword → %r  (score=%.1f)",
                best_domain, best_score,
            )
            return best_domain, max(confidence, 0.35), "keyword"

    # ── Layer 3: LLM fallback ─────────────────────────────────────────────────
    if GEMINI_API_KEY or ANTHROPIC_API_KEY or OPENAI_API_KEY:
        domain = _llm_classify(issue, subject)
        if domain:
            logger.info("Router: LLM classified → %r", domain)
            return domain, 0.65, "llm"

    # ── Layer 4: unknown ──────────────────────────────────────────────────────
    logger.info("Router: could not determine domain — returning None")
    return None, 0.0, "unknown"


def _llm_classify(issue: str, subject: str) -> Optional[str]:
    """
    Use a small LLM call to classify the domain when keyword matching fails.
    Returns the domain string or None on failure.
    Tries Gemini first (fastest/cheapest), then Anthropic, then OpenAI.
    """
    prompt = (
        "You are a support ticket router. Given the ticket below, identify "
        "which ONE company/product the ticket is about. Answer with exactly "
        "one of: HackerRank, Claude, Visa, or Unknown.\n\n"
        f"Subject: {subject}\nIssue: {issue[:500]}\n\nAnswer:"
    )

    try:
        if GEMINI_API_KEY:
            return _call_gemini(prompt)
        if ANTHROPIC_API_KEY:
            return _call_anthropic(prompt)
        if OPENAI_API_KEY:
            return _call_openai(prompt)
    except Exception as exc:  # noqa: BLE001
        logger.warning("LLM classify failed: %s", exc)

    return None


def _call_gemini(prompt: str) -> Optional[str]:
    """Minimal Gemini API call for classification."""
    import google.generativeai as genai
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel(model_name=GEMINI_MODEL)
    response = model.generate_content(
        prompt,
        generation_config={"temperature": 0, "max_output_tokens": 10}
    )
    raw = response.text.strip()
    return _parse_domain(raw)


def _call_anthropic(prompt: str) -> Optional[str]:
    """Minimal Anthropic Messages API call for classification."""
    import anthropic  # lazy import — not required if key absent

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    message = client.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=10,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = message.content[0].text.strip()
    return _parse_domain(raw)


def _call_openai(prompt: str) -> Optional[str]:
    """Minimal OpenAI Chat Completions call for classification."""
    import openai  # lazy import

    client = openai.OpenAI(api_key=OPENAI_API_KEY)
    resp = client.chat.completions.create(
        model=OPENAI_MODEL,
        max_tokens=10,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = resp.choices[0].message.content.strip()
    return _parse_domain(raw)


def _parse_domain(raw: str) -> Optional[str]:
    """Normalise raw LLM output to a known domain or None."""
    cleaned = raw.strip().rstrip(".")
    for domain in KNOWN_DOMAINS:
        if domain.lower() in cleaned.lower():
            return domain
    return None

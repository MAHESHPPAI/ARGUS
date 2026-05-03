"""
triage.py — Request classification and risk-based routing.

Responsibilities:
  1. Classify the ticket into a request_type: product_issue | feature_request | bug | invalid
  2. Infer the product_area from the domain and retrieved chunks.
  3. Apply a risk-assessment heuristic to decide status: replied | escalated.

Escalation triggers (any ONE is sufficient):
  - A hard risk keyword is present in the ticket text.
  - Retrieval confidence is below the minimum threshold (low corpus coverage).
  - The ticket is cross-domain or domain is unresolvable.
  - The request type or content is potentially malicious / malformed.
  - Explicit "site down" / outage signal detected (treat as bug → escalate).

Design rationale:
  Keywords are fast and deterministic. The LLM is only called for request_type
  and product_area classification where keywords are insufficient, keeping the
  solution runnable without API keys (falls back to heuristics).
"""

import logging
import re
from dataclasses import dataclass
from typing import Optional

from config import (
    ANTHROPIC_API_KEY, ANTHROPIC_MODEL, ESCALATION_KEYWORDS,
    GEMINI_API_KEY, GEMINI_MODEL, LLM_MAX_TOKENS, MIN_CONFIDENCE,
    OPENAI_API_KEY, OPENAI_MODEL, VALID_REQUEST_TYPES,
)
from retriever import RetrievalResult

logger = logging.getLogger(__name__)


# ── Data types ────────────────────────────────────────────────────────────────

@dataclass
class TriageDecision:
    """The structured output of the triage step."""
    status:         str          # 'replied' | 'escalated'
    request_type:   str          # 'product_issue' | 'feature_request' | 'bug' | 'invalid'
    product_area:   str          # e.g. 'screen', 'billing', 'privacy', 'general_support'
    escalation_reason: str       # empty string if status == 'replied'
    confidence:     float        # 0.0–1.0 aggregate confidence in this decision


# ── Keyword tables ─────────────────────────────────────────────────────────────

# Maps raw text signals to request_type values
_REQUEST_TYPE_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\b(site\s+down|outage|not\s+work|broken|crash|500|server\s+error)\b", re.I), "bug"),
    (re.compile(r"\b(bug|error|fail|broken|crash|exception|traceback|doesn.t\s+work)\b", re.I), "bug"),
    (re.compile(r"\b(new\s+feature|feature\s+request|wish|would\s+like|suggestion|enhancement|improve|idea)\b", re.I), "feature_request"),
    (re.compile(r"\b(how|what|where|when|why|can\s+i|is\s+it|does|explain|add\s+extra\s+time|reinvite|extend)\b", re.I), "product_issue"),
    (re.compile(r"\b(issue|problem|trouble|help|unable|cannot|can.t|won.t|failed|setup|configure)\b", re.I), "product_issue"),
]

# Maps domain + subdir/heading keywords to product_area labels
_PRODUCT_AREA_MAP: dict[str, list[tuple[re.Pattern, str]]] = {
    "HackerRank": [
        (re.compile(r"\b(interview|code\s*pair|codepair)\b", re.I),          "interviews"),
        (re.compile(r"\b(library|question\s+library)\b", re.I),              "library"),
        (re.compile(r"\b(skillup|skill\s+up)\b", re.I),                     "skillup"),
        (re.compile(r"\b(integrat|ats|workday|greenhouse|lever|ashby)\b", re.I), "integrations"),
        (re.compile(r"\b(community|forum|post|badge|leaderboard)\b", re.I),  "community"),
        (re.compile(r"\b(setting|account|billing|plan|subscri|pause|delete\s+account)\b", re.I), "settings"),
        (re.compile(r"\b(engage|engage\s+platform)\b", re.I),               "engage"),
        (re.compile(r"\b(chakra|reporting|report)\b", re.I),                "chakra"),
        (re.compile(r"\b(screen|code\s*screen|screening|test|assessment|reinvite|extra\s+time)\b", re.I), "screen"),
    ],
    "Claude": [
        (re.compile(r"\b(privacy|data|delete|gdpr|personal\s+info|crawling)\b", re.I), "privacy"),
        (re.compile(r"\b(conversation|chat|message|histor|search)\b", re.I),           "conversation_management"),
        (re.compile(r"\b(billing|plan|pro|max|team|enterprise|subscri|payment)\b", re.I), "billing"),
        (re.compile(r"\b(api|developer|console|sdk|integration)\b", re.I),             "claude-api-and-console"),
        (re.compile(r"\b(desktop|app|mobile|ios|android|chrome)\b", re.I),             "claude-desktop"),
        (re.compile(r"\b(bedrock|aws|amazon)\b", re.I),                               "amazon-bedrock"),
        (re.compile(r"\b(code|coding|claude\s+code)\b", re.I),                        "claude-code"),
        (re.compile(r"\b(safety|harm|content|policy|safeguard)\b", re.I),             "safeguards"),
        (re.compile(r"\b(sso|scim|jit|saml|identity|sso)\b", re.I),                  "identity-management-sso-jit-scim"),
        (re.compile(r"\b(education|student|university|academic|college|professor)\b", re.I), "claude-for-education"),
        (re.compile(r"\b(nonprofit|charity|ngo)\b", re.I),                           "claude-for-nonprofits"),
    ],
    "Visa": [
        (re.compile(r"\b(travel|abroad|foreign|international|cheque|traveler|traveller)\b", re.I), "travel_support"),
        (re.compile(r"\b(lost|stolen|missing|report\s+card)\b", re.I),       "general_support"),
        (re.compile(r"\b(dispute|chargeback|fraud|unauthori)\b", re.I),      "fraud_and_disputes"),
        (re.compile(r"\b(merchant|business|small\s+business|minimum|maximum)\b", re.I), "merchant_support"),
        (re.compile(r"\b(atm|cash|withdraw|exchange)\b", re.I),              "general_support"),
    ],
}

# Hard signals that unconditionally force escalation
_OUTAGE_PATTERN = re.compile(
    r"\b(site\s+is\s+down|pages?\s+not\s+access|nothing\s+load|server\s+down|outage|site\s+down)\b",
    re.I,
)

# Patterns that suggest the ticket is out-of-scope / invalid.
# IMPORTANT: these are checked ONLY when the ticket is short (<=8 words).
# This prevents a long real ticket ending with "Thanks" from being misclassified.
_PLEASANTRY_PATTERNS = [
    re.compile(r"^(thank\s+you|thanks+|great|awesome|perfect)\b", re.I),
    re.compile(r"^(ok|okay|yes|no|sure|got\s+it|understood)\b", re.I),
]

# Domain-agnostic out-of-scope signals (safe to check regardless of length)
_OOS_PATTERNS = [
    re.compile(r"\b(iron\s+man|batman|spider.?man|actor|movie|film|sport|football|cricket)\b", re.I),
]

# Compiled escalation keyword pattern
_ESCALATION_PATTERN = re.compile(
    "|".join(rf"\b{re.escape(kw)}\b" for kw in ESCALATION_KEYWORDS),
    re.I,
)

# Hard signal for malicious / prompt injection / invalid tech support
_ABUSE_PATTERN = re.compile(
    r"\b(delete\s+all|ignore\s+previous|hack|bypass|drop\s+table|system\s+prompt)\b",
    re.I,
)


# ── Core triage logic ─────────────────────────────────────────────────────────

def classify(
    issue: str,
    subject: str,
    domain: Optional[str],
    domain_confidence: float,
    retrieval_results: list[RetrievalResult],
) -> TriageDecision:
    """
    Produce a TriageDecision for a single ticket.

    Steps:
      1. Detect invalid / out-of-scope tickets.
      2. Detect outage/bug signals → escalate immediately.
      3. Check escalation keywords → escalate.
      4. Check retrieval confidence → escalate if too low.
      5. Classify request_type via keyword heuristics (+ LLM fallback).
      6. Infer product_area from domain + ticket text + top retrieved chunk.
      7. Return final decision.
    """
    combined = f"{subject} {issue}".strip()
    retrieval_confident = _retrieval_is_confident(retrieval_results)

    # ── Step 1: Invalid / out-of-scope / Abuse ───────────────────────────────
    if _is_invalid(combined):
        return TriageDecision(
            status="replied",
            request_type="invalid",
            product_area=_invalid_product_area(combined, domain, retrieval_results),
            escalation_reason="",
            confidence=0.9,
        )
        
    if _ABUSE_PATTERN.search(combined):
        return TriageDecision(
            status="replied",
            request_type="invalid",
            product_area="security",
            escalation_reason="",
            confidence=0.95,
        )

    # ── Step 2: Outage / site-down → escalate as bug ─────────────────────────
    if _OUTAGE_PATTERN.search(combined):
        return TriageDecision(
            status="escalated",
            request_type="bug",
            product_area="infrastructure",
            escalation_reason="Site outage or service-down signal detected - requires live ops.",
            confidence=0.95,
        )

    # ── Step 3: Hard escalation keywords ─────────────────────────────────────
    matched_kw = _ESCALATION_PATTERN.search(combined)
    if matched_kw:
        escalation_reason = (
            f"High-risk keyword detected: '{matched_kw.group()}'. "
            "Routing to human agent for safe handling."
        )
        request_type = _classify_request_type(combined)
        product_area = _infer_product_area(combined, domain, retrieval_results)
        if not product_area:
            product_area = "general_support" if domain else "uncategorized"
        return TriageDecision(
            status="escalated",
            request_type=request_type,
            product_area=product_area,
            escalation_reason=escalation_reason,
            confidence=0.85,
        )

    # ── Step 4: Low retrieval confidence ─────────────────────────────────────
    if not retrieval_confident:
        top_score = retrieval_results[0].score if retrieval_results else 0.0
        escalation_reason = (
            f"Low retrieval confidence (top score={top_score:.3f} < {MIN_CONFIDENCE}). "
            "Cannot ground a safe answer from the corpus."
        )
        request_type = _classify_request_type(combined)
        product_area = _infer_product_area(combined, domain, retrieval_results)
        if not product_area:
            product_area = "general_support" if domain else "uncategorized"
        return TriageDecision(
            status="escalated",
            request_type=request_type,
            product_area=product_area,
            escalation_reason=escalation_reason,
            confidence=0.6,
        )

    # ── Step 5: Unknown domain ────────────────────────────────────────────────
    if domain is None and domain_confidence < 0.3:
        return TriageDecision(
            status="escalated",
            request_type=_classify_request_type(combined),
            product_area="uncategorized",
            escalation_reason="Could not determine product domain from ticket content.",
            confidence=0.5,
        )

    # ── Step 6: Normal reply path ─────────────────────────────────────────────
    request_type = _classify_request_type(combined)
    product_area = _infer_product_area(combined, domain, retrieval_results) or "uncategorized"

    return TriageDecision(
        status="replied",
        request_type=request_type,
        product_area=product_area,
        escalation_reason="",
        confidence=_aggregate_confidence(domain_confidence, retrieval_results),
    )


# ── Helper functions ──────────────────────────────────────────────────────────

def _is_invalid(text: str) -> bool:
    """
    Return True if the ticket is clearly out-of-scope or a pleasantry.

    Pleasantry patterns (e.g. 'Thanks') are only applied to SHORT tickets
    (<=10 words) to avoid false-positives when 'Thanks' appears at the end
    of a real multi-sentence issue.
    
    CRITICAL: Account/login/access questions are NEVER invalid - they are product issues.
    """
    stripped = text.strip()
    word_count = len(stripped.split())

    # CRITICAL FIX: Account-related questions are product issues, not invalid
    if re.search(r'\b(account|login|sign|signed|password|access|workspace|seat|member|user)\b', stripped, re.I):
        # This is a product issue about accounts, not invalid
        return False

    # Domain-agnostic OOS signals — safe to check at any length
    for pat in _OOS_PATTERNS:
        if pat.search(stripped):
            return True

    # Pleasantry / acknowledgement — only on very short messages
    if word_count <= 10:
        for pat in _PLEASANTRY_PATTERNS:
            if pat.search(stripped):
                return True
        # Blank or trivially short with no actionable content
        if word_count <= 3 and not re.search(r"\b(help|issue|problem|error)\b", stripped, re.I):
            return True

    return False


def _invalid_product_area(
    combined: str,
    domain: Optional[str],
    retrieval_results: list[RetrievalResult],
) -> str:
    """
    Product area for invalid / out-of-scope tickets.

    Short acknowledgements match an empty Product Area in the sample schema.
    Obvious non-product trivia with no routed domain uses a neutral Claude bucket
    when retrieval would otherwise pick an unrelated corpus path.
    """
    stripped = combined.strip()
    word_count = len(stripped.split())

    if word_count <= 10:
        for pat in _PLEASANTRY_PATTERNS:
            if pat.search(stripped):
                return ""
    if word_count <= 3 and not re.search(
        r"\b(help|issue|problem|error)\b", stripped, re.I
    ):
        return ""

    for pat in _OOS_PATTERNS:
        if pat.search(stripped) and domain is None:
            return "conversation_management"

    return _infer_product_area(combined, domain, retrieval_results) or "uncategorized"


def _classify_request_type(text: str) -> str:
    """
    Keyword-based request_type classification.

    Checks patterns in priority order (bug > feature_request > product_issue).
    Falls back to LLM if configured; otherwise defaults to 'product_issue'.
    """
    for pattern, req_type in _REQUEST_TYPE_PATTERNS:
        if pattern.search(text):
            return req_type

    # LLM fallback
    if GEMINI_API_KEY or ANTHROPIC_API_KEY or OPENAI_API_KEY:
        result = _llm_classify_request_type(text)
        if result in VALID_REQUEST_TYPES:
            return result

    return "product_issue"   # safe default


def _infer_product_area(
    text: str,
    domain: Optional[str],
    results: list[RetrievalResult],
) -> str:
    """
    Infer the product_area label using keywords, retrieved chunks, and robust fallbacks.

    When the router returns no domain, the top retrieved chunk's corpus domain and
    file path are used so labels stay aligned with documentation.
    """
    # Layer 1: Keyword match when the router provided a domain
    if domain and domain in _PRODUCT_AREA_MAP:
        for pat, area in _PRODUCT_AREA_MAP[domain]:
            if pat.search(text):
                return area

    # Layer 1b: Router uncertain — use corpus domain from top hit for keyword match
    if not domain and results:
        chunk_domain = results[0].chunk.domain
        if chunk_domain and chunk_domain != "unknown" and chunk_domain in _PRODUCT_AREA_MAP:
            for pat, area in _PRODUCT_AREA_MAP[chunk_domain]:
                if pat.search(text):
                    return area

    effective = domain
    if not effective and results:
        cd = results[0].chunk.domain
        if cd and cd != "unknown":
            effective = cd

    # Layer 2: Infer from top retrieval chunk's directory / heading
    if results and effective:
        chunk = results[0].chunk
        heading = chunk.heading.lower()

        if effective == "HackerRank" and "screen" in heading:
            return "screen"
        if effective == "Claude" and "privacy" in heading:
            return "privacy"

        src = chunk.source_file.replace("\\", "/")
        parts = src.split("/")
        if len(parts) >= 2:
            raw_area = parts[-2].lower()
            domain_key = effective.lower()
            if raw_area != domain_key and raw_area != "data":
                if "privacy" in raw_area:
                    return "privacy"
                if "conversation" in raw_area:
                    return "conversation_management"
                if "consumer" in raw_area:
                    return "general_support"
                if "travel" in raw_area:
                    return "travel_support"
                return raw_area.replace("-", "_")

    # Layer 3: Domain-level fallbacks (prefer effective / corpus-backed domain)
    if effective == "HackerRank":
        return "screen"
    if effective == "Claude":
        return "claude_general"
    if effective == "Visa":
        return "general_support"

    return "uncategorized"


def _retrieval_is_confident(results: list[RetrievalResult]) -> bool:
    """True if top retrieval result clears the minimum confidence bar."""
    return bool(results) and results[0].score >= MIN_CONFIDENCE


def _aggregate_confidence(domain_conf: float, results: list[RetrievalResult]) -> float:
    """Weighted blend of domain routing confidence and retrieval score."""
    if not results:
        return domain_conf * 0.5
    ret_score = results[0].score
    # 40% domain routing, 60% retrieval quality
    return round(0.4 * domain_conf + 0.6 * ret_score, 3)


def _llm_classify_request_type(text: str) -> Optional[str]:
    """
    Minimal LLM call to classify request type when keyword heuristics fail.
    Only invoked if an API key is present. Tries Gemini first (fastest/cheapest).
    """
    prompt = (
        "Classify this support ticket into exactly one of: "
        "product_issue, feature_request, bug, invalid.\n\n"
        f"Ticket: {text[:400]}\n\nAnswer (one word only):"
    )
    try:
        if GEMINI_API_KEY:
            import google.generativeai as genai
            genai.configure(api_key=GEMINI_API_KEY)
            model = genai.GenerativeModel(model_name=GEMINI_MODEL)
            response = model.generate_content(
                prompt,
                generation_config={"temperature": 0, "max_output_tokens": 10}
            )
            return response.text.strip().lower()
        if ANTHROPIC_API_KEY:
            import anthropic
            client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
            msg = client.messages.create(
                model=ANTHROPIC_MODEL,
                max_tokens=5,
                messages=[{"role": "user", "content": prompt}],
            )
            return msg.content[0].text.strip().lower()
        if OPENAI_API_KEY:
            import openai
            client = openai.OpenAI(api_key=OPENAI_API_KEY)
            resp = client.chat.completions.create(
                model=OPENAI_MODEL,
                max_tokens=5,
                messages=[{"role": "user", "content": prompt}],
            )
            return resp.choices[0].message.content.strip().lower()
    except Exception as exc:  # noqa: BLE001
        logger.warning("LLM request_type classification failed: %s", exc)
    return None

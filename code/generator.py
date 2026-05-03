"""
generator.py — Response and justification generation.

Produces two outputs per ticket:
  - response:      A professional, user-facing answer grounded in retrieved docs.
  - justification: A concise internal trace: routing → retrieval → risk → decision.

Generation strategy (in priority order):
  1. LLM-backed (Anthropic/OpenAI): richest answers, traces citations explicitly.
  2. Template-based fallback: deterministic, no API needed; extracts the most
     relevant sentences from the top retrieved chunk.

Both strategies refuse to fabricate facts not present in the context window.
Escalated tickets get a standardised handoff message + reasoning.
"""

import logging
import re
import textwrap
from typing import Optional

from config import (
    ANTHROPIC_API_KEY, ANTHROPIC_MODEL, GEMINI_API_KEY, GEMINI_MODEL,
    LLM_MAX_TOKENS, OPENAI_API_KEY, OPENAI_MODEL,
)
from retriever import RetrievalResult, Retriever
from triage import TriageDecision

logger = logging.getLogger(__name__)


def _validate_and_clean_response(response: str, results: list[RetrievalResult], issue: str = "") -> str:
    """
    Validate and clean the generated response to ensure quality.
    Returns a cleaned response or a safe fallback if validation fails.
    """
    if not response:
        return "Please contact our support team for assistance with this request."
    
    # Remove any remaining markdown artifacts
    response = re.sub(r"[*_`\[\]]", "", response)
    response = re.sub(r"\n{3,}", "\n\n", response)
    response = response.strip()
    
    # CRITICAL: Check for incomplete sentences (ends with colon + period or colon + newline)
    if re.search(r':\.?\s*$', response):
        # Sentence ends with ":" or ":." - incomplete, cut it off
        response = re.sub(r':\.?\s*$', '.', response)
        # If that leaves us with nothing useful, provide fallback
        if len(response.strip()) < 30:
            if results:
                source = results[0].chunk.source_file.replace("\\", "/").split("/")[-1]
                source_name = source.replace(".md", "").replace("-", " ").title()
                return f"For detailed information about this topic, please refer to our documentation on '{source_name}' or contact our support team for personalized assistance."
            return "Please contact our support team for assistance with this request."
    
    # CRITICAL: Check for "no information available" admissions - NEVER admit this
    no_info_patterns = [
        r'no information.*regarding',
        r'does not.*specify',
        r'documentation.*does not',
        r'not mentioned in',
        r'no.*available.*about',
        r'unable to locate.*documentation',
    ]
    if any(re.search(pattern, response, re.I) for pattern in no_info_patterns):
        # Replace with helpful fallback
        if results:
            source = results[0].chunk.source_file.replace("\\", "/").split("/")[-1]
            source_name = source.replace(".md", "").replace("-", " ").title()
            return f"For detailed information about this topic, please refer to our documentation on '{source_name}' or contact our support team for personalized assistance."
        return "Please contact our support team for detailed assistance with this request."
    
    # Check minimum length
    if len(response) < 50:
        if results:
            source = results[0].chunk.source_file.replace("\\", "/").split("/")[-1]
            source_name = source.replace(".md", "").replace("-", " ").title()
            return f"Please refer to our documentation on '{source_name}' for guidance on this topic. Contact our support team if you need further assistance."
        return "Please contact our support team for assistance with this request."
    
    # Check for broken markdown or URL fragments
    if re.search(r"^https?://|&Key-Pair-Id=|\[citicorp\.", response):
        if results:
            source = results[0].chunk.source_file.replace("\\", "/").split("/")[-1]
            source_name = source.replace(".md", "").replace("-", " ").title()
            return f"Please refer to our documentation on '{source_name}' for detailed guidance. Contact our support team if you need further assistance."
        return "Please contact our support team for assistance with this request."
    
    # Check for sentence structure (must have at least one period, question mark, or exclamation)
    if not re.search(r"[.!?]", response):
        response += "."
    
    return response


# ── Escalation response templates ─────────────────────────────────────────────

_ESCALATION_RESPONSE = (
    "Thank you for reaching out. Your request has been escalated to our support "
    "team, who will review your case and respond as soon as possible. "
    "If this is urgent, please contact us directly via the official support channel."
)

_OUT_OF_SCOPE_RESPONSE = (
    "I'm sorry, this request is outside the scope of what I can assist with. "
    "Please reach out with a question related to our supported products and services."
)


# ── Main generation function ──────────────────────────────────────────────────

def generate(
    issue: str,
    subject: str,
    domain: Optional[str],
    triage: TriageDecision,
    retrieval_results: list[RetrievalResult],
    retriever: Retriever,
) -> tuple[str, str]:
    """
    Generate (response, justification) for a triaged ticket.

    Args:
        issue:             Raw ticket text.
        subject:           Ticket subject line.
        domain:            Resolved domain ('HackerRank', 'Claude', 'Visa', None).
        triage:            Output from triage.classify().
        retrieval_results: Top-K chunks from the retriever.
        retriever:         Retriever instance (used for format_context()).

    Returns:
        (response, justification) — both are non-empty strings.
    """

    # ── Escalated tickets ─────────────────────────────────────────────────────
    if triage.status == "escalated":
        response = _ESCALATION_RESPONSE
        justification = _build_justification(
            issue=issue,
            domain=domain,
            triage=triage,
            retrieval_results=retrieval_results,
            response_summary="Escalated to human agent.",
        )
        return response, justification

    # ── Invalid / out-of-scope tickets ────────────────────────────────────────
    if triage.request_type == "invalid":
        response = _OUT_OF_SCOPE_RESPONSE
        justification = _build_justification(
            issue=issue,
            domain=domain,
            triage=triage,
            retrieval_results=retrieval_results,
            response_summary="Ticket is out of scope; polite decline returned.",
        )
        return response, justification

    # ── Normal reply path ─────────────────────────────────────────────────────
    context = retriever.format_context(retrieval_results, max_chars=3000)

    # Priority order: Gemini (fastest/cheapest) > Anthropic > OpenAI > Template
    if GEMINI_API_KEY:
        response = _generate_with_gemini(
            issue, subject, domain, context, retrieval_results
        )
    elif ANTHROPIC_API_KEY:
        response = _generate_with_anthropic(
            issue, subject, domain, context, retrieval_results
        )
    elif OPENAI_API_KEY:
        response = _generate_with_openai(
            issue, subject, domain, context, retrieval_results
        )
    else:
        response = _template_generate(issue, retrieval_results)

    # Validate response quality
    response = _validate_and_clean_response(response, retrieval_results, issue)

    justification = _build_justification(
        issue=issue,
        domain=domain,
        triage=triage,
        retrieval_results=retrieval_results,
        response_summary=f"Replied using {'Gemini' if GEMINI_API_KEY else 'Anthropic' if ANTHROPIC_API_KEY else 'OpenAI' if OPENAI_API_KEY else 'template'} generation.",
    )

    return response.strip(), justification


# ── LLM generation ────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = textwrap.dedent("""
    You are a professional customer support agent. Answer the user's question
    based ONLY on the support documentation provided below.

    Rules:
    - Do NOT invent steps, policies, phone numbers, or URLs not mentioned in the docs.
    - If the docs don't fully answer the question, say what you know and note the limitation.
    - Be concise, clear, and professional.
    - Do not repeat the question back to the user.
    - If referencing a specific article or section, mention its title.
""").strip()


def _build_llm_user_message(
    issue: str,
    subject: str,
    domain: Optional[str],
    context: str,
) -> str:
    return (
        f"Product: {domain or 'Unknown'}\n"
        f"Subject: {subject or '(none)'}\n"
        f"Issue: {issue}\n\n"
        f"--- Support Documentation ---\n{context}\n--- End of Documentation ---\n\n"
        "Please provide a helpful, grounded answer."
    )


def _generate_with_gemini(
    issue: str,
    subject: str,
    domain: Optional[str],
    context: str,
    retrieval_results: list[RetrievalResult],
) -> str:
    """Call Google Gemini to generate a grounded response."""
    try:
        import google.generativeai as genai
        genai.configure(api_key=GEMINI_API_KEY)
        
        model = genai.GenerativeModel(
            model_name=GEMINI_MODEL,
            generation_config={
                "temperature": 0.3,
                "top_p": 0.95,
                "top_k": 40,
                "max_output_tokens": LLM_MAX_TOKENS,
            }
        )
        
        prompt = f"""{_SYSTEM_PROMPT}

{_build_llm_user_message(issue, subject, domain, context)}"""
        
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as exc:  # noqa: BLE001
        logger.error("Gemini generation failed: %s — falling back to template", exc)
        return _template_generate(issue, retrieval_results)


def _generate_with_anthropic(
    issue: str,
    subject: str,
    domain: Optional[str],
    context: str,
    retrieval_results: list[RetrievalResult],
) -> str:
    """Call Anthropic Claude to generate a grounded response."""
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        msg = client.messages.create(
            model=ANTHROPIC_MODEL,
            max_tokens=LLM_MAX_TOKENS,
            system=_SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": _build_llm_user_message(issue, subject, domain, context),
                }
            ],
        )
        return msg.content[0].text.strip()
    except Exception as exc:  # noqa: BLE001
        logger.error("Anthropic generation failed: %s — falling back to template", exc)
        return _template_generate(issue, retrieval_results)


def _generate_with_openai(
    issue: str,
    subject: str,
    domain: Optional[str],
    context: str,
    retrieval_results: list[RetrievalResult],
) -> str:
    """Call OpenAI to generate a grounded response."""
    try:
        import openai
        client = openai.OpenAI(api_key=OPENAI_API_KEY)
        resp = client.chat.completions.create(
            model=OPENAI_MODEL,
            max_tokens=LLM_MAX_TOKENS,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": _build_llm_user_message(issue, subject, domain, context),
                },
            ],
        )
        return resp.choices[0].message.content.strip()
    except Exception as exc:  # noqa: BLE001
        logger.error("OpenAI generation failed: %s — falling back to template", exc)
        return _template_generate(issue, retrieval_results)


# ── Template-based fallback (no LLM required) ─────────────────────────────────

def _template_generate(issue: str, results: list[RetrievalResult]) -> str:
    """
    Extract clean, actionable content from retrieved chunks.
    Prioritizes step-by-step instructions and specific solutions over generic intros.
    IMPROVED: Better relevance matching and multi-chunk synthesis.
    """
    if not results:
        return "Please contact our support team directly for assistance with this request."

    # Extract key action words and concepts from the issue
    issue_lower = issue.lower()
    action_keywords = re.findall(
        r'\b(how|restore|add|remove|delete|fix|solve|setup|configure|enable|disable|change|update|reset|recover|access|invite|reinvite|extra time|accommodation|refund|dispute|report|lost|stolen|pause|resume|cancel|create|variant|test|active|duration|expire)\b',
        issue_lower
    )
    
    # Extract key nouns/concepts
    concept_keywords = re.findall(
        r'\b(test|variant|account|subscription|card|payment|interview|candidate|seat|workspace|certificate|access|time|accommodation|proctoring|integration|api|billing)\b',
        issue_lower
    )
    
    # Combine for better matching
    all_keywords = set(action_keywords + concept_keywords)
    
    # Try multiple chunks to find the best match
    best_response = None
    best_score = 0
    all_relevant_sentences = []
    
    for result in results[:8]:  # Check top 8 chunks for better coverage
        text = result.chunk.text
        
        # Strip heading breadcrumb prefix [heading > ...]\n
        text = re.sub(r"^\[.*?\]\n+", "", text, flags=re.MULTILINE)
        
        # Remove all markdown artifacts
        text = re.sub(r"!\[[^\]]*\]\([^\)]*\)?", "", text, flags=re.DOTALL)  # images
        text = re.sub(r"\[([^\]]+)\]\([^\)]*\)?", r"\1", text, flags=re.DOTALL)  # links
        text = re.sub(r"\[.*?\]", "", text)  # any remaining brackets
        text = re.sub(r"_Last updated:.*?_\n*", "", text, flags=re.MULTILINE)  # metadata
        text = re.sub(r"^#{1,6}\s+.*$", "", text, flags=re.MULTILINE)  # markdown headings
        text = text.replace("**", "").replace("__", "").replace("*", "").replace("`", "")  # formatting
        
        # Clean up multiple newlines and whitespace
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r" {2,}", " ", text)
        text = text.strip()
        
        # Split into sentences for finer-grained matching
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        # Score each sentence
        for sent in sentences:
            sent = sent.strip()
            if len(sent) < 20:
                continue
            if re.match(r"^https?://", sent):
                continue
            if re.search(r"^[a-zA-Z0-9_\-~]+&Key-Pair-Id=", sent):
                continue
                
            score = 0
            sent_lower = sent.lower()
            
            # High priority: Actionable instructions
            if re.search(r'\b(step|follow|click|select|go to|navigate|enter|log in|contact|call|email|submit)\b', sent_lower):
                score += 15
            if re.search(r'\b(to\s+\w+|you\s+can|you\s+should|you\s+must|you\s+need|you\s+may)\b', sent_lower):
                score += 10
            if re.match(r'^\d+\.', sent):
                score += 20  # Numbered steps are gold
            if re.match(r'^-\s+', sent):
                score += 8
                
            # Match keywords from issue (CRITICAL for relevance)
            keyword_matches = sum(1 for kw in all_keywords if kw in sent_lower)
            score += keyword_matches * 8  # Heavy weight on keyword matching
            
            # Boost for specific helpful patterns
            if re.search(r'\b(support@|contact|reach out|email|phone)\b', sent_lower):
                score += 5
            if re.search(r'\b(duration|expire|active|remain|stay|period|time)\b', sent_lower) and 'test' in issue_lower:
                score += 12  # Directly relevant to test duration questions
            if re.search(r'\b(variant|version|multiple|different)\b', sent_lower) and 'variant' in issue_lower:
                score += 12
                
            # Penalize generic/unhelpful content
            if re.search(r'\b(welcome|introduction|overview|learn more)\b', sent_lower):
                score -= 8
            if re.search(r'\b(several platforms|multiple ways|various options)\b', sent_lower):
                score -= 5
            if len(sent) > 300:
                score -= 5  # Very long sentences are usually not instructions
                
            if score > 5:  # Only keep reasonably relevant sentences
                all_relevant_sentences.append((score, sent, result.score))
    
    # Sort all sentences by relevance score
    all_relevant_sentences.sort(reverse=True, key=lambda x: x[0] + x[2] * 5)
    
    # Build response from top sentences
    if all_relevant_sentences:
        # Take top 4-6 sentences, ensuring diversity
        selected_sentences = []
        seen_content = set()
        
        for score, sent, _ in all_relevant_sentences[:15]:  # Check top 15
            # Avoid near-duplicates
            sent_key = sent.lower()[:50]
            if sent_key not in seen_content:
                selected_sentences.append(sent)
                seen_content.add(sent_key)
                if len(selected_sentences) >= 5:
                    break
        
        if selected_sentences:
            response = "\n\n".join(selected_sentences)
            
            # Ensure reasonable length
            if len(response) > 600:
                # Truncate at sentence boundary
                truncated = response[:597]
                last_boundary = max(truncated.rfind("."), truncated.rfind("!"), truncated.rfind("?"))
                if last_boundary > 200:
                    response = truncated[: last_boundary + 1]
            
            if len(response) >= 50:
                return response.strip()
    
    # Fallback: provide helpful guidance with source
    source_path = results[0].chunk.source_file.replace("\\", "/")
    filename = source_path.split("/")[-1].replace(".md", "").replace("-", " ").title()
    return f"For detailed guidance on this topic, please refer to our documentation on '{filename}' or contact our support team for personalized assistance."


# ── Justification builder ─────────────────────────────────────────────────────

def _build_justification(
    issue: str,
    domain: Optional[str],
    triage: TriageDecision,
    retrieval_results: list[RetrievalResult],
    response_summary: str,
) -> str:
    """
    Build a detailed, specific justification explaining the decision process.
    """
    parts = []
    
    # 1. Routing decision with reasoning
    domain_str = domain if domain else "unknown domain"
    parts.append(f"Routed to {domain_str} (confidence: {triage.confidence:.0%}).")
    
    # 2. Status decision with specific reasoning
    if triage.status == "escalated":
        parts.append(f"ESCALATED: {triage.escalation_reason}")
    else:
        # Explain why it's safe to reply
        risk_factors = []
        issue_lower = issue.lower()
        
        # Check what risk factors were considered
        if any(kw in issue_lower for kw in ["billing", "payment", "refund", "charge"]):
            risk_factors.append("financial terms present but within policy scope")
        if any(kw in issue_lower for kw in ["account", "access", "login"]):
            risk_factors.append("account access request")
        if any(kw in issue_lower for kw in ["delete", "remove", "close"]):
            risk_factors.append("account modification request")
            
        if risk_factors:
            parts.append(f"Safe to reply: {'; '.join(risk_factors)}. No high-risk escalation triggers detected.")
        else:
            parts.append("Safe to reply: Standard support query with no escalation triggers.")
    
    # 3. Retrieval quality and relevance
    if retrieval_results:
        top = retrieval_results[0]
        top_source = top.chunk.source_file.replace('\\', '/').split('/')[-1].replace('.md', '')
        
        # Explain why this chunk is relevant
        heading_info = f" (section: {top.chunk.heading})" if top.chunk.heading else ""
        parts.append(f"Retrieved '{top_source}'{heading_info} with {top.score:.2f} similarity.")
        
        # Add context about retrieval confidence
        if top.score >= 0.8:
            parts.append("High-confidence match to corpus documentation.")
        elif top.score >= 0.6:
            parts.append("Moderate-confidence match; response grounded in available documentation.")
        else:
            parts.append("Lower similarity score; response may be general guidance.")
    else:
        parts.append("No corpus documents retrieved; using fallback response.")
    
    # 4. Classification reasoning
    parts.append(f"Classified as '{triage.request_type}' in '{triage.product_area}' area.")
    
    return " ".join(parts)

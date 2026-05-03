"""
config.py — Central configuration for the HackerRank Orchestrate agent.

All paths, constants, and tuneable parameters live here so every other module
can import a single source of truth. Never scatter magic strings or numbers
across the codebase.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# ── Directory layout ──────────────────────────────────────────────────────────
CODE_DIR        = Path(__file__).resolve().parent
REPO_ROOT       = Path(__file__).resolve().parent.parent

# Load .env: repo root first, then code/ (root wins for duplicate keys)
try:
    load_dotenv(REPO_ROOT / ".env")
except Exception:
    pass  # .env file may not exist or have encoding issues
try:
    load_dotenv(CODE_DIR / ".env", override=False)
except Exception:
    pass  # .env file may not exist or have encoding issues
DATA_DIR        = REPO_ROOT / "data"
TICKETS_DIR     = REPO_ROOT / "support_tickets"
CHROMA_DIR      = CODE_DIR / ".chroma_db"          # persistent vector store

# Per-domain corpus directories
DOMAIN_DIRS: dict[str, Path] = {
    "HackerRank": DATA_DIR / "hackerrank",
    "Claude":     DATA_DIR / "claude",
    "Visa":       DATA_DIR / "visa",
}

# ── CSV file paths ────────────────────────────────────────────────────────────
SAMPLE_TICKETS_CSV = TICKETS_DIR / "sample_support_tickets.csv"
INPUT_TICKETS_CSV  = TICKETS_DIR / "support_tickets.csv"
OUTPUT_CSV         = TICKETS_DIR / "output.csv"

# ── Input column names (exactly as they appear in the CSV) ───────────────────
COL_ISSUE   = "Issue"
COL_SUBJECT = "Subject"
COL_COMPANY = "Company"

# ── Output column names ───────────────────────────────────────────────────────
COL_STATUS        = "Status"
COL_PRODUCT_AREA  = "Product Area"
COL_RESPONSE      = "Response"
COL_JUSTIFICATION = "Justification"
COL_REQUEST_TYPE  = "Request Type"

OUTPUT_COLUMNS = [
    COL_ISSUE,
    COL_SUBJECT,
    COL_COMPANY,
    COL_STATUS,
    COL_PRODUCT_AREA,
    COL_RESPONSE,
    COL_JUSTIFICATION,
    COL_REQUEST_TYPE,
]

# ── Allowed enum values ───────────────────────────────────────────────────────
VALID_STATUSES      = {"replied", "escalated"}
VALID_REQUEST_TYPES = {"product_issue", "feature_request", "bug", "invalid"}

# ── Embedding / retrieval settings ───────────────────────────────────────────
EMBEDDING_MODEL    = "all-MiniLM-L6-v2"   # fast, local, no API needed
CHROMA_COLLECTION  = "support_corpus"
TOP_K              = 10                    # chunks returned per query (increased for better coverage)
CHUNK_SIZE         = 600                   # target characters per chunk
CHUNK_OVERLAP      = 100                   # overlap to preserve context

# Minimum cosine similarity score to trust a retrieval result.
# Below this threshold → low confidence → consider escalation.
MIN_CONFIDENCE     = 0.30

# ── LLM settings (optional — only used by router/generator if configured) ────
# Anthropic Claude via API (optional; set ANTHROPIC_API_KEY in .env)
ANTHROPIC_API_KEY  = os.getenv("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL    = os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-20241022")

# OpenAI (optional alternative; set OPENAI_API_KEY in .env)
OPENAI_API_KEY     = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL       = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# Google Gemini (recommended for speed and cost; set GEMINI_API_KEY in .env)
GEMINI_API_KEY     = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL       = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

# Maximum tokens for LLM-generated responses
LLM_MAX_TOKENS     = 512

# ── Known domains ─────────────────────────────────────────────────────────────
KNOWN_DOMAINS = ["HackerRank", "Claude", "Visa"]

# ── Risk / escalation keywords ────────────────────────────────────────────────
# If any of these appear in the ticket, the triage module will lean toward
# escalation regardless of retrieval confidence.
ESCALATION_KEYWORDS: list[str] = [
    # Financial & security incidents that require human investigation
    "fraud", "hack", "breach", "security incident",
    "billing", "charge", "refund", "payment dispute", "lawsuit",
    "legal", "gdpr", "data breach",
    "account locked", "ban", "suspend",
    "delete account", "close account",
    # Infrastructure outages — require live ops (not corpus answers)
    "site down", "outage",
    "cannot login", "can't login", "unable to login",
    "crash", "error 500", "server error",
    # Malicious content
    "malicious", "phishing", "scam",
]

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

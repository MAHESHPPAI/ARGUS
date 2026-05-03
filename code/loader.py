"""
loader.py — CSV reading and writing for the support ticket pipeline.

Responsibilities:
  - Load input CSVs into a list of clean TicketRow dicts.
  - Validate column presence and normalise company/field values.
  - Write agent predictions to output.csv in the required schema.
"""

import csv
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pandas as pd

from config import (
    COL_COMPANY, COL_ISSUE, COL_JUSTIFICATION, COL_PRODUCT_AREA,
    COL_REQUEST_TYPE, COL_RESPONSE, COL_STATUS, COL_SUBJECT,
    INPUT_TICKETS_CSV, KNOWN_DOMAINS, OUTPUT_COLUMNS, OUTPUT_CSV,
    SAMPLE_TICKETS_CSV, VALID_REQUEST_TYPES, VALID_STATUSES,
)

logger = logging.getLogger(__name__)


# ── Data types ────────────────────────────────────────────────────────────────

@dataclass
class TicketRow:
    """One support ticket from the input CSV."""
    issue:   str
    subject: str
    company: Optional[str]   # None if blank or 'None'
    row_id:  int             # 0-based index for traceability


@dataclass
class PredictionRow:
    """The agent's output for a single ticket."""
    issue:         str
    subject:       str
    company:       Optional[str]
    status:        str   # 'replied' | 'escalated'
    product_area:  str
    response:      str
    justification: str
    request_type:  str   # 'product_issue' | 'feature_request' | 'bug' | 'invalid'

    def validate(self) -> list[str]:
        """Return a list of validation error messages (empty = OK)."""
        errors: list[str] = []
        if self.status not in VALID_STATUSES:
            errors.append(f"Invalid status: {self.status!r}")
        if self.request_type not in VALID_REQUEST_TYPES:
            errors.append(f"Invalid request_type: {self.request_type!r}")
        if not self.response.strip():
            errors.append("Response is empty.")
        if not self.justification.strip():
            errors.append("Justification is empty.")
        return errors


# ── Reading ───────────────────────────────────────────────────────────────────

def _normalise_company(raw: str) -> Optional[str]:
    """
    Map the raw company string to a canonical domain name or None.

    Handles: blank, 'None', 'none', whitespace, case variations.
    """
    if not raw:
        return None
    cleaned = raw.strip()
    if cleaned.lower() in ("none", ""):
        return None
    # Case-insensitive match against known domains
    for domain in KNOWN_DOMAINS:
        if cleaned.lower() == domain.lower():
            return domain
    # Unknown but non-empty — return as-is; router will handle it
    logger.warning("Unknown company value: %r — treating as None", cleaned)
    return None


def load_tickets(csv_path: Path = INPUT_TICKETS_CSV) -> list[TicketRow]:
    """
    Read the support tickets CSV and return a list of TicketRow objects.

    Raises FileNotFoundError if the CSV is missing.
    Skips completely blank rows. Logs a warning for unexpected columns.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Tickets CSV not found: {csv_path}")

    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)

    # Verify required columns exist
    required = {COL_ISSUE, COL_SUBJECT, COL_COMPANY}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    tickets: list[TicketRow] = []
    for idx, row in df.iterrows():
        issue   = row[COL_ISSUE].strip()
        subject = row[COL_SUBJECT].strip()
        company = _normalise_company(row[COL_COMPANY])

        if not issue:
            logger.debug("Row %d skipped — empty issue.", idx)
            continue

        tickets.append(TicketRow(
            issue=issue,
            subject=subject,
            company=company,
            row_id=int(idx),
        ))

    logger.info("Loaded %d tickets from %s", len(tickets), csv_path.name)
    return tickets


def load_sample_tickets(csv_path: Path = SAMPLE_TICKETS_CSV) -> list[dict]:
    """
    Load sample tickets (which include expected outputs) as plain dicts.

    Useful for evaluating agent accuracy during development.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Sample CSV not found: {csv_path}")
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    return df.to_dict(orient="records")


# ── Writing ───────────────────────────────────────────────────────────────────

def write_predictions(
    predictions: list[PredictionRow],
    output_path: Path = OUTPUT_CSV,
) -> None:
    """
    Write a list of PredictionRow objects to output.csv.

    Creates the file (or overwrites it) with the canonical column order
    defined in OUTPUT_COLUMNS. Validates each row before writing; logs
    warnings for any schema violations but still writes the row.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()

        for pred in predictions:
            errors = pred.validate()
            if errors:
                logger.warning(
                    "Row for issue %r has validation errors: %s",
                    pred.issue[:60],
                    errors,
                )

            writer.writerow({
                COL_ISSUE:         pred.issue,
                COL_SUBJECT:       pred.subject,
                COL_COMPANY:       pred.company or "None",
                COL_STATUS:        pred.status,
                COL_PRODUCT_AREA:  pred.product_area,
                COL_RESPONSE:      pred.response,
                COL_JUSTIFICATION: pred.justification,
                COL_REQUEST_TYPE:  pred.request_type,
            })

    logger.info("Wrote %d predictions to %s", len(predictions), output_path)

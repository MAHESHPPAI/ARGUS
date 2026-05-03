"""
main.py — CLI orchestrator for the HackerRank Orchestrate support agent.

Entry point:
    python code/main.py                 # process support_tickets.csv
    python code/main.py --sample        # run on sample CSV + print accuracy
    python code/main.py --rebuild       # force ChromaDB rebuild first

Full pipeline per ticket:
  1. load     → read CSV rows          (loader.py)
  2. route    → identify domain        (router.py)
  3. retrieve → find corpus chunks     (retriever.py)
  4. triage   → classify + risk check  (triage.py)
  5. generate → build response + justification (generator.py)
  6. write    → append to output.csv   (loader.py)
"""

import argparse
import logging
import re
import sys
import time
from pathlib import Path

# ── Path bootstrap — lets 'python code/main.py' find sibling modules ─────────
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    COL_PRODUCT_AREA, COL_REQUEST_TYPE, COL_STATUS, COL_SUBJECT,
    INPUT_TICKETS_CSV, LOG_LEVEL, OUTPUT_CSV, SAMPLE_TICKETS_CSV,
)
from loader import (
    PredictionRow,
    TicketRow,
    load_sample_tickets,
    load_tickets,
    write_predictions,
)
from router import route_ticket
from retriever import get_retriever
from triage import classify
from generator import generate

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")


# ── Core pipeline ─────────────────────────────────────────────────────────────

def process_ticket(ticket, retriever) -> PredictionRow:
    """Run the full agent pipeline for one ticket and return a PredictionRow."""

    # Step 1 — Route: identify which domain this ticket belongs to
    domain, domain_conf, route_method = route_ticket(
        issue=ticket.issue,
        subject=ticket.subject,
        company=ticket.company,
    )
    logger.info(
        "[Row %d] route=%r  domain=%r  conf=%.2f  method=%s",
        ticket.row_id, ticket.issue[:50], domain, domain_conf, route_method,
    )

    # Step 2 — Retrieve: find the most relevant corpus chunks
    # Build a focused query that emphasizes the core problem
    query_parts = []
    
    # Add domain for context
    if domain:
        query_parts.append(domain)
    
    # Extract the core problem from the issue
    issue_text = ticket.issue.lower()
    
    # Priority 1: Extract specific action requests
    action_patterns = [
        (r'(restore|recover|regain)\s+(?:my\s+)?access', 'restore access'),
        (r'(add|give|provide)\s+(?:extra\s+)?time', 'add extra time accommodation'),
        (r'(reinvite|re-invite|resend\s+invite)', 'reinvite candidate'),
        (r'(delete|remove|close)\s+(?:my\s+)?account', 'delete account'),
        (r'(pause|suspend|cancel)\s+subscription', 'pause subscription'),
        (r'(lost|stolen)\s+(?:my\s+)?card', 'lost stolen card report'),
        (r'(dispute|chargeback|refund)', 'dispute charge refund'),
        (r'(fraud|unauthorized|suspicious)', 'fraud protection'),
        (r'(reset|forgot|change)\s+password', 'reset password'),
        (r'(extra|additional|more)\s+time', 'time accommodation'),
    ]
    
    for pattern, replacement in action_patterns:
        if re.search(pattern, issue_text):
            query_parts.append(replacement)
            break
    
    # Priority 2: Extract key nouns and specific terms
    key_terms = re.findall(
        r'\b(seat|workspace|assessment|test|candidate|interview|mock interview|certificate|billing|payment|subscription|card|visa|claude|hackerrank|api|integration|proctoring|variant|accommodation|cheque|traveller|merchant|atm)\b',
        issue_text
    )
    if key_terms:
        query_parts.extend(list(dict.fromkeys(key_terms))[:3])  # Unique, top 3
    
    # Priority 3: Use subject if it's concise and specific
    if ticket.subject and len(ticket.subject) < 100:
        # Clean subject
        subject_clean = re.sub(
            r'\b(help|please|urgent|issue|problem|question|need|want|how to|how do i)\b',
            '', ticket.subject, flags=re.IGNORECASE
        ).strip()
        if subject_clean:
            query_parts.append(subject_clean)
    
    # Fallback: use first sentence of issue
    if len(query_parts) <= 1:
        first_sentence = re.split(r'[.!?]', ticket.issue)[0].strip()
        if first_sentence:
            query_parts.append(first_sentence[:150])
    
    query = " ".join(query_parts).strip()
    results = retriever.retrieve(query=query, domain=domain, top_k=10)

    # Step 3 — Triage: classify type, product_area, and decide status
    triage_decision = classify(
        issue=ticket.issue,
        subject=ticket.subject,
        domain=domain,
        domain_confidence=domain_conf,
        retrieval_results=results,
    )
    logger.info(
        "[Row %d] status=%s  req_type=%s  area=%s  conf=%.2f",
        ticket.row_id,
        triage_decision.status,
        triage_decision.request_type,
        triage_decision.product_area,
        triage_decision.confidence,
    )

    # Step 4 — Generate: produce response + justification
    response, justification = generate(
        issue=ticket.issue,
        subject=ticket.subject,
        domain=domain,
        triage=triage_decision,
        retrieval_results=results,
        retriever=retriever,
    )

    return PredictionRow(
        issue=ticket.issue,
        subject=ticket.subject,
        company=ticket.company,
        status=triage_decision.status,
        product_area=triage_decision.product_area,
        response=response,
        justification=justification,
        request_type=triage_decision.request_type,
    )


def run_pipeline(
    input_csv: Path,
    output_csv: Path,
    force_rebuild: bool = False,
) -> list[PredictionRow]:
    """Build the index, process all tickets, write output.csv, return predictions."""

    # Initialise retriever (loads embedding model once; reuses ChromaDB)
    logger.info("Initialising retriever ...")
    retriever = get_retriever()
    retriever.build_index(force_rebuild=force_rebuild)

    # Load tickets
    logger.info("Loading tickets from %s", input_csv)
    tickets = load_tickets(input_csv)
    logger.info("Processing %d tickets ...", len(tickets))

    predictions: list[PredictionRow] = []
    t0 = time.time()

    for i, ticket in enumerate(tickets, start=1):
        logger.info("─── Ticket %d / %d ───", i, len(tickets))
        try:
            pred = process_ticket(ticket, retriever)
            predictions.append(pred)
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed on ticket %d: %s", ticket.row_id, exc)
            # Safe fallback — never leave a row missing from output.csv
            predictions.append(PredictionRow(
                issue=ticket.issue,
                subject=ticket.subject,
                company=ticket.company,
                status="escalated",
                product_area="general",
                response=(
                    "An internal error occurred while processing your request. "
                    "Your case has been escalated to our support team."
                ),
                justification=f"Pipeline error: {exc}",
                request_type="product_issue",
            ))

    elapsed = time.time() - t0
    logger.info(
        "Processed %d tickets in %.1fs (avg %.2fs each)",
        len(tickets), elapsed, elapsed / max(len(tickets), 1),
    )

    write_predictions(predictions, output_csv)
    logger.info("Output written to %s", output_csv)
    return predictions


# ── Sample accuracy report ─────────────────────────────────────────────────────

def evaluate_against_sample(predictions: list[PredictionRow]) -> None:
    """
    Compare predictions against sample_support_tickets.csv and print a report.
    Only meaningful during development (sample CSV has expected outputs).
    """
    try:
        samples = load_sample_tickets(SAMPLE_TICKETS_CSV)
    except FileNotFoundError:
        logger.warning("Sample tickets CSV not found — skipping evaluation.")
        return

    total = min(len(samples), len(predictions))
    status_ok = req_ok = area_ok = 0

    print("\n" + "=" * 72)
    print("SAMPLE ACCURACY REPORT".center(72))
    print("=" * 72)

    for idx, (sample, pred) in enumerate(zip(samples, predictions)):
        exp_status   = str(sample.get(COL_STATUS, "")).strip().lower()
        exp_req_type = str(sample.get(COL_REQUEST_TYPE, "")).strip().lower()
        exp_area     = str(sample.get(COL_PRODUCT_AREA, "")).strip().lower()

        s = pred.status.lower() == exp_status
        r = pred.request_type.lower() == exp_req_type
        a = pred.product_area.lower() == exp_area

        status_ok += int(s)
        req_ok    += int(r)
        area_ok   += int(a)

        mark = "OK" if (s and r) else "XX"
        print(
            f"[{mark}] #{idx+1:02d} | "
            f"status: exp={exp_status:<10} got={pred.status:<10} {'Y' if s else 'N'} | "
            f"req_type: exp={exp_req_type:<16} got={pred.request_type:<16} {'Y' if r else 'N'}"
        )

    print("-" * 72)
    pct = lambda n: f"{100*n/max(total,1):.1f}%"
    print(f"  Status     : {status_ok}/{total}  ({pct(status_ok)})")
    print(f"  Req. type  : {req_ok}/{total}  ({pct(req_ok)})")
    print(f"  Product area: {area_ok}/{total}  ({pct(area_ok)})")
    print("=" * 72 + "\n")


# ── CLI ────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="HackerRank Orchestrate — Support Triage Agent",
    )
    parser.add_argument(
        "--input", type=Path, default=INPUT_TICKETS_CSV,
        help="Input tickets CSV  (default: support_tickets/support_tickets.csv)",
    )
    parser.add_argument(
        "--output", type=Path, default=OUTPUT_CSV,
        help="Output predictions CSV  (default: support_tickets/output.csv)",
    )
    parser.add_argument(
        "--sample", action="store_true",
        help="Run on sample_support_tickets.csv and print accuracy report",
    )
    parser.add_argument(
        "--rebuild", action="store_true",
        help="Force rebuild of the ChromaDB vector index from scratch",
    )
    parser.add_argument(
        "--query", type=str,
        help="Manually triage a single ticket issue text",
    )
    parser.add_argument(
        "--subject", type=str, default="Manual Test",
        help="Subject for the manual query (default: 'Manual Test')",
    )
    args = parser.parse_args()

    input_path  = SAMPLE_TICKETS_CSV if args.sample else args.input
    output_path = args.output

    print(f"\n{'='*60}")
    print("  HackerRank Orchestrate -- Support Triage Agent")
    print(f"{'='*60}")
    print(f"  Input : {input_path}")
    print(f"  Output: {output_path}")
    print(f"{'='*60}\n")

    if args.query:
        # Initialise components needed for single run
        retriever = get_retriever()
        retriever.build_index(force_rebuild=args.rebuild)

        ticket = TicketRow(
            issue=args.query,
            subject=args.subject,
            company=None,
            row_id=0,
        )
        pred = process_ticket(ticket, retriever)

        print("\n" + "=" * 60)
        print("SINGLE QUERY RESULT".center(60))
        print("=" * 60)
        print(f"Subject: {args.subject}")
        print(f"Issue:   {args.query}")
        print("-" * 60)
        print(f"Status:       {pred.status.upper()}")
        print(f"Request Type: {pred.request_type}")
        print(f"Product Area: {pred.product_area}")
        print("-" * 60)
        print(f"Response:\n{pred.response}")
        print("-" * 60)
        print(f"Justification:\n{pred.justification}")
        print("=" * 60 + "\n")
        return

    predictions = run_pipeline(
        input_csv=input_path,
        output_csv=output_path,
        force_rebuild=args.rebuild,
    )

    if args.sample:
        evaluate_against_sample(predictions)

    print(f"\n[DONE] {len(predictions)} ticket(s) -> {output_path}\n")


if __name__ == "__main__":
    main()

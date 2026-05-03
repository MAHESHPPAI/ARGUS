import csv

with open('support_tickets/output.csv', encoding='utf-8') as f:
    rows = list(csv.DictReader(f))

print(f'Total rows: {len(rows)}')
print(f'Empty responses: {sum(1 for r in rows if not r["Response"].strip())}')
print(f'Empty product areas (non-invalid): {sum(1 for r in rows if not r["Product Area"].strip() and r["Request Type"] != "invalid")}')
print(f'Markdown artifacts in responses: {sum(1 for r in rows if "[" in r["Response"] or "**" in r["Response"])}')
print(f'Empty justifications: {sum(1 for r in rows if not r["Justification"].strip())}')
print(f'Invalid status values: {sum(1 for r in rows if r["Status"] not in ["replied", "escalated"])}')
print(f'Invalid request types: {sum(1 for r in rows if r["Request Type"] not in ["product_issue", "feature_request", "bug", "invalid"])}')

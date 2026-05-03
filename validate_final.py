#!/usr/bin/env python3
"""Final validation before submission."""
import csv
import re

with open('support_tickets/output.csv', encoding='utf-8') as f:
    rows = list(csv.DictReader(f))

print("="*80)
print("FINAL SUBMISSION VALIDATION")
print("="*80)

# Check 1: Row count
print(f"\n✓ Total rows: {len(rows)} (expected: 29)")
assert len(rows) == 29, "Wrong number of rows!"

# Check 2: No empty responses
empty_responses = [i for i, r in enumerate(rows, 1) if not r['Response'].strip()]
print(f"✓ Empty responses: {len(empty_responses)}")
if empty_responses:
    print(f"  WARNING: Rows with empty responses: {empty_responses}")

# Check 3: No incomplete sentences (ends with ":." or ":")
incomplete = []
for i, r in enumerate(rows, 1):
    if re.search(r':\.?\s*$', r['Response']):
        incomplete.append((i, r['Response'][-50:]))
print(f"✓ Incomplete sentences (ends with ':'): {len(incomplete)}")
if incomplete:
    for row, snippet in incomplete:
        print(f"  Row {row}: ...{snippet}")

# Check 4: No "no information" admissions
no_info = []
patterns = [
    r'no information.*regarding',
    r'does not.*specify',
    r'documentation.*does not',
    r'not mentioned in',
]
for i, r in enumerate(rows, 1):
    for pattern in patterns:
        if re.search(pattern, r['Response'], re.I):
            no_info.append((i, pattern))
            break
print(f"✓ 'No information' admissions: {len(no_info)}")
if no_info:
    for row, pattern in no_info:
        print(f"  Row {row}: matched '{pattern}'")

# Check 5: No markdown artifacts
artifacts = []
for i, r in enumerate(rows, 1):
    if re.search(r'[\[\]`\*_]{2,}', r['Response']):
        artifacts.append(i)
print(f"✓ Markdown artifacts: {len(artifacts)}")
if artifacts:
    print(f"  Rows with artifacts: {artifacts}")

# Check 6: Minimum response length
short_responses = [(i, len(r['Response'])) for i, r in enumerate(rows, 1) 
                   if len(r['Response']) < 50 and r['Status'] != 'escalated']
print(f"✓ Short responses (<50 chars, non-escalated): {len(short_responses)}")
if short_responses:
    for row, length in short_responses:
        print(f"  Row {row}: {length} chars")

# Check 7: Empty justifications
empty_just = [i for i, r in enumerate(rows, 1) if not r['Justification'].strip()]
print(f"✓ Empty justifications: {len(empty_just)}")

# Check 8: Invalid status values
valid_status = {'replied', 'escalated'}
invalid_status = [(i, r['Status']) for i, r in enumerate(rows, 1) 
                  if r['Status'].lower() not in valid_status]
print(f"✓ Invalid status values: {len(invalid_status)}")
if invalid_status:
    for row, status in invalid_status:
        print(f"  Row {row}: '{status}'")

# Check 9: Invalid request types
valid_types = {'product_issue', 'feature_request', 'bug', 'invalid'}
invalid_types = [(i, r['Request Type']) for i, r in enumerate(rows, 1) 
                 if r['Request Type'].lower() not in valid_types]
print(f"✓ Invalid request types: {len(invalid_types)}")
if invalid_types:
    for row, rtype in invalid_types:
        print(f"  Row {row}: '{rtype}'")

# Check 10: Empty product areas (only allowed for invalid requests)
empty_areas = [(i, r['Request Type']) for i, r in enumerate(rows, 1) 
               if not r['Product Area'].strip() and r['Request Type'] != 'invalid']
print(f"✓ Empty product areas (non-invalid): {len(empty_areas)}")
if empty_areas:
    for row, rtype in empty_areas:
        print(f"  Row {row}: request_type='{rtype}'")

print("\n" + "="*80)
total_issues = (len(empty_responses) + len(incomplete) + len(no_info) + 
                len(artifacts) + len(short_responses) + len(empty_just) + 
                len(invalid_status) + len(invalid_types) + len(empty_areas))

if total_issues == 0:
    print("✅ ALL CHECKS PASSED - READY TO SUBMIT!")
else:
    print(f"⚠️  {total_issues} ISSUES FOUND - REVIEW BEFORE SUBMITTING")
print("="*80)

import csv
import re

rows = list(csv.DictReader(open("CLAIMS.csv", newline="", encoding="utf-8")))
lines = ["| id | claim | value | 95% interval |", "|---|---|---|---|"]
for r in rows:
    ci = f"{float(r['ci_low']):.4g} to {float(r['ci_high']):.4g}" if r["ci_low"] else ""
    lines.append(f"| {r['claim_id']} | {r['claim_text']} | {float(r['expected_value']):.4g} | {ci} |")
s = open("README.md", encoding="utf-8").read()
s = re.sub(r"<!--CLAIMS-->.*<!--/CLAIMS-->", "<!--CLAIMS-->\n" + "\n".join(lines) + "\n<!--/CLAIMS-->", s, flags=re.S)
open("README.md", "w", encoding="utf-8").write(s)

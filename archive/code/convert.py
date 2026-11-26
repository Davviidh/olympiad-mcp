"""Copy structured IPhO problems from the old pipeline into problems.json (new format).

    python3 convert.py ../physics-olympiad-mcp/data/ipho.json
Keeps the sample problems, replaces any problem with the same id, and skips problems
without a numeric answer (they can't be checked automatically).
"""
import json
import sys
from pathlib import Path
REJECTED = {"ipho-2010-ipho_2010_t1-1", "ipho-2010-ipho_2010_t1-3", "ipho-2011-ipho_2011_t2-2"}

src = Path(sys.argv[1])
dest = Path(__file__).parent / "problems.json"

problems = {p["id"]: p for p in json.loads(dest.read_text(encoding="utf-8"))}
added = skipped = 0

for old in json.loads(src.read_text(encoding="utf-8")):
    if old.get("answer_value") is None or not old.get("statement_en"):
        skipped += 1
        continue
    new = {
        "id": old["id"],
        "olympiad": "IPhO",
        "level": "international",
        "year": old.get("year"),
        "grade": old.get("grade") or 12,
        "topic": old.get("topic") or "mechanics",
        "difficulty": old.get("difficulty") or 4,
        "statement_en": old["statement_en"],
        "statement_hy": old.get("statement_hy") or old["statement_en"],
        "answer_value": old["answer_value"],
        "answer_unit": old.get("answer_unit") or "",
        "hints": old.get("hints") or [],
        "solution_en": old.get("solution_en") or "",
        "source_url": old.get("source_url") or "",
    }
    if new["id"] in problems or new["id"] in REJECTED:
        continue  # never overwrite checked or rejected problems
    problems[new["id"]] = new
    added += 1

dest.write_text(json.dumps(list(problems.values()), ensure_ascii=False, indent=2), encoding="utf-8")
print(f"added {added}, skipped {skipped} (no numeric answer). problems.json now has {len(problems)} problems")

"""Lookup eval: does find_problem find a problem from what a user might paste? No LLM, free, takes seconds.

    python3 lookup_eval.py

Every problem in the database is searched for with 5 versions of its text. A case passes if the right
problem is first AND its score is above 0.6 (the level the agent is told means "the same problem").
Problems NOT in the database (data/lookup_not_in_db.json) must NOT score above 0.6.
For changed numbers, find_problem must also report the new numbers (numbers_only_in_text).
"""
import json
import re

import tools

FOUND = 0.6


def wilson(k, n, z=1.96):
    """95% interval for k out of n (same as eval.py; copied so this file needs no API libraries)."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def words(text):
    return text.split()


def change_numbers(text):
    """Every number times 1.3 (rounded), like a user who changed the data."""
    return re.sub(r"\d+(?:\.\d+)?", lambda m: f"{float(m.group()) * 1.3:.3g}", text)


VERSIONS = {
    "start (first 60 words)": lambda s: " ".join(words(s)[:60]),
    "middle (60 words)": lambda s: " ".join(words(s)[len(words(s)) // 2:len(words(s)) // 2 + 60]),
    "start, numbers changed": lambda s: change_numbers(" ".join(words(s)[:60])),
    "start, every 3rd word dropped": lambda s: " ".join(w for i, w in enumerate(words(s)[:90]) if i % 3 != 2),
    "short (first 15 words)": lambda s: " ".join(words(s)[:15]),
}


def main():
    problems = [p for p in tools.PROBLEMS if p.get("statement_en")]
    print(f"{len(problems)} problems, {len(VERSIONS)} versions each\n")
    print(f"{'version':32s} {'found':>9s} {'pass':>5s} {'95% interval':>13s}")
    failures = []
    for name, make in VERSIONS.items():
        ok = 0
        for p in problems:
            query = make(p["statement_en"])
            top = tools.find_problem(query, limit=1)[0]
            passed = top.get("id") == p["id"] and top.get("score", 0) > FOUND
            changed = tools._numbers(query) - tools._numbers(p["statement_en"])
            if passed and "numbers changed" in name and changed:
                passed = bool(top["numbers_only_in_text"])        # the agent must see the numbers changed
            ok += passed
            if not passed:
                failures.append((name, p["id"], top.get("id"), top.get("score")))
        lo, hi = wilson(ok, len(problems))
        print(f"{name:32s} {ok:4d}/{len(problems):<4d} {ok / len(problems):5.0%}   {lo:.0%}-{hi:.0%}")

    negatives = json.load(open(tools.config.FOLDER / "data" / "lookup_not_in_db.json", encoding="utf-8"))
    false = [(n["source"], *[tools.find_problem(n["text"], limit=1)[0].get(k) for k in ("id", "score")])
             for n in negatives]
    false = [f for f in false if (f[2] or 0) > FOUND]
    print(f"{'not in database: wrongly found':32s} {len(false):4d}/{len(negatives):<4d}")

    if failures or false:
        print("\nfailures (version, problem, top match, score):")
        for f in failures + false:
            print("  ", f)


if __name__ == "__main__":
    main()

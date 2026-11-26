"""Build data/problems_built.json: ONE item per IPhO problem (full statement, once) with a list of
the parts that have a single numeric answer.

    python3 build_data.py --only 2015_T3      # test on one problem
    python3 build_data.py                     # all problems

It reads the problem and solution texts made by the old pipeline (extract.py in physics-olympiad-mcp)
and writes data/problems_built.json. data/problems.json is NOT changed: copy problems over by hand
after checking them, so fixes made by hand are never overwritten.

For each problem an LLM reads the problem + official solution and lists the numeric parts,
each with an EXACT line copied from the solution. A part is kept only if:
  1. the number appears in the official solution text   (no invented answers)
  2. the number is in the model's quote                 (the model points at the right place)
  3. the unit is one that pint can read                  (so check_answer can grade it)
The stored quote is the REAL solution line with the number. A part label that is not written
exactly like that in the problem only gets a warning (the question text is sent too).
Rejected parts go to data/rejected_parts.json with the reason. Nothing else is changed.
"""
import argparse
import collections
import difflib
import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
MODEL = "openai/gpt-4.1-mini"
TEXT_DIR = Path("../physics-olympiad-mcp/raw/ipho_all/text")
MANIFEST = Path("../physics-olympiad-mcp/raw/ipho_all/manifest.json")
OUT = Path(__file__).parent / "data" / "problems_built.json"
REJECTED = Path(__file__).parent / "data" / "rejected_parts.json"
TOPICS = ["mechanics", "thermo", "electro", "optics", "waves", "modern"]

SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["parts"],
    "properties": {"parts": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "required": ["part", "quantity", "question", "topic", "answer_value", "answer_unit", "quote"],
        "properties": {
            "part": {"type": "string", "description": "label exactly as written in the problem, e.g. A3, 2.1, 1.4"},
            "quantity": {"type": "string", "description": "symbol of the asked quantity, e.g. Q, v, H"},
            "question": {"type": "string", "description": "what is asked, under 15 words, WITHOUT the answer"},
            "topic": {"type": "string", "enum": TOPICS},
            "answer_value": {"type": "number", "description": "the official final number, as written in the solution"},
            "answer_unit": {"type": "string", "description": "unit readable by Python pint: m/s, MeV, W/m^3, ohm, deg, kg/m^3 ... ; '' if dimensionless"},
            "quote": {"type": "string", "description": "the line of the SOLUTION text containing the final number, copied exactly"},
        }}}},
}

PROMPT = """Below are the PROBLEM text and the official SOLUTION text of one physics olympiad problem.
List every part whose OFFICIAL final answer in the solution is a number.
- If one part asks for two or three numbers, give one entry per number (same part label, different quantity).
- Skip parts whose answer is a formula, a sketch, a proof, a yes/no, or a range.
- Do not solve anything yourself: take every answer from the solution text.
- quote must be copied character for character from the SOLUTION text.

PROBLEM:
-----
{problem}
-----

SOLUTION:
-----
{solution}
-----"""


def clean(text: str) -> str:
    return re.sub(r"=== page \d+ ===\n?", "", text).strip()


def norm(s: str) -> str:
    """ignore spaces and power formatting: '× 10^26' and '× 1026' compare equal"""
    return re.sub(r"[\s^{}]", "", s).replace("−", "-")


def sig_digits(x: float) -> int:
    return len(f"{abs(x):.6e}".split("e")[0].replace(".", "").rstrip("0"))


def number_in(value: float, text: str) -> bool:
    """value, rounded to its own significant digits (at least 2), appears in text"""
    if value == 0:
        return False
    n = max(2, min(sig_digits(value), 4))
    target = f"{abs(value):.{n-1}e}".split("e")[0]
    for tok in re.findall(r"\d+(?:[.,]\d+)?", text):
        t = float(tok.replace(",", "."))
        if t and sig_digits(t) >= n and f"{t:.{n-1}e}".split("e")[0] == target:
            return True
    return False


def solution_line(value: float, quote: str, solution: str) -> str:
    """The real solution line that contains the number (the one most similar to the model's quote)."""
    lines = [l.strip() for l in solution.splitlines() if number_in(value, l)]
    if not lines:
        return ""
    return max(lines, key=lambda l: difflib.SequenceMatcher(None, norm(l), norm(quote)).ratio())


def unit_ok(unit: str) -> bool:
    """True if pint can read the unit ('' means dimensionless)."""
    import pint
    global _UREG
    try:
        _UREG
    except NameError:
        _UREG = pint.UnitRegistry()
    try:
        _UREG.Unit(unit)
        return True
    except Exception:
        return False


def check(part: dict, problem: str, solution: str) -> tuple[str | None, str | None]:
    """Returns (reason to reject, warning). The number must appear in the official solution
    (strict significant-digit match: 0 of 303 wrong test answers passed) and in the model's quote."""
    if not number_in(part["answer_value"], solution):
        return "answer not in solution", None
    if not number_in(part["answer_value"], part["quote"]):
        return "answer not in quote", None
    if not unit_ok(part["answer_unit"]):
        return f"unit not readable: {part['answer_unit']!r}", None
    warning = None
    if not re.search(r"(?<![\w.])" + re.escape(part["part"]) + r"(?![\w])", problem):
        warning = "part label not written like this in the problem"
    return None, warning


def parse_reply(text: str) -> list:
    """Parse the model's JSON. LaTeX like \\upsilon or \\mu is not valid JSON, so first double
    every backslash that does not start a valid JSON escape. Raises ValueError if still unreadable."""
    try:
        return json.loads(text)["parts"]
    except json.JSONDecodeError:
        pass
    def fix(m):  # read each backslash sequence once, left to right
        seq = m.group(1)
        valid = seq in '"\\/bfnrt' or (seq.startswith("u") and len(seq) == 5)
        return m.group(0) if valid else "\\\\" + seq
    repaired = re.sub(r'\\(u[0-9a-fA-F]{4}|.)', fix, text, flags=re.S)
    try:
        return json.loads(repaired)["parts"]
    except (json.JSONDecodeError, KeyError) as e:
        raise ValueError(str(e)) from None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="e.g. 2015_T3 or 2015")
    a = ap.parse_args()

    llm = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
    manifest = json.loads(MANIFEST.read_text())
    problems, rejected, cost = [], [], 0.0

    for pfile in sorted(TEXT_DIR.glob("IPhO_*_T?.txt")):
        if a.only and a.only not in pfile.stem:
            continue
        sfile = pfile.with_name(pfile.stem + "_sol.txt")
        if not sfile.exists():
            continue
        problem, solution = clean(pfile.read_text()), clean(sfile.read_text())
        r = llm.chat.completions.create(
            model=MODEL, temperature=0, max_tokens=8000, extra_body={"usage": {"include": True}},
            messages=[{"role": "user", "content": PROMPT.format(problem=problem, solution=solution)}],
            response_format={"type": "json_schema", "json_schema": {"name": "parts", "strict": True, "schema": SCHEMA}})
        cost += float((getattr(r.usage, "model_extra", None) or {}).get("cost") or 0)
        try:
            found = parse_reply(r.choices[0].message.content)
        except ValueError as e:
            print(f"{pfile.stem}: unreadable reply, skipped ({e})")
            rejected.append({"problem": pfile.stem, "reason": f"unreadable reply: {e}"})
            continue

        kept = []
        for p in found:
            reason, warning = check(p, problem, solution)
            if reason:
                rejected.append({"problem": pfile.stem, **p, "reason": reason})
                continue
            p["quote"] = solution_line(p["answer_value"], p["quote"], solution) or p["quote"]
            p["warning"] = warning
            kept.append(p)

        # a part label that occurs twice (two numbers asked) gets the quantity added: "C1 (H)"
        unique = {}                                   # the same part + same number listed twice -> keep one
        for p in kept:
            unique.setdefault((p["part"], p["answer_value"]), p)
        kept = list(unique.values())
        counts = collections.Counter(p["part"] for p in kept)
        parts, seen = [], collections.Counter()
        for p in kept:
            label = p["part"] if counts[p["part"]] == 1 else f"{p['part']} ({p['quantity']})"
            seen[label] += 1
            if seen[label] > 1:
                label = f"{label} #{seen[label]}"
            part = {"part": label, "question": p["question"], "answer_value": p["answer_value"],
                    "answer_unit": p["answer_unit"], "quote": p["quote"]}
            if p["warning"]:
                part["warning"] = p["warning"]
            if number_in(p["answer_value"], problem):   # e.g. "if you could not find it, use tau = 3.2 s"
                part["answer_in_statement"] = True      # eval.py does not grade these
            parts.append(part)
        print(f"{pfile.stem}: {len(found)} numeric parts found, {len(parts)} verified   (cost so far ${cost:.4f})")
        if not parts:
            continue

        year = int(re.search(r"(\d{4})", pfile.stem).group(1))
        topic = collections.Counter(p["topic"] for p in kept).most_common(1)[0][0]
        problems.append({
            "id": "ipho-" + pfile.stem[5:].lower(),          # e.g. ipho-2015_t3
            "olympiad": "IPhO", "level": "international", "year": year, "grade": 12,
            "topic": topic, "difficulty": 4,
            "statement_en": problem, "statement_hy": "", "hints": [],
            "source_url": manifest.get(pfile.stem + ".pdf", {}).get("url", ""),
            "verified": True, "parts": parts,
        })

    OUT.write_text(json.dumps(problems, ensure_ascii=False, indent=2))
    REJECTED.write_text(json.dumps(rejected, ensure_ascii=False, indent=2))
    n_parts = sum(len(p["parts"]) for p in problems)
    print(f"\n{len(problems)} problems with {n_parts} verified parts -> {OUT}")
    print(f"{len(rejected)} rejected parts -> data/rejected_parts.json   total cost ${cost:.4f}")


if __name__ == "__main__":
    main()

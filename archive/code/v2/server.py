import json
from pathlib import Path
from typing import Literal
import math
import pint
import re

from sympy import Eq, Symbol, solve, sqrt, sin, cos, tan, exp, log, pi
from sympy.parsing.sympy_parser import parse_expr

FUNCTIONS = {"sqrt": sqrt, "sin": sin, "cos": cos, "tan": tan, "exp": exp, "log": log, "pi": pi}
SAFE = re.compile(r"^[A-Za-z0-9_+\-*/^().=\s]*$")
ureg = pint.UnitRegistry()

from mcp.server.mcpserver import MCPServer

# 1. load the problems from the JSON file
PROBLEMS = json.loads((Path(__file__).parent / "problems.json").read_text(encoding="utf-8"))

# 2. create the server
mcp = MCPServer("physics-olympiad")


# 3. one tool: give the model a problem by its id
@mcp.tool()
def get_problem(problem_id: str, lang: Literal["hy", "en"] = "en") -> dict:
    """Get the full statement of one problem in Armenian ('hy') or English ('en').
    Never contains the answer."""
    for p in PROBLEMS:
        if p["id"] == problem_id:
            return {"id": p["id"], "statement": p[f"statement_{lang}"]}
    return {"error": f"no problem with id {problem_id}"}

@mcp.tool()
def search_problems(
    topic: Literal["mechanics", "thermo", "electro", "optics", "waves", "modern"] | None = None,
    level: Literal["regional", "republican", "international"] | None = None,
    grade: int | None = None,
    difficulty: int | None = None,
    year: int | None = None,
    limit: int = 5,
) -> list[dict]:
    """Search olympiad problems. All filters are optional.
    difficulty is 1 (easy) to 5 (very hard).
    Returns ids and short info, not the full statement. Use get_problem to read one."""
    found = []
    for p in PROBLEMS:
        if topic and p["topic"] != topic:
            continue
        if level and p["level"] != level:
            continue
        if grade and p["grade"] != grade:
            continue
        if difficulty and p["difficulty"] != difficulty:
            continue
        if year and p["year"] != year:
            continue
        found.append({"id": p["id"], "level": p["level"], "year": p["year"],
                      "grade": p["grade"], "topic": p["topic"], "difficulty": p["difficulty"]})
    if not found:
        return [{"message": "No problems match these filters. Try removing a filter."}]
    return found[:limit]


STOP_WORDS = {"that", "this", "with", "from", "into", "what", "which", "when", "where", "their", "there",
              "find", "calculate", "determine", "given", "value", "following", "problem", "assume", "show"}


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[^\W\d_]{4,}", text.lower()) if w not in STOP_WORDS}


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", text))


@mcp.tool()
def find_problem(text: str, limit: int = 3) -> list[dict]:
    """Find a problem in the database from its text (for example a problem the user pasted).
    Returns the best matches with a score from 0 to 1. A score above about 0.6 is probably the
    same problem: read it with get_problem and COMPARE THE GIVEN NUMBERS. If the user's numbers
    differ (numbers_only_in_text), the official answer does not apply: use the method, recompute.
    No good match: the problem is new, so solve it yourself with the math tools."""
    query_words, query_numbers = _words(text), _numbers(text)
    if not query_words:
        return [{"message": "The text has no words to search for."}]
    matches = []
    for p in PROBLEMS:
        statement = p.get("statement_en") or ""
        words = _words(statement)
        score = len(query_words & words) / len(query_words)
        if score >= 0.2:
            numbers = _numbers(statement)
            matches.append({
                "id": p["id"], "score": round(score, 2), "olympiad": p.get("olympiad"), "year": p.get("year"),
                "title": statement.strip().splitlines()[0][:80] if statement.strip() else "",
                "numbers_in_both": sorted(query_numbers & numbers)[:10],
                "numbers_only_in_text": sorted(query_numbers - numbers)[:10],
            })
    matches.sort(key=lambda m: -m["score"])
    if not matches:
        return [{"message": "No similar problem in the database. Solve it with the math tools."}]
    return matches[:max(1, min(limit, 10))]


@mcp.tool()
def get_hint(problem_id: str, level: int = 1) -> dict:
    """Get one hint for a problem. level 1 is the smallest nudge; ask for level 2, 3...
    only if the student is still stuck. Use this instead of giving the solution."""
    for p in PROBLEMS:
        if p["id"] == problem_id:
            hints = p.get("hints", [])
            if not hints:
                return {"error": "no hints for this problem"}
            level = max(1, min(level, len(hints)))
            return {"level": level, "of": len(hints), "hint": hints[level - 1]}
    return {"error": f"no problem with id {problem_id}"}

@mcp.tool()
def get_solution(problem_id: str) -> dict:
    """Get the official solution and answer of a problem.
    Only use this if the student explicitly asks for the full solution, or to compare
    the student's solution with the official one. When tutoring, do NOT show it to
    the student unless they ask for it."""
    for p in PROBLEMS:
        if p["id"] == problem_id:
            if p.get("parts"):   # olympiad problems: the official final answer of each part
                return {
                    "parts": [{"part": t["part"], "question": t["question"], "answer_value": t["answer_value"],
                               "answer_unit": t["answer_unit"], "official_line": t.get("quote", "")}
                              for t in p["parts"]],
                    "note": "Only the official final answers are stored, not the full worked solution.",
                    "source_url": p.get("source_url", ""),
                }
            return {
                "solution": p.get("solution_en", "no solution stored"),
                "answer_value": p.get("answer_value"),
                "answer_unit": p.get("answer_unit"),
            }
    return {"error": f"no problem with id {problem_id}"}

@mcp.tool()
def check_answer(problem_id: str, value: float, unit: str, part: str | None = None) -> dict:
    """Check a student's numeric answer against the official one.
    For problems with several parts, give the part label (e.g. "A3").
    Units are converted automatically (e.g. km/h vs m/s) unless the problem asks for a
    specific unit. 2% tolerance. Says only correct or incorrect, never the official value."""
    for p in PROBLEMS:
        if p["id"] == problem_id:
            # 0. find the official answer: of one part, or of the whole problem
            if p.get("parts"):
                match = [t for t in p["parts"] if t["part"] == part]
                if not match:
                    return {"error": f"this problem has parts {[t['part'] for t in p['parts']]}; pass one as 'part'"}
                ref_value, ref_unit = match[0]["answer_value"], match[0]["answer_unit"]
            else:
                ref_value, ref_unit = p["answer_value"], p["answer_unit"]

            try:
                given = ureg.Quantity(value, unit)
                expected_unit = ureg.Unit(ref_unit)
            except Exception as e:
                return {"correct": False, "reason": f"unknown unit: {e}"}

            # 1. wrong kind of quantity (e.g. a mass instead of a speed)
            if given.dimensionality != expected_unit.dimensionality:
                return {"correct": False,
                        "reason": f"wrong kind of quantity: you gave {given.dimensionality}, "
                                  f"expected {expected_unit.dimensionality}"}

            # 2. right quantity, but the problem demands a specific unit
            required = p.get("required_unit")
            if required and ureg.Unit(unit) != ureg.Unit(required):
                return {"correct": False, "reason": f"the problem asks for the answer in {required}"}

            # 3. compare the value
            converted = given.to(expected_unit).magnitude
                        # tolerance: at least 2%, or the rounding of the official value (1.7e29 means 1.65e29..1.75e29)
            ref = ref_value
            digits = len(f"{abs(ref):.6e}".split("e")[0].replace(".", "").rstrip("0"))
            half_unit = 0.5 * 10 ** (math.floor(math.log10(abs(ref))) - digits + 1)
            tol = max(0.02, 1.01 * half_unit / abs(ref))
            return {"correct": math.isclose(converted, ref, rel_tol=tol)}
    return {"error": f"no problem with id {problem_id}"}

@mcp.tool()
def sympy_solve(equations: list[str], unknowns: list[str]) -> dict:
    """Solve equations symbolically. Example: equations=["m*g*h = m*v^2/2"], unknowns=["v"].
    Use * for multiplication and ^ for powers. All other names are treated as positive
    physical parameters. Use this instead of doing algebra in your head."""
    # 1. safety: only allow math characters
    for text in equations + unknowns:
        if not SAFE.match(text) or "__" in text or re.search(r"[A-Za-z_]\s*\.", text):
            return {"error": "only letters, digits, spaces and + - * / ^ ( ) = are allowed"}

    try:
        # 2. every name becomes a symbol; parameters are positive, unknowns are real
        names = set(re.findall(r"[A-Za-z_]\w*", " ".join(equations))) - set(FUNCTIONS)
        symbols = {n: Symbol(n, positive=True) for n in names}
        for u in unknowns:
            symbols[u] = Symbol(u, real=True)
        local = {**FUNCTIONS, **symbols}

        # 3. turn each "left = right" into a sympy equation
        eqs = []
        for e in equations:
            left, right = e.replace("^", "**").split("=")
            eqs.append(Eq(parse_expr(left, local_dict=local), parse_expr(right, local_dict=local)))

        # 4. solve
        solutions = solve(eqs, [symbols[u] for u in unknowns], dict=True)
        return {"solutions": [{str(k): str(v) for k, v in s.items()} for s in solutions]}
    except Exception as e:
        return {"error": str(e)}

@mcp.tool()
def evaluate(expression: str, values: dict[str, float]) -> dict:
    """Calculate a number from an expression, using SI values.
    Example: expression="sqrt(2*g*h)", values={"g": 9.8, "h": 20}.
    Use this instead of doing arithmetic in your head."""
    if not SAFE.match(expression) or "__" in expression or re.search(r"[A-Za-z_]\s*\.", expression):
        return {"error": "only letters, digits, spaces and + - * / ^ ( ) are allowed"}
    try:
        symbols = {name: Symbol(name) for name in values}
        expr = parse_expr(expression.replace("^", "**"), local_dict={**FUNCTIONS, **symbols})
        result = expr.subs({symbols[name]: v for name, v in values.items()})

        missing = sorted(str(s) for s in result.free_symbols)
        if missing:
            return {"error": f"missing values for: {', '.join(missing)}"}
        return {"value": float(result.evalf())}
    except Exception as e:
        return {"error": str(e)}

@mcp.tool()
def convert_units(value: float, from_unit: str, to_unit: str) -> dict:
    """Convert a value between units, e.g. value=15, from_unit="cm", to_unit="m".
    Use this to convert all given data to SI before calculating."""
    try:
        q = ureg.Quantity(value, from_unit).to(to_unit)
        return {"value": float(q.magnitude), "unit": to_unit}
    except Exception as e:
        return {"error": str(e)}

# 4. start the server
if __name__ == "__main__":
    mcp.run()
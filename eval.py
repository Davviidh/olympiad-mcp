"""The eval: how well do models solve the problems, with and without the math tools?

    python3 eval.py --limit 3                                          quick test
    python3 eval.py --models openai/gpt-4o-mini,openai/gpt-4.1-mini    compare models
    python3 eval.py --budget 5                                         allow more spending

The model sees the problem and ONLY the math tools (no hints, no solutions, no web), so it can't
cheat. This script grades every part with tools.check_answer. Each run is saved right away, so a
stopped eval resumes where it was. Parts marked answer_in_statement or uncertain are not graded.
"""
import argparse
import csv
import datetime
import json
import os
import time

import config
import tools
from agent import make_client, run_agent

SYSTEM = """Today's date is {date}. Solve the physics problem.
{tool_rule}
Work in SI units and use exactly the values given in the problem.
End your reply with exactly one FINAL_ANSWER line, in the format the user asks for.
If only one answer is asked: FINAL_ANSWER: {{"value": <number>, "unit": "<unit, e.g. m/s>"}}"""

FIELDS = ["model", "problem_id", "part", "tools", "correct", "answer", "official", "steps", "tool_calls",
          "prompt_tokens", "cost", "seconds", "end", "nudged", "error"]


def targets(p: dict) -> list[dict]:
    """The answers to grade: the problem's parts (except unreliable ones), or its single answer."""
    if "parts" in p:          # an olympiad problem (possibly with no gradable parts left)
        return [t for t in p["parts"] if not t.get("answer_in_statement") and not t.get("uncertain")]
    if p.get("answer_value") is None:
        return []
    return [{"part": "", "question": "", "answer_value": p["answer_value"], "answer_unit": p["answer_unit"]}]


def user_message(p: dict) -> str:
    if not p.get("parts"):
        return p["statement_en"]
    asked = targets(p)
    lines = "\n".join('- "' + t["part"] + '": ' + t["question"] for t in asked)
    example = ", ".join('"' + t["part"] + '": {"value": <number>, "unit": "<unit>"}' for t in asked[:2])
    return (p["statement_en"] + "\n\n=====\nGive numeric answers for these parts:\n" + lines
            + "\n\nEnd with ONE line with all of them:\nFINAL_ANSWER: {" + example + ", ...}")


def parse_final(text: str):
    """The JSON object after the last 'FINAL_ANSWER:', or None."""
    i = (text or "").rfind("FINAL_ANSWER:")
    j = text.find("{", i) if i >= 0 else -1
    if j < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[j:])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def read_answer(d) -> dict | None:
    try:
        return {"value": float(d["value"]), "unit": str(d.get("unit", ""))}
    except (TypeError, KeyError, ValueError):
        return None


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for k right out of n (Wilson score interval)."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def summary(rows: list[dict]) -> None:
    """Per model and tool setting: right / wrong / no answer, pass rate with its 95% interval, cost."""
    print(f"{'model':28s} {'tools':6s} {'right':>5s} {'wrong':>5s} {'none':>5s} {'pass':>5s} "
          f"{'95% interval':>13s} {'tokens':>7s} {'cost':>8s}")
    for model in dict.fromkeys(r["model"] for r in rows):
        for tools_on in ("False", "True"):
            g = [r for r in rows if r["model"] == model and str(r["tools"]) == tools_on]
            if not g:
                continue
            right = sum(str(r["correct"]) == "True" for r in g)
            none = sum(1 for r in g if not r["answer"])
            low, high = wilson(right, len(g))
            per_run = {r["problem_id"]: (float(r["cost"] or 0), int(r["prompt_tokens"] or 0)) for r in g}
            cost = sum(c for c, _ in per_run.values())
            tokens = sum(t for _, t in per_run.values()) / len(per_run)
            print(f"{model[:28]:28s} {tools_on:6s} {right:5d} {len(g) - right - none:5d} {none:5d} "
                  f"{100 * right / len(g):4.0f}% {f'{100 * low:.0f}-{100 * high:.0f}%':>13s} "
                  f"{tokens:7.0f} {'$' + format(cost, '.3f'):>8s}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=config.DEFAULT_MODEL, help="comma-separated OpenRouter model ids")
    ap.add_argument("--limit", type=int, default=0, help="only the first N problems (0 = all)")
    ap.add_argument("--include-samples", action="store_true")
    ap.add_argument("--out", default=str(config.RESULTS_DIR / "results.csv"), help="an existing file is resumed")
    ap.add_argument("--budget", type=float, default=config.BUDGET_USD, help="stop at this many dollars")
    a = ap.parse_args()

    problems = [p for p in tools.PROBLEMS
                if targets(p) and (a.include_samples or not p["id"].startswith("sample"))]
    if a.limit:
        problems = problems[:a.limit]

    # resume: runs already in the results file are skipped
    rows = list(csv.DictReader(open(a.out, encoding="utf-8"))) if os.path.exists(a.out) else []
    done = {(r["model"], r["problem_id"], str(r["tools"])) for r in rows}
    spent = sum({(r["model"], r["problem_id"], str(r["tools"])): float(r["cost"] or 0) for r in rows}.values())
    if rows:
        print(f"resuming {a.out}: {len(done)} runs done, ${spent:.3f} spent")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    new_file = not os.path.exists(a.out)
    out = open(a.out, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(out, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()
    transcripts = open(a.out.replace(".csv", "_transcripts.jsonl"), "a", encoding="utf-8")

    client = make_client()
    for model in a.models.split(","):
        for p in problems:
            for use_tools in (False, True):
                if (model, p["id"], str(use_tools)) in done:
                    continue
                if spent >= a.budget:
                    print(f"\nbudget of ${a.budget} reached (${spent:.3f}). Run again with a higher --budget to go on.")
                    summary(rows)
                    return
                parts, t0 = targets(p), time.time()
                rule = ("Use the tools for algebra and arithmetic, one tool call at a time." if use_tools
                        else "You have no tools: do the algebra and arithmetic yourself.")
                try:
                    run = run_agent(client, user_message(p), model=model,
                                    tool_names=tools.MATH_TOOLS if use_tools else (), use_skills=False,
                                    system=SYSTEM.format(date=datetime.date.today(), tool_rule=rule),
                                    max_steps=config.MAX_STEPS + 3 * (len(parts) - 1), answer_line="FINAL_ANSWER")
                    error = ""
                except Exception as e:          # one failed run must not stop the whole eval
                    run, error = {"text": "", "steps": 0, "tool_calls": 0, "prompt_tokens": 0, "cost": 0.0,
                                  "end": "error", "nudged": False, "messages": []}, str(e)[:200]
                spent += run["cost"]
                final = parse_final(run["text"]) or {}
                for t in parts:
                    answer = read_answer(final.get(t["part"]) if t["part"] else final)
                    correct = False
                    if answer:
                        result = tools.check_answer(p["id"], answer["value"], answer["unit"], t["part"] or None)
                        correct = bool(result.get("correct"))
                    row = {"model": model, "problem_id": p["id"], "part": t["part"], "tools": use_tools,
                           "correct": correct, "answer": f"{answer['value']} {answer['unit']}" if answer else "",
                           "official": f"{t['answer_value']} {t['answer_unit']}", "steps": run["steps"],
                           "tool_calls": run["tool_calls"], "prompt_tokens": run["prompt_tokens"],
                           "cost": round(run["cost"], 6), "seconds": round(time.time() - t0, 1),
                           "end": run["end"], "nudged": run["nudged"], "error": error}
                    rows.append(row)
                    writer.writerow(row)
                    print(f"{'OK ' if correct else 'BAD'} {model.split('/')[-1]:14s} {p['id']:14s} {t['part']:10s} "
                          f"tools={use_tools!s:5s} answer={row['answer'] or '-':20s} official={row['official']}")
                transcripts.write(json.dumps({"model": model, "problem_id": p["id"], "tools": use_tools,
                                              "messages": run["messages"]}, ensure_ascii=False, default=str) + "\n")
                out.flush()
                transcripts.flush()          # saved after every run: stopping loses nothing
    out.close()
    transcripts.close()
    print(f"\nproblems: {len(problems)}, results in {a.out}, spent ${spent:.3f}")
    summary(rows)


if __name__ == "__main__":
    main()

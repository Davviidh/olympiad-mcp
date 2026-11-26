"""Eval: how well does a model solve the problems - with and without math tools,
in English and in Armenian?

    python3 eval.py --model openai/gpt-4o-mini --limit 5      # quick test
    python3 eval.py --model openai/gpt-4o-mini                # all problems

The model gets ONLY the math tools (no hints, no solution, no check_answer), so it
can't cheat. Grading is done by this script, with the server's check_answer tool.
Results go to results.csv.
"""
import argparse
import asyncio
import csv
import datetime
import json
import os
import re
import sys
import time

from dotenv import load_dotenv
from mcp import Client, StdioServerParameters
from openai import OpenAI

load_dotenv()
llm = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])

MATH_TOOLS = {"sympy_solve", "evaluate", "convert_units"}
MAX_TURNS = 10            # per problem; +3 for every extra part

SYSTEM = """Today's date is {date}. Solve the physics problem.
{tool_rule}
Work in SI units and use exactly the values given in the problem.
End your reply with exactly one FINAL_ANSWER line, in the format the user asks for.
If only one answer is asked: FINAL_ANSWER: {{"value": <number>, "unit": "<unit, e.g. m/s>"}}"""


def parse_final(text: str):
    """Read the JSON object after the last 'FINAL_ANSWER:'. Returns a dict or None."""
    i = (text or "").rfind("FINAL_ANSWER:")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[j:])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def read_answer(d) -> dict | None:
    """{"value": .., "unit": ..} -> clean dict, or None"""
    try:
        return {"value": float(d["value"]), "unit": str(d.get("unit", ""))}
    except (TypeError, KeyError, ValueError):
        return None


def targets(p: dict) -> list[dict]:
    """The answers to grade for one problem: its parts, or the single answer of an old-style item."""
    if p.get("parts"):   # parts whose answer is already written in the statement are not graded
        return [t for t in p["parts"] if not t.get("answer_in_statement")]
    return [{"part": "", "question": "", "answer_value": p["answer_value"], "answer_unit": p["answer_unit"]}]


def user_message(p: dict, statement: str) -> str:
    if not p.get("parts"):
        return statement
    asked = targets(p)
    lines = "\n".join('- "' + t["part"] + '": ' + t["question"] for t in asked)
    example = ", ".join('"' + t["part"] + '": {"value": <number>, "unit": "<unit>"}' for t in asked[:2])
    return (f"{statement}\n\n=====\nGive numeric answers for these parts:\n{lines}\n\n"
            f"End with ONE line with all of them:\nFINAL_ANSWER: {{{example}, ...}}")


async def solve(client, model: str, statement: str, tools: list, max_turns: int = MAX_TURNS) -> dict:
    """One agent run. Returns the final text, statistics and the whole conversation."""
    rule = ("Use the tools for algebra and arithmetic, one tool call at a time." if tools
            else "You have no tools: do the algebra and arithmetic yourself.")
    messages = [{"role": "system", "content": SYSTEM.format(date=datetime.date.today(), tool_rule=rule)},
                {"role": "user", "content": statement}]
    stats = {"prompt_tokens": 0, "tool_calls": 0, "text": "", "end": "", "nudged": False}

    def ask(use_tools: bool):
        kwargs = dict(model=model, messages=messages, max_tokens=4000, temperature=0)
        if use_tools:
            kwargs.update(tools=tools, parallel_tool_calls=False)
        response = llm.chat.completions.create(**kwargs)
        stats["prompt_tokens"] += response.usage.prompt_tokens
        choice = response.choices[0]
        messages.append(choice.message.model_dump(exclude_none=True))
        return choice

    for _ in range(max_turns):
        choice = ask(bool(tools))
        msg = choice.message

        if not msg.tool_calls:
            stats["text"] = msg.content or ""
            stats["end"] = choice.finish_reason            # "stop" or "length" (= cut off)
            # fix 2: the model stopped without the answer line -> remind it once
            if "FINAL_ANSWER" not in stats["text"] and not stats["nudged"]:
                stats["nudged"] = True
                messages.append({"role": "user", "content":
                                 "Continue and finish the solution. End with the FINAL_ANSWER line."})
                continue
            break

        for i, call in enumerate(msg.tool_calls):
            if i > 0:
                text = "skipped: call one tool at a time and wait for its result"
            else:
                stats["tool_calls"] += 1
                result = await client.call_tool(call.function.name, json.loads(call.function.arguments))
                text = result.content[0].text if result.content else "[]"
            messages.append({"role": "tool", "tool_call_id": call.id, "content": text})
    else:
        # fix 1: turn limit reached -> no more tools, ask for the answer now
        stats["end"] = "turn limit"
        messages.append({"role": "user", "content":
                         "Stop using tools. Give your best final answer now, ending with the FINAL_ANSWER line."})
        stats["text"] = ask(False).message.content or ""

    stats["messages"] = messages
    return stats


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/gpt-4o-mini")
    ap.add_argument("--limit", type=int, default=0, help="max number of problems (0 = all)")
    ap.add_argument("--langs", default="en,hy")
    ap.add_argument("--include-samples", action="store_true")
    a = ap.parse_args()

    problems = [p for p in json.load(open("problems.json", encoding="utf-8"))
                if ((p.get("parts") and targets(p)) or p.get("answer_value") is not None)
                and (a.include_samples or not p["id"].startswith("sample"))]
    if a.limit:
        problems = problems[:a.limit]

    server = StdioServerParameters(command=sys.executable, args=["server.py"])
    async with Client(server) as client:
        math_tools = [{"type": "function", "function": {"name": t.name, "description": t.description,
                                                        "parameters": t.input_schema}}
                      for t in (await client.list_tools()).tools if t.name in MATH_TOOLS]
        rows = []
        for p in problems:
            for lang in a.langs.split(","):
                statement = p.get(f"statement_{lang}")
                if not statement:
                    continue
                for use_tools in (False, True):
                    t0 = time.time()
                    parts = targets(p)
                    try:
                        out = await solve(client, a.model, user_message(p, statement),
                                          math_tools if use_tools else [],
                                          max_turns=MAX_TURNS + 3 * (len(parts) - 1))
                    except Exception as e:  # one failed run must not stop the whole eval
                        out = {"prompt_tokens": 0, "tool_calls": 0, "text": "", "error": str(e), "end": "error"}
                    final = parse_final(out["text"])
                    for t in parts:
                        raw = (final or {}).get(t["part"]) if t["part"] else final
                        answer = read_answer(raw)
                        correct = False
                        if answer:  # grade with the server's own check_answer tool
                            args = {"problem_id": p["id"], **answer}
                            if t["part"]:
                                args["part"] = t["part"]
                            r = await client.call_tool("check_answer", args)
                            correct = bool(json.loads(r.content[0].text).get("correct"))
                        rows.append({"problem_id": p["id"], "part": t["part"], "lang": lang, "tools": use_tools,
                                     "correct": correct,
                                     "answer": f"{answer['value']} {answer['unit']}" if answer else "",
                                     "official": f"{t['answer_value']} {t['answer_unit']}",
                                     "prompt_tokens": out["prompt_tokens"], "tool_calls": out["tool_calls"],
                                     "seconds": round(time.time() - t0, 1), "error": out.get("error", ""),
                                     "end": out.get("end", ""), "nudged": out.get("nudged", False)})
                        print(f"{'OK ' if correct else 'BAD'} {p['id']:22s} {t['part']:8s} {lang} "
                              f"tools={use_tools!s:5s} answer={rows[-1]['answer'] or '-':22s} "
                              f"official={rows[-1]['official']}")
                    with open("transcripts.jsonl", "a", encoding="utf-8") as tf:
                        tf.write(json.dumps({"problem_id": p["id"], "lang": lang, "tools": use_tools,
                                             "messages": out.get("messages", [])},
                                            ensure_ascii=False, default=str) + "\n")

    with open("results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"\nmodel: {a.model}, problems: {len(problems)}, graded answers: {len(rows) // max(1, len(a.langs.split(',')) * 2)}")
    print(f"{'lang':5s} {'tools':6s} {'pass rate':>10s} {'avg prompt tokens':>18s}")
    for lang in a.langs.split(","):
        for use_tools in (False, True):
            group = [r for r in rows if r["lang"] == lang and r["tools"] == use_tools]
            if group:
                rate = 100 * sum(r["correct"] for r in group) / len(group)
                tokens = sum(r["prompt_tokens"] for r in group) / len(group)
                print(f"{lang:5s} {str(use_tools):6s} {rate:9.0f}% {tokens:18.0f}")


if __name__ == "__main__":
    asyncio.run(main())

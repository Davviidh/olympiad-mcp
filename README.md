# Physics Olympiad MCP

An AI assistant for physics olympiad problems. Paste any problem: it **finds** it in a database of IPhO
problems with official answers, or **solves** it with exact math tools (sympy, units), or **tutors** you
with hints without giving the answer away. The same tools run as an **MCP server**, so Claude Desktop,
Claude Code or any MCP client can use them. An **eval** measures how well models solve the problems.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # put your OpenRouter key in it (Tavily key optional, for web search)
python3 -m pytest                 # 22 tests with a fake model: free, no network
```

## Use

| Command | What it does |
|---|---|
| `python3 agent.py "Find a thermodynamics problem"` | one question; every step and its tokens are printed |
| `python3 agent.py --chat` | a conversation (e.g. tutoring) |
| `python3 eval.py --limit 3` | the eval on 3 problems: a quick, cheap check |
| `python3 eval.py --models openai/gpt-4o-mini,openai/gpt-4.1-mini --budget 3` | compare models |
| `python3 server.py` | the tools as an MCP server over stdio |
| `python3 build_data.py` | rebuild the problem data from the IPhO PDFs' text |

Claude Code: `claude mcp add olympiad -- python3 /path/to/olympiad-mcp/server.py`
Claude Desktop: add the same command to `claude_desktop_config.json` under `mcpServers`.

## Files

| File | What it is |
|---|---|
| `config.py` | all settings: models (each pinned to one provider), limits, budget, paths |
| `tools.py` | every tool and the description the model sees |
| `server.py` | the MCP server: offers every function of `tools.py` |
| `agent.py` | the agent loop and the command line (`ask` / `--chat`) |
| `eval.py` | the eval: run, save after every run, resume, budget, summary with 95% intervals |
| `build_data.py` | builds problems from the PDF texts and checks every answer against the official solution |
| `test_tools.py` | tests with a fake model |
| `skills/` | `solution-writeup` and `olympiad-tutor`, read by the model only when needed |
| `data/problems.json` | 35 IPhO problems (2007–2015, 2019–2025) with 212 graded parts, plus 3 sample problems |
| `DECISIONS.md` | what was decided and why, and what we learned |

## Tools

| Finding | Tutoring | Math | Web |
|---|---|---|---|
| `search_problems` (filters) | `get_hint` | `sympy_solve` | `web_search` |
| `find_problem` (pasted text or regexes) | `get_solution` | `evaluate` | |
| `get_problem` | `check_answer` | `convert_units` | |

- `get_problem` never returns answers; `check_answer` says only correct or not, never the value.
- `find_problem` reports numbers that appear only in the user's text: a changed problem needs recomputing.
- The math tools accept only math characters, because sympy parses with `eval`.
- The math tools stop after 20 s (a hard equation once made sympy run for 30 minutes).
- In the eval the model gets only the three math tools, so it cannot look up answers.

## Data

IPhO 2007–2015 and 2019–2025 theory problems and official solutions (olimpicos.net). For each problem an LLM lists the
parts whose official answer is a number; a part is kept only if that number appears in the official
solution text (tested: 0 of 303 deliberately wrong answers passed), its unit is readable, and it is not
already written in the statement. Each item is the **full original problem**, so nothing is lost by
rewriting. The build output is checked by hand before it is merged (DECISIONS.md, 14).
Limits: most problems refer to figures, which the text does not contain; 2016–2018 are missing.

## Results so far

Current eval: 32 full IPhO problems (2007–2015, 2019–2025), 212 graded parts, gpt-4.1-mini, one run each
(2026-11-26, total cost $0.79):

| Setting | Right | 95% interval | No answer | Cost |
|---|---|---|---|---|
| no tools | 82 / 212 (39%) | 32–45% | 17 | $0.24 |
| math tools | 77 / 212 (36%) | 30–43% | 12 | $0.55 |

- **The math tools do not help this model.** On the same parts, 18 were right only without tools and 13
  only with tools (McNemar p = 0.47): no real difference, at 2.4 times the cost. Most failures are wrong
  physics, not arithmetic.
- **A first run showed tools hurting (30%), but that was our tools:** 18% of tool calls returned an error
  (equations sent to `evaluate`, `acos` and `diff` missing, `2Z`, `T(z)`). After fixing them, errors
  fell to 9.5% and the gap closed (DECISIONS.md, 15).
- **No sign of memorized solutions:** without tools, 2007–2015 scores 40% and 2019–2025 37%.
- Many problems need a figure that the text does not contain, which limits every setting.

Older eval (69 rewritten sub-questions, before the data was rebuilt): no tools 45%, tools 41%,
Armenian with tools 35%. Rewriting lost information, which is why items are now full problems.

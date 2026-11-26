# Decisions

Each decision, why it was made, and what it replaced. Lessons learned are at the end.

1. **MCP server with exact math tools.** A model predicts text; long arithmetic and unit conversions
   are where it slips. sympy and pint make those steps exact and checkable.
2. **`get_problem` never returns the answer; `check_answer` says only correct or not.** Otherwise a
   model (or a student) can just read the answer. Saying "2% off" would let a model guess its way there.
3. **`check_answer` checks the kind of quantity first** (a mass is not a speed), then a unit the problem
   demands, then the value. Tolerance: 2%, or the rounding of the official value if larger.
4. **Skills for long procedures, the system prompt for always-true rules.** gpt-4o-mini ignored skills
   listed only in the system prompt; listing them in the `read_skill` description fixed it.
5. **One tool call per step**, enforced in code. The API's `parallel_tool_calls=False` is ignored by some
   providers; asking OpenRouter for providers that support every parameter returned 404.
6. **Models pinned to one provider** (`config.MODELS`), so runs are comparable.
7. **Answers checked against the official solution text.** The first pipeline invented answers for formula
   questions ("1 N"). Exact quotes failed on PDF text (superscripts lost, formulas split over lines), so
   the check became: the number, at its own precision, must appear in the solution text.
8. **Items are full original problems with a list of parts**, not rewritten sub-questions: rewriting lost
   information (a density, an angle from an earlier part), and nobody could solve those items.
9. **Parts whose answer is printed in the statement are not graded** (IPhO often gives earlier results
   so students can continue).
10. **The eval saves after every run, resumes, and stops at a budget.** A stopped eval lost all results once.
11. **Results report right, wrong and no answer separately, with 95% intervals.** "Tools hurt" turned out
    to be "tool runs ended without an answer"; and differences of a few problems are not significant.
12. **English only for now.** Armenian statements were machine-translated and added a second source of error.
13. **Simple layout:** seven flat Python files instead of a package, for readability.
14. **The build is checked by hand before merging.** For IPhO 2019-2025, `build_data.py` kept 73 parts
    and rejected 136. All 136 were read: about 95 were rightly rejected (formula answers, points values,
    bounds), 38 were good answers and were added by hand, with the real solution line as the quote.
    Build output never goes straight into `problems.json`. Known limits: the number check needs at least
    2 significant digits (it rejects "≈4 m" and "2 × 10^5 rad/s") and counts digits from the float (it
    reads "2.0" as 1 digit); for range answers ([14.6, 15] N) the middle value is stored, and the 2%
    tolerance does not cover the whole range.

15. **The math tools accept what models actually write, and stop after 20 s.** The first full eval had
    tools at 30% against 37% without. Reading the 99 failed tool calls (of 550) showed our tools were the
    problem: equations like "v = sqrt(2*E/m)" sent to `evaluate`, `acos` and `diff` missing, `2Z` instead
    of `2*Z`, `values` passed to `sympy_solve`. Fixed (plus clear messages for `T(z)` and "a = b = 0");
    errors fell to 9.5% and the effect went from -7 points to -3 (not significant). A hard equation then
    made sympy run for 30 minutes, so `sympy_solve` and `evaluate` now stop after `MATH_SECONDS`.

# Lessons learned

- Look at the data before trusting the score: a 0% run was missing figures, not missing physics.
- A model with a correct-looking answer may have used a value the problem did not give (g = 9.81 vs 9.8);
  a 2% tolerance hides it.
- An LLM "helpfully" reformats quotes (10^26 instead of the PDF's 1026): check meaning, not characters.
- Test with the oldest Python you will run on: nested quotes in f-strings need Python 3.12.
- Twelve problems cannot separate models: one problem is 8 percentage points.
- The model's extracted value can be wrong even when it looks right: A_c = 4 × 10^55 instead of
  4.4 × 10^55, gamma_min = 4 instead of 4/3. Read the solution line, not only the number.
- Store units in a form pint can read (`m^3`, not `m3`), and test every stored answer with
  `check_answer` after a merge.
- Before saying "tools hurt", read the tool calls: the errors were in our tools, not in the model.

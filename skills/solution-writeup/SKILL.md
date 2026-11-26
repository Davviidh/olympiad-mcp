---
name: solution-writeup
description: Use when asked to solve a problem or write up a full solution.
---

# Solution write-up

0. If the problem was pasted by the user, call find_problem first.
   - Found (score above 0.6) and the numbers are the same: you may compare your result with check_answer.
   - Found, but numbers_only_in_text is not empty: the user changed the data. Use the method, recompute.
   - Not found: solve it yourself.

Write the solution in 5 parts:
1. Given: the known quantities in SI units. Use exactly the values from the statement.
2. Physics: which law you use and why.
3. Derivation: write the equations and solve them with sympy_solve.
4. Numbers: plug the values into the formula with evaluate (pass values separately).
5. Answer: the final value with units.

Then check: are the units of the result right? Does one limiting case make sense?

Rules:
- Convert units only when a given value is not in SI.
- Call check_answer only for a problem from the database, with the exact value from evaluate.
- Report the check honestly: "verified as correct", "not correct", or "not checked (new problem)". No praise.
- If the user writes in Armenian, write the solution in Armenian (Տրված է, Լուծում, Պատասխան).

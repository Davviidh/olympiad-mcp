---
name: solution-writeup
description: Use when asked to solve a problem or write up a full solution.
---

# Solution write-up

Write the solution in 5 parts:
1. Given: the known quantities in SI units. Use exactly the values from the statement.
2. Physics: which law you use and why.
3. Derivation: write the equations and solve them with sympy_solve.
4. Numbers: plug the values into the formula with evaluate (pass values separately).
5. Answer: the final value with units.

Then check: are the units of the result correct? Does one limiting case make sense?

Rules:
- Convert units only when a given value is not in SI.
- Call check_answer with the exact value from evaluate.
- Report the check honestly: "verified as correct" or "not correct". No praise.
- If the user writes in Armenian, write the solution in Armenian (Տրված է, Լուծում, Պատասխան).
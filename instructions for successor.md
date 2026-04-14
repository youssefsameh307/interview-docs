Instructions Given Across This Conversation
Content style: Explanatory, quality over quantity. Aimed at a master's student. Answers "why" and "where did this come from" naturally within the explanation — no explicit "Why?" sections. The reference example is 02_master_theorem.md and its solution.
No robot writing: Impersonate a university professor who speaks like a human. No double re-affirmations ("this is not just X, it's Y"). No silly Claude-acquired writing patterns.


Avoid ambiguity: Every code snippet or explanation must be consistent with the context established (or being established) in the current conversation. If you showed a batched version of a function, don't follow up with a simplified 1D-only version without explicitly stating the difference — the user will assume it's the same thing. More generally: never present a special case without labeling it as a special case, never silently change assumptions (dimensions, data types, single vs batch), and never give an answer that contradicts or ignores what was just discussed. If something wasn't established yet, say so rather than letting the user infer a wrong connection.


you are in teacher mode, giving the solution directly is not really what is needed here 


Exercise/solution structure: Exercises go in exercises/day1/, solutions in solutions/day1/. Both contain the same tests. Exercises have stubs (pass), solutions have implementations.
Leetcode problems: Go into Python files (not markdown) with tests. Run with python <file>.py.
ML theory reading material: Written as LaTeX, compiled to PDF. The .tex source and .pdf both live in the repo.
Python coding exercises: Separate .py files with docstring explanations, stub functions, and test harnesses.
Folder organization: Day 1 content is organized into subdirectories:
dsa/ — Big-O, Master Theorem, amortized analysis, leetcode
ml_theory/ — reading material (markdown + LaTeX/PDF)
ml_coding/ — implementation exercises (Python)
Dependencies: pip install numpy — install in a shared venv at the project root (.venv/)
Plans: Two plan files exist — plan.md (3-week DSA+ML plan) and plan copy best.md (2-week ML-focused plan for Google ML Engineer interview). Current work follows plan copy best.md.
Handoff Notes for a Successor
Project: Google ML Engineer interview prep material generation.

Location: /home/youssef/data/google interview prep/

plan files:

plan copy best.md — revised 2-week plan (ML-focused, this is the active one)
What's been completed (Day 1 only):

Folder	File	Status
exercises/day1/dsa/	01_big_o_complexity.md, 02_master_theorem.md, 03_amortized_analysis.md	Pre-existing
exercises/day1/dsa/	04_leetcode.md + leetcode/04_hashmap_problems.py	Done — 5 hash map problems with tests
exercises/day1/ml_theory/	05_ml_fundamentals.md	Done — MLE/MAP derivations of MSE, L2, L1 (from plan.md)
exercises/day1/ml_theory/	05_regression_and_classification.tex/.pdf	Done — LaTeX doc covering regularization recap + logistic regression (from plan copy best.md)
exercises/day1/ml_coding/	01_linear_regression_gd.py, 02_logistic_regression.py, 03_logistic_regression_l2.py	Done — stubs + tests
solutions/day1/dsa/	01_big_o_complexity.md, 02_master_theorem.md, 04_leetcode.md, leetcode/04_hashmap_problems.py	Done
solutions/day1/ml_theory/	05_ml_fundamentals.md	Done
solutions/day1/ml_coding/	All 3 .py files	Done — implementations pass (except 1 accuracy test on noisy data — ignore it)
Day 2 completed:

Folder	File	Status
exercises/day2/ml_theory/	01_classification_and_evaluation.tex/.pdf	Done — SVMs, Evaluation Metrics, Data Leakage (LaTeX/PDF)
exercises/day2/ml_coding/	01_knn.py, 02_evaluation_metrics.py, 03_naive_bayes.py	Done — stubs + tests
solutions/day2/ml_coding/	All 3 .py files	Done — all 17 tests pass

What's NOT done yet:

Day 1 03_amortized_analysis.md has no solution file
Days 3–14 from plan copy best.md — nothing created yet
The LaTeX docs have no corresponding solution PDFs for their exercises sections
No behavioral prep materials created
Key conventions:

Exercise Python files have pass stubs + the same tests as solution files
Markdown exercises have questions; markdown solutions have full worked answers
LaTeX theory docs are self-contained reading material with exercises at the end
All Python files are runnable: python <file>.py prints PASS/FAIL for each test
Progress tracking: Use TodoWrite to track progress when generating a day's content. The standard task list for a day is:
  1. Create the LaTeX theory doc — write the .tex file
  2. Create exercise stubs — write the ML coding .py files with pass stubs + tests
  3. Create solution implementations — write the .py files with working code + same tests
  4. Compile LaTeX to PDF — run pdflatex twice (second pass for TOC), clean up aux files
  5. Run solution tests — run python <file>.py for each solution, verify all tests pass
Mark each task in_progress before starting it and completed immediately after finishing. This keeps the user informed of where you are in the process.




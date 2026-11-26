# archive

Old files, kept as a record. Nothing here is used by the project.

## code/
- `v2/`: the version before the rewrite into flat files (26 Nov): `agent.py`, `server.py` (all tools inside),
  `eval.py`, `build_full.py` (now `build_data.py`), `test_client.py`.
- `eval_v1.py`, `server_v1.py`: the versions before right/wrong/none, the budget and `find_problem`.
- `eval_single.py`, `server_backup.py`: before multi-part problems.
- `convert.py`: converted the first, rewritten-sub-question data format.

## data/
- `problems_pieces.json`: 69 rewritten sub-questions (the first verified data).
- `problems_before_check.json`: 105 sub-questions before checking answers.
- `problems_full_raw.json`, `problems_full.json`: the full-problem data before marking printed answers.

## results/
- `results_12_pieces_gpt4omini.csv`, `results_69_pieces_gpt41mini.csv`, `results_69_before_fix.csv`:
  the evals on the rewritten sub-questions (see README, "Results so far").
- `transcripts_69_after_fix.jsonl`: 147 runs of the eval with the fixes, stopped halfway.
- `transcripts_full_limit3.jsonl`: the 3-problem run on full problems (0%, figures missing).

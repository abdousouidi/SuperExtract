Retrospective routing diagnostic: 58 pages, 22 routed pages

1. Replay the published scores (Python 3 standard library; no PDFs needed).
   From this directory:
       python3 routing_equal_budget.py
   This read-only command prints the result as JSON. The CSV contains only
   de-identified numeric page scores; not publisher text or PDF content.

2. Optionally regenerate those scores using the ORIGINAL SuperExtract research
   checkout, its experiment environment/dependencies, and the three cached
   result files in experiments/phase_a/a3_omnidocbench (not distributed).
   No extraction is rerun. From this directory, for example:
       /path/to/SuperExtract/.venv/bin/python -B routing_equal_budget.py --project /path/to/SuperExtract --out-dir ./routing-rebuild

   Use a NEW directory. With --project alone the default is ./routing-rebuild
   under your current working directory. An existing path is refused, even
   if empty. The command writes routing_page_scores.csv,
   routing_source_hashes.json and routing_equal_budget.json to that directory
   and prints the result JSON. The shipped files are never overwritten.
   To check a rebuild, compare its files with those beside the script:
       diff routing_source_hashes.json routing-rebuild/routing_source_hashes.json
       diff routing_page_scores.csv routing-rebuild/routing_page_scores.csv
       diff routing_equal_budget.json routing-rebuild/routing_equal_budget.json

This is retrospective structural replay, not an end-to-end deployment run.
Equal page budgets are not equal time; timing values are component estimates.
The archived calibration main routine selected its threshold on out-of-fold
development and diagnostic scores with a smoothed empirical error rule,
not a risk guarantee (see the revised supplement).

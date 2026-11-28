# Changes relative to the supplied MURSA_Final_RQ1_RQ4.py

- Extracted scoring functions into `MURSA.py` and shared them with the runner. The scoring core now gets module count from X rather than y, enabling label-free calls.
- Added feature-only `predict` API with explicit mapping validation.
- Removed the original restriction of the RQ3 availability test to four-view JIRA projects. Every nonempty subset is now evaluated for every project, as described in the final manuscript.
- Added logging of random metric assignments, retained module identifiers, base seeds and leave-one-view-out scores, plus maximum-removal agreement and tie-inclusive chance. Added Kendall's W to omnibus results.
- Retained original preprocessing, mapping rules, randomization and scoring arithmetic. These rules have not been established as the ones that generated the manuscript results.
- Made skipped projects fail the overall command after saving diagnostic outputs. Fresh output paths differ from archived files.
- No historical values have been overwritten. The included source is a development snapshot, not proof of manuscript replication.

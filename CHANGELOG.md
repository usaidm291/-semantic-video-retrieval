# Checkpoint 4 · Repeated search

- Extended the query list to 24. Preserved checkpoint 3 results for the original list in reports/stage3 and reran its search on all 24 questions in baseline.json.
- Added within-clip before/after constraints, completed-rise evidence and temporal regression tests.
- Added bounded text embedding reuse and a matched uncached control. Saved cold and warm timings, both answer sets and a frame comparison. Index format and CLI are unchanged.

# Checkpoint 3 · Recognizing absent evidence

- Preserved the frozen four-video results for all 20 questions before editing.
- Added scene consistency, vivid colour support and a short-window handoff heuristic. Rebuild the index for the new colour features.
- Added checks for rejection schema, a comparison table, a paired contact sheet and offline tests. The previous checkpoint is available in Git history.

# Changelog

## Checkpoint 2 · Search for details

- Reran the unchanged checkpoint 1 code on four clips and 13 queries before editing. Saved those predictions as baseline.json. The two-clip submission remains in commit 06b9cf0.
- Added periodic overlapping tiles, change-centred crops and two motion cues. Rebuild the index once for the new format. Search still runs without the footage.
- Added paired review sheets, a table of both ranks for the same frames, an ablation study and automated regression checks. The two required commands and answer schema are unchanged.

## Checkpoint 1

Added persistent CLIP indexing, query search, raw versus visual prompt comparison, contact sheet and verification checks.

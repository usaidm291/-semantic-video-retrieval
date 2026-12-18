# Changelog

## Checkpoint 2 · Search for details

- Reran the unchanged checkpoint 1 code on four clips and 13 queries before editing. Saved those predictions as baseline.json. The two-clip submission remains in commit 06b9cf0.
- Added periodic overlapping tiles, change-centred crops and two motion cues. Rebuild the index once for the new format. Search still runs without the footage.
- Added paired review sheets, a table of both ranks for the same frames, an ablation study and automated regression checks. The two required commands and answer schema are unchanged.

## Checkpoint 1

Added persistent CLIP indexing, query search, raw versus visual prompt comparison, contact sheet and verification checks.

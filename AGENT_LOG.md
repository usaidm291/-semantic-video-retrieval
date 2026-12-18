# AI assistance log

## Checkpoint 1

- Instruction for the coding agent (summary) — implement the two Python commands and test retrieval on both clips without hardcoding answers.
- Check performed by the agent — compared raw and reformatted queries on the same saved matrix, inspected returned frames and checked adjacent frames for Q05.
- Decision — retain the visual prompt for this baseline, preserve the raw predictions, and document that event order still needs explicit verification.

## Checkpoint 2 · AI assistance

- Instruction (summary) — run the unmodified baseline first, preserve the miss, then test whether closer views help without losing the earlier results.
- Checks by the coding agent — inspected the source frames and adjacent timestamps, compared matching frame embeddings between runs, tested tile ownership on a synthetic distractor and compared each new winner with the original ranking.
- Decision — retain the full scene as context. A crop using the full sentence still picked gym seating for the backpack. A shorter local description helped. Add motion evidence for interactions after the spatial ranking picked a seated frame for the getting-up query.
- Discarded approach — exploratory YOLOv8n-pose tests on downsampled review frames missed people in the gym and a bent subject in the hallway. No pose model or extra dependency is required by this submission.

## Checkpoint 3 · AI assistance

- Instruction (summary) — run the checkpoint 2 code before edits, check the footage, add rejection and evaluate on separate questions.
- Check — the frozen search ranked the wrong-colour school bus above the real backpack. The coding agent checked the source footage, compared scene and subject rankings and tested the colour check on synthetic white and yellow images. It also inspected the handoff frame sequence. Baseline outputs were visible before the split.
- Decision — keep the previous ranking when no evidence conflicts. Test the new rules on three reserved questions and report the earlier questions separately. Keep the prior reports under reports/stage2.

> Archived checkpoint 3 report. The commands below refer to [that checkout](https://github.com/usaidm291/-semantic-video-retrieval/tree/e067f33be8b828d7b5c73b06b8561d2630f8e619).

# When should video search return nothing?

The frozen checkpoint 2 pipeline always picked a frame. Its white bus scored 0.280338 for a yellow school bus, above the real camouflage bag at 0.232601. A single lower cutoff that rejects the bus would discard the bag. This version checks explicit constraints separately from the ranking score.

[All 20 decisions](../decisions.csv) · [Before and after frames](https://github.com/usaidm291/-semantic-video-retrieval/blob/e067f33be8b828d7b5c73b06b8561d2630f8e619/contact.jpg) · [Frozen results](baseline.json) · [Updated results](answers.json) · [AI log](../../AGENT_LOG.md)

## Run from the repository root

Use Python 3.12 in a fresh environment. Put the four MP4 files together in videos. The stem of each filename becomes the clip ID. Other paths and query IDs are supported. Rebuild once for the new index format.

```sh
python -m pip install -r requirements.txt
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
python -m unittest -v
python verify.py --index index
python compare.py --index index
python sheet.py --videos videos
```

The first model load requires internet or a local CLIP_DIR containing tokenizer.json and onnx/{text,vision}_model_quantized.onnx. The index stores normalized frame and region embeddings, clip-relative presentation timestamps, motion summaries and seven colour counts per frame. Search uses no videos or review labels. It reads JSON objects with id and text in an array. A missing match returns only id and status NOT_FOUND. Accepted matches retain status FOUND, video_id, time_s and score. Scores rank frames within each query and have no probability interpretation.

## Calibration protocol

I ran the unchanged Stage 2 code on all 20 questions and saved baseline.json before editing. The initial predictions and query wording were visible. I used Q01, Q06, Q14, Q15, Q16 and Q19 for development. Q17, Q18 and Q20 were reserved from rule and threshold tuning. The other eleven are regression checks on earlier examples. This is a small query-level split on shared footage, not blind evaluation on new videos. Labels in reports/review.csv are visual judgments, not official answer keys.

- **Location.** For a recognized setting, compare full-frame CLIP scores for that setting across clips. Search inside the best-scoring clip unless the object alone has much stronger local evidence elsewhere. The object gap is the maximum crop similarity anywhere minus the maximum in the scene clip. Reject above 0.025. The rider in Q14 is outside while the requested floor is in the gym. The sign in Q15 is small, so the room gives useful context. This is a relative test. A weak match everywhere can slip through.
- **Vivid colour.** Only explicit bright, vivid or neon modifiers trigger this check. Resize to 160 × 96, convert to HSV and require at least 12 pixels of the requested hue in one 16 × 16 window of the candidate frame, with saturation ≥125 and value ≥145 on an 8-bit scale. Q16 had no bright yellow support. The 12-pixel floor ignores isolated pixels while allowing a small patch. It is a heuristic, not a fitted optimum. Dim lighting and tiny objects can fail it. An unrelated coloured object can pass.
- **Handoff.** For an exchange over a named surface, select the clip with the strongest local surface match. Compare the actor's mean similarity in two samples before and two after each candidate. Select the largest positive increase, scoring it as surface similarity plus the increase. This is an onset cue, not proof of a hand-to-hand transfer. Where no rule applies, the Stage 2 result stands. Absent objects without a recognized constraint are a known weakness.

The inherited pipeline samples at 2 Hz, keeps full views, periodic tiles and movement crops, and uses motion cues for selected actions. The earlier engineering notes and results are archived in reports/stage2. CLIP weights are [Xenova/clip-vit-base-patch32](https://huggingface.co/Xenova/clip-vit-base-patch32/tree/6b7c523703ae26e39be4b03774966f8571c7f523). See [CLIP](https://arxiv.org/abs/2103.00020) and [footage attribution](../../CREDIT.txt).

## Results on the four supplied clips

| Group | Present / absent | Frozen false accepts | Rejected false matches | Genuine matches lost | Visually correct frames before → after |
|---|---:|---:|---:|---:|---:|
| Calibration | 4 / 2 | 2 | 2 | 0 | 2 → 4 |
| Held-out questions | 1 / 2 | 2 | 2 | 0 | 1 → 1 |
| Earlier regression cases | 11 / 0 | 0 | 0 | 0 | 11 → 11 |
| Total | 16 / 4 | 4 | 4 | 0 | 14 → 16 |

The frame column counts only requests with visible matches. The baseline also selected the wrong clip for two genuine requests. Q15 moved from the hallway to V1 at 20 s, where the small sign stands against the pale wall on the left. Q19 moved from the waiting room to V4 at 51.5 s. The customer's hand extends at 51 s, meets the seller's hand at 51.5 s and withdraws by 52 s. The other 14 positive timestamps stayed unchanged.

The 0.025 margin was chosen to tolerate small cross-clip differences while catching a clear contradiction. The calibration sign gap was 0.0051 and the cyclist gap was 0.0354. The latter would be missed at 0.04. The bus had zero supporting bright yellow pixels, so this example cannot uniquely determine the 12-pixel minimum. On the three reserved questions, Q17 kept the light bag beside the seated person at V1 20 s. Q18 had zero yellow support and Q20 had an object gap of 0.0547. No thresholds were changed after this check. Only one held-out positive limits what can be concluded about recall.

## Reproduction and cost

The frozen run used the Stage 2 source before editing and the same frame/region embeddings. The rebuilt arrays matched byte for byte. The four clips yielded 480 frames and 906 crops. On an AMD EPYC 7763 CPU with ONNX Runtime, four inference threads and local weights, indexing took 163.41 s. The index grew from 2,964,395 to 2,975,447 bytes. Warm median query time was 33.61 ms before and 33.06 ms after. The 95th percentile rose from 78.39 to 87.64 ms. These are single runs, not a demonstrated speedup. Append --benchmark to search for five timed passes over all 20 questions after warm-up. OPENBLAS_NUM_THREADS was 1.

To reproduce the frozen predictions with the merged queries from this directory, run these commands after committing checkpoint 3. The previous index is sufficient for the first run if you still have it.

```sh
git worktree add --detach ../stage2-check c5300f48881bf286957a95e5aceff48c4811ee75
python ../stage2-check/main.py index --videos videos --out index-old
python ../stage2-check/main.py search --index index-old --queries queries.json --out baseline.json --benchmark
```

The comparison script measures presence decisions. The frame review above uses the footage and contact sheet. The review CSV is only needed for evaluation.

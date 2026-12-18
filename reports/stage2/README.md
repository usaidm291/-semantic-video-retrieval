# Search for details · AI2SEE checkpoint 2

This project searches four silent MP4s from natural language. For each question it returns one video ID, the presentation time in seconds from the start of that clip, and a ranking score. The frame index is reusable across processes.

The original system selected a person carrying a bag in a hallway for Q06. The updated search selected the patterned backpack on the bench. The selected frame moved from **rank 344 to rank 1** among the same 480 frames.

[All 13 top frames, side by side](contact.jpg) · [Frozen answers](baseline.json) · [Updated answers](answers.json) · [Matched ranks](reports/ranks.csv) · [Agent log](AGENT_LOG.md)

![Four pairs of evidence frames with review crops](reports/details.jpg)

## Run

Use Python 3.12 in a fresh virtual environment. Put all four clips together in a local videos folder. The filename stem is the video ID. The evaluator can change the paths, filenames, IDs and English queries. The first model download needs network access. The videos stay local.

```sh
python -m pip install -r requirements.txt
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

Rebuild the index once after upgrading from checkpoint 1. Search only opens the index, tokenizer, text encoder and query file. Input is a JSON array of objects with id and text. The output has the same order and length. At this checkpoint every query returns FOUND. Scores rank frames within a query and are not probabilities.

## What changed

Before editing, I ran commit `06b9cf0bcd8bcf8a388f612608b67ec18685eca7` on all four MP4s with the five old and eight new questions. The second question file contained only Q06–Q13. The frozen results in this directory cover all 13. The previous commit preserves the original two-clip results. The full-frame arrays from the two four-clip runs matched byte for byte.

Each video is decoded once using PyAV. At each 0.5 s boundary the next available frame is selected by presentation time relative to stream start. The sampler keeps the real timestamp. Two samples per second limit encoder cost while still capturing the short chair transition. Shorter events can fall between samples. The optional --fps argument changes sampling frequency.

- **Full view.** Resize the complete RGB frame to 224 square, apply CLIP normalization and store a unit-length, 512-dimensional embedding. This preserves image edges but distorts aspect ratio.
- **Local views.** Every ten seconds, cover the scene with overlapping square tiles, each 42% of the shorter side. On a change between samples, use a summed-area table on a 160 × 90 luminance map to find the most active 12 × 12 block and crop a square around it. The crop side is 46% of the shorter image dimension. Encode all views in batches of eight, with separate full and local buffers. Save each crop with its parent frame. Multiple crops never count as multiple votes.
- **Scoring.** For ordinary detail queries, combine 40% full-frame cosine and 60% best crop score. Within each crop use 75% similarity to a short subject prompt and 25% to the full visual prompt. If there is no crop, retain the wide score. For place descriptions, combine the full-frame scores of the location phrase (75%) and the longer prompt (25%). This reduces confusion between buildings with similar furniture.
- **Interactions.** For bending over an object, combine the best full-query score in the clip (60%) with the object's similarity in a moving region (40%). For getting up, use the complete prompt in that region and add up to 0.025 for upward motion. The cue compares how well vertical shifts of 2–11 thumbnail pixels in each direction explain the change. For reaching, locate the tile with the best mean match to the target over time. Combine clip context (50%), tile similarity (30%) and frame similarity (20%). Add up to 0.04 when motion around that tile slows while the foreground remains occupied. The cue compares two-second windows before and after the frame. The rules use query wording, never IDs or fixed answer times.

## Failure analysis

[Prediction before changing retrieval](reports/hypothesis.md) · [Four scoring variants](reports/ablation.csv) · [Per-clip maxima](reports/clip_maxima.csv)

The Q06 backpack occupies about 60 × 90 pixels at 1920 × 1080. In the resized frame that becomes roughly 7 × 19 pixels. A 497-pixel square crop gives roughly 27 × 41 pixels. The pattern is easier to see, but a crop can lose the bench context.

| Q06 experiment | First result | Best V1 score | Best V4 score |
|---|---|---:|---:|
| Frozen full frame | V4 at 52.5 s | 0.222511 | 0.227526 |
| Crops with unchanged wording | V3 at 50.0 s | 0.245894 | 0.233239 |
| Crops with subject emphasis | V1 at 23.5 s | 0.232601 | 0.229459 |

Crops alone reversed the V1/V4 ordering as predicted but introduced a stronger gym distractor. Emphasizing “camouflage-pattern backpack” locally reduced the bench distraction. V1 beat V3 by only 0.002958. The original hallway winner dropped to rank 210. The [paired CSV](reports/ranks.csv) records the union of both top threes for each question and gives both scores and both ranks for each physical frame. Compare ordering within each method because score scales differ.

The crop weight was explored at 0.4, 0.5 and 0.6 with several prompt mixes. A 0.6 local weight with 25% of the full description retained in the crop produced a clearer margin on the bag while preserving the earlier actions. The initial subject-only trial at equal weights had a margin under 0.0002. These choices were informed by the supplied clips. They are development results, not an independent accuracy estimate.

## Visual review

| ID | Frozen → updated (seconds) | Evidence at the updated time |
|---|---|---|
| Q01 | V3 11.5 → V1 10.5 | Rows of benches in the waiting area. The added gym had distracted the baseline. |
| Q02 | V2 20.5 → V2 16.5 | White bus crossing the foreground, clear of the right edge. |
| Q03 | V2 34.5 → V2 35.0 | Cyclist between the parked vehicles. |
| Q04 | V1 5.0 → V1 9.5 | Person seated on the pink bench near the window. |
| Q05 | V2 50.5 → V2 55.5 | Frames at 55, 55.5 and 56 s confirm leftward travel after the foreground bus and cyclist. A distant bus is still visible. |
| Q06 | V4 52.5 → V1 23.5 | Camouflage pack resting on the black bench. |
| Q07 | V2 49.5 → V2 36.0 | Small hydrant at the far left. A parked car hides its base. |
| Q08 | V3 10.0 → V3 10.0 | Silver dispensers on the table by the bleachers. |
| Q09 | V4 5.0 → V4 0.0 | Orange packets on the near end of the table. |
| Q10 | V3 21.0 → V3 10.0 | Red top clearly left of the first chair. The later frame put the person behind the block. |
| Q11 | V4 52.5 → V4 29.0 | Person bent over the floor bag. Nearby frames help confirm clothing because the pose hides some details. |
| Q12 | V3 36.0 → V3 43.5 | Arm extended toward the drinks at the left table. |
| Q13 | V4 0.0 → V4 9.5 | Seated at 9 s, rising at 9.5 s, upright at 10 s. |

The four-clip baseline missed Q01 from the old set and Q06, Q10–Q13 from the new set under this visual review. The updated run recovered those six without an observed loss on the first five. For Q11–Q13, the spatial-only variant still returned 50 s, 16 s and 0 s respectively. The motion and relation rules changed all three. Q11's runner-up was just 0.000371 lower.

**Limits.** A moving camera, simultaneous people or a moving distractor can break the motion cues. A pause does not prove contact. The rise signal is frame-wide. The text rules cover a limited set of phrasings and do not explicitly verify left/right geometry or event order. As in checkpoint 1, the leading instruction and trailing before/after clause are removed for visual matching. Static tiles are sparse. The increase in crop count on grid frames gives those frames more opportunities to win.

## Cost and checks

AMD EPYC 7763 CPU, ONNX Runtime CPUExecutionProvider, four inference threads, OPENBLAS_NUM_THREADS=1. Weights were already local. Indexing includes decode, inference and writing both arrays and metadata. The updated session disables idle thread spinning.

| Metric | Frozen | Updated |
|---|---:|---:|
| Full frames | 480 | 480 |
| Extra region vectors | 0 | 906 |
| Index time | 110.07 s | 140.05 s |
| Index size | 989,927 B | 2,964,395 B |
| Warm query median | 22.83 ms | 23.69 ms |
| Warm query p95 | 100.54 ms | 41.94 ms |

Indexing took about 27% longer and storage nearly tripled. The intermediate crop-only build took 175.99 s, illustrating run-to-run CPU variation. These are single-run timings under variable load. The lower p95 does not establish a speedup. Each benchmark ran five passes over the 13 queries after warm-up, timing tokenization, inference, ranking and selection. Loading and file I/O were excluded. Thumbnail memory during indexing grows with the longest clip. Search loads the embeddings into RAM.

```sh
python -m unittest -v
python main.py search --index index --queries queries.json --out answers.json --benchmark
python verify.py --index index
python compare.py --index index
python sheet.py --videos videos
```

The tests use synthetic inputs without weights. Verification checks the supplied result files against recomputed rankings, unit norms and crop ownership. The full comparison sheet is generated directly from the MP4s. The separate detail sheet uses manually chosen inspection windows after retrieval. Neither figure is a search input. A repeat search produced identical JSON. A separate short-clip check used a different video ID, a path with spaces and an unseen query.

To independently reproduce the original run, use the same four clips and merged questions from the current repository root.

```sh
git worktree add --detach ../frozen-stage1 06b9cf0bcd8bcf8a388f612608b67ec18685eca7
python ../frozen-stage1/main.py index --videos videos --out index-frozen
python ../frozen-stage1/main.py search --index index-frozen --queries queries.json --out baseline.json --benchmark
python verify.py --index index --frozen index-frozen
```

## Credits

[CLIP paper](https://arxiv.org/abs/2103.00020) · [Xenova/clip-vit-base-patch32](https://huggingface.co/Xenova/clip-vit-base-patch32/tree/6b7c523703ae26e39be4b03774966f8571c7f523), quantized ONNX export of OpenAI CLIP ViT-B/32. Files are tokenizer.json, onnx/vision_model_quantized.onnx and onnx/text_model_quantized.onnx. Set CLIP_DIR to a local folder with that structure for offline use. [YOLOv8n-pose](https://huggingface.co/Xenova/yolov8n-pose) was explored separately and excluded. No external application code was copied. MEVA footage and frame credits, license and modifications appear in [CREDIT.txt](CREDIT.txt). The original videos and weights are excluded.

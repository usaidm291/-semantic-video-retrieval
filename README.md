# Repeated search across four videos

[24 answers](answers.json) · [Frame comparisons](contact.jpg) · [New queries](last_four.jpg) · [Decisions](reports/comparison.csv) · [AI log](AGENT_LOG.md)

## Run

Use Python 3.12. Keep the MP4s in a local, ignored videos folder. The first run downloads [quantized CLIP ViT-B/32](https://huggingface.co/Xenova/clip-vit-base-patch32/tree/6b7c523703ae26e39be4b03774966f8571c7f523). For offline use set CLIP_DIR to a local copy containing tokenizer.json and both quantized ONNX encoders under onnx/. [Footage credits](CREDIT.txt).

```sh
python -m pip install -r requirements.txt
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

The filename stem is the clip ID. Supply any JSON array of objects with `id` and `text`. Search reads only the saved index, model and query file. Each result gives the requested clip-relative time or NOT_FOUND.

## What changed

At 2 Hz the index retains half-second detail while limiting encoder work. It stores normalized CLIP vectors for full frames, periodic tiles and movement crops, plus motion and colour features. All views use 224 × 224 encoder inputs. Brief events may fall between samples.

For before/after clauses, search ranks the requested action and reference separately. It keeps candidates on the correct side of the reference peak within one clip. Peaks must be within 0.025 of the best target and 0.035 of the best reference across clips. These heuristic margins limit weak pairings. The ranking score combines 75% target evidence and 25% mean reference evidence. Ordinary queries retain [checkpoint 3 scoring](reports/stage3/README.md). Scores indicate relative match strength.

## Two [checkpoint 3 failures](baseline.json)

- **Q22, V2.** At 50 s the bus had gone and a pedestrian crossed the driveway. The earlier prompt dropped the ordering clause. A local crop may also lose the spatial context. The full view at 19.5 s shows the bus obscuring the orange lift, well before the cyclist peak at 35 s.
- **Q23, V4.** At 29 s the bag was on the floor. The initial “After” clause made the bending action dominate. Splitting the sentence alone gave 54 s, with the customer leaning forward. Adding a one-second delay after two consecutive upward movements favours 37 s, with the customer upright and the bag on their shoulder.

All 20 earlier decisions and timestamps stayed the same. Q21 shows the pedestrian left of the SUV at V2 51 s. Q24 shows leftward walking at V3 50 s after the person in light blue reaches the table at 43.5 s. These are public visual checks. Peaks approximate event boundaries and can confuse different people or repeated actions.

## Matched timing experiment

| Text vector cache | Cold first answer | Cold 24 | Warm median | Warm p95 |
|---|---:|---:|---:|---:|
| Off | 1661.8 ms | 3537.5 ms | 68.645 ms | 192.335 ms |
| On | 1383.3 ms | 2912.4 ms | 0.337 ms | 0.953 ms |

Both runs used one [index](reports/index.json) built in 216.88 s including decoding, feature extraction and writes. It holds 480 frames and 906 crops in 2,975,447 bytes. The four files, 24 queries, resolution, model, AMD EPYC 7763 CPU, four ONNX inference threads and one OpenBLAS thread stayed fixed.

The AI agent suggested caching up to 256 normalized prompt vectors per search process. Both modes still rank and verify every query. The change was kept because the [uncached](reports/uncached.json) and [cached](reports/cached.json) outputs matched byte for byte. Repeated prompts benefit most. New text still requires encoding and separate CLI runs start empty.

[Cold times](reports/benchmark.json) run from fresh process launch to first result and full list, with local weights and OS caches uncontrolled. Each mode then ran one full warm-up plus five timed passes ([120 calls each](reports/timings.csv)). Timings include parsing each prompt, encoding on misses, scoring and evidence checks. They exclude output file writes. All 320 timed vector requests hit the 62-entry warm cache. Cold times are single observations.

```sh
python -m unittest -q
python benchmark.py --index index
python verify.py --index index --reports reports
python compare.py --index index
python sheet.py --videos videos
```

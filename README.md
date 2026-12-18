# Find the moment · Checkpoint 1

Search a collection of silent MP4 clips with English text. Each answer points to one sampled frame measured from the start of its clip. The search process needs only the cached index and text model.

## Run with Python 3.12

In a fresh virtual environment, place the MP4 files in a local videos directory. Use each filename stem as a unique clip ID. Initial model downloads require internet access.

```sh
python -m pip install -r requirements.txt
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
python sheet.py --videos videos
python verify.py
```

For a warm latency benchmark, append `--benchmark` to the search command. For offline use set CLIP_DIR to a local model folder containing tokenizer.json and onnx/{vision,text}_model_quantized.onnx. Keep the onnx subdirectory. The measured run used these predownloaded assets. No training or GPU is needed.

## Retrieval

PyAV decodes each MP4 once in presentation order. At each half-second boundary the first available frame is sampled. The stored timestamp uses the actual frame PTS relative to the video stream start. Two samples per second give multiple views of a passing vehicle or cyclist at 1/15 of the encoding work of 30 fps. Faster events can fall between samples. Adjust with --fps when indexing.

Full frames are resized to 224 × 224 with bicubic interpolation to retain the edges at the cost of some distortion. CLIP-normalized RGB inputs run in batches of eight. The index holds unit-length float32 vectors (512 values each) and JSON metadata. For each query, the normalized text vector is multiplied by the entire frame matrix. The maximum cosine similarity wins. Scores are ranking values, not probabilities. Ties favor the earliest indexed row. Stage 1 always returns FOUND.

## Results on the supplied clips

| Query | Raw text | Visual prompt | Evidence checked |
|---|---|---|---|
| Q01 | V1 17.0 | V1 44.0 | Several benches visible indoors |
| Q02 | V2 20.5 | V2 20.5 | Large white bus crossing the foreground |
| Q03 | V2 34.0 | V2 34.5 | Cyclist between parked vehicles |
| Q04 | V2 51.5 | V1 5.0 | Person seated on pink bench beside windows |
| Q05 | V2 18.5 | V2 50.5 | Pedestrian moving left after the foreground bus and cyclist pass |

![Top frames with timestamps](contact.jpg)

The raw query for Q05 selected a bus. A plausible cause is the strong visual association with the word “bus” even when the query says the bus has gone. To test this, keep the frame index fixed and compare the original wording to a description of the visible subject. Removing the leading instruction and trailing temporal clause moved Q05 from 18.5 to 50.5 seconds even without a photo prefix. Inspecting 49.5, 50.5 and 51.5 seconds confirmed leftward motion. A distant bus is still visible in the background.

The experiment compared plain descriptions, photo, surveillance-camera and video-frame prompts on the same index. The latter two picked the indoor clip for Q05. The plain and photo versions both found the pedestrian. The final rule strips leading Find/Show, keeps the main phrase preceding “after” or “before” and prefixes “a photo of”. It also moved Q04 from an outdoor pedestrian to the seated person. See baseline.json and answers.json. These five examples informed prompt selection and cannot establish unseen accuracy. The rule does not verify order and can fail when the same action occurs twice. A follow-up test would reverse the order of two clips with the same subjects and compare against an explicit event-order constraint.

## Measurements

- AMD EPYC 7763 CPU, ONNX Runtime CPUExecutionProvider, four intra-op threads, OPENBLAS_NUM_THREADS=1.
- 120 sampled frames per 60-second clip, 240 total. Index size 495,087 bytes including metadata. Indexing took 44.72 s with weights already on disk. A clean repeat took 59.51 s and reproduced answers.json byte for byte.
- Warm latency per query was 7.29 ms median and 8.69 ms p95 over 25 calls after one pass. Includes prompting, tokenization, text inference, scoring and selection. This Excludes disk I/O, model loading and sheet rendering.
- Search ran in a separate process. The sheet seeks the original videos only for review. verify.py checks vector norms, output order, winning rows, scores and a changed ID/query case.

## Sources

[CLIP paper](https://arxiv.org/abs/2103.00020) · [Xenova/clip-vit-base-patch32](https://huggingface.co/Xenova/clip-vit-base-patch32/tree/6b7c523703ae26e39be4b03774966f8571c7f523), quantized ONNX export of OpenAI CLIP ViT-B/32. Exact revision and filenames are in main.py. Frame excerpts are from MEVA, Kitware and IARPA, CC BY 4.0, trimmed by AI2SEE and resized and labelled here. See CREDIT.txt for original sources and license. No external application code was copied.

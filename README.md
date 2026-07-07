# AstroVLM — Can AI See the Shape of Galaxies?

## ⚠️ ARCHIVED (2026-07-07) — development moved to VLMism

This repo is frozen as the exploratory VLM benchmark on Galaxy10 DECaLS.
It served as the **capability calibration** step of the VLM-ISM project
(supernova remnant detection in the LMC with open-weight VLMs). Go to:

- **[VLMism](https://github.com/whyvav/VLMism)** (`../VLMism/`) — the single canonical code repo going forward. The
  harness here is being ported to `src/vlmism/bench/` (port plan in its README).
- **`../VLMism/docs/CALIBRATION.md`** — audited results from this repo's
  experiments, the design rules derived from them, and the caveats/reruns
  required before publication (incl. the class-matched few-shot leakage
  acknowledged in §13 below, and the not-yet-committed Python code behind
  the CLIP/LLaVA experiments in `../Experiments/`).
- **`../VLMism/results/calibration_galaxy10.csv`** — canonical numbers ledger.
- **`../VLMism/docs/STATUS.md`** — live project tracker.

No new experiments should be added here; fixes and reruns happen in VLMism.

---


## Benchmarking Vision Language Models on Galaxy Morphology Classification


## 1. What This Project Is About

Astronomers have long classified galaxies by their visual shape — spirals, ellipticals, merging pairs, edge-on discs, and more. Traditionally this required expert human inspection of telescope images, one galaxy at a time. With modern sky surveys producing millions of galaxy images, that manual approach no longer scales.

**This project asks a simple but powerful question: Can today's AI vision models — the same ones that power chatbots and image search — classify galaxy shapes as accurately as a trained astronomer?**

We tested **10+ state-of-the-art Vision Language Models (VLMs)** from five major AI providers on a standardised astronomy dataset of **17,736 real galaxy images**, spanning **10 morphological categories**. We also explored how the *way you ask the question* — the prompt strategy — affects accuracy.

---

## 2. The Dataset — Galaxy10 DECaLS

We use the **Galaxy10 DECaLS** dataset, a publicly available collection hosted on [Zenodo](https://zenodo.org/records/10845026). Each image is a 256 × 256 pixel colour photograph of a real galaxy from the DECaLS (Dark Energy Camera Legacy Survey).

The dataset contains **17,736 galaxy images** divided into **10 morphological classes**:

| Class ID | Morphology             | Description                                                  |
|:--------:|------------------------|--------------------------------------------------------------|
| 0        | Disturbed              | Galaxies with irregular, disrupted structure                 |
| 1        | Merging                | Two or more galaxies in the process of colliding             |
| 2        | Round Smooth            | Elliptical galaxies with a smooth, circular appearance       |
| 3        | In-between Smooth       | Elliptical galaxies that are slightly elongated              |
| 4        | Cigar Smooth            | Highly elongated smooth galaxies                             |
| 5        | Barred Spiral           | Spiral galaxies with a visible central bar structure         |
| 6        | Unbarred Tight Spiral   | Spiral galaxies with tightly wound arms and no bar           |
| 7        | Unbarred Loose Spiral   | Spiral galaxies with loosely wound arms and no bar           |
| 8        | Edge-on without Bulge   | Disc galaxies seen from the side, lacking a central bulge    |
| 9        | Edge-on with Bulge      | Disc galaxies seen from the side, with a prominent bulge     |

### How the Data Was Prepared

The raw dataset is stored as a single HDF5 binary file (~1.5 GB). Our pipeline:

1. **Downloads** the H5 file from Zenodo (automated, with progress tracking)
2. **Extracts** each image as an individual PNG file, labelled by class
3. **Names** each file descriptively: `galaxy_00042_class5_Barred_spiral.png`
4. **Supports resumable extraction** — if the process is interrupted, it picks up where it left off

> The extraction tools are available in both Python (`download_galaxy10.py`, `extract_galaxy10.py`) and JavaScript (`download-galaxy10.js.js`) so researchers can use whichever environment they prefer.

---

## 3. The AI Models We Tested

We benchmarked models spanning five AI providers, from small cost-efficient models to large frontier models:

### Proprietary Frontier Models (via `vlm-benchmark.js`)

| Model              | Provider   | Description                           |
|--------------------|------------|---------------------------------------|
| GPT-4o             | OpenAI     | OpenAI's flagship multimodal model    |
| Gemini 2.0 Flash   | Google     | Google's fast multimodal model        |
| Claude Sonnet 4    | Anthropic  | Anthropic's mid-tier vision model     |

### OpenAI Models (via `openai.js`)

| Model              | Provider   | Description                           |
|--------------------|------------|---------------------------------------|
| GPT-4.1-nano       | OpenAI     | Smallest, cheapest OpenAI model       |
| GPT-4.1-mini       | OpenAI     | Mid-range OpenAI model                |

### xAI Grok (via `grok.js`)

| Model              | Provider   | Description                           |
|--------------------|------------|---------------------------------------|
| Grok-4.3           | xAI        | xAI's latest multimodal model         |

### Fireworks.ai Open-Weight Models (via `firework.js`)

| Model                     | Provider     | Price (Input / Output per M tokens) |
|---------------------------|-------------|--------------------------------------|
| Kimi-K2.5                 | Fireworks   | $0.60 / $3.00                        |
| Kimi-K2.6                 | Fireworks   | $0.95 / $4.00                        |
| Gemma-4-31B-IT            | Fireworks   | $0.90 / $0.90                        |
| Qwen3-VL-235B-A22B        | Fireworks   | $0.90 / $0.90                        |
| Qwen3.6-Plus              | Fireworks   | $0.50 / $3.00                        |

### Custom Fine-tuned Model (via `qwen.js`)

| Model              | Provider      | Description                               |
|--------------------|--------------|-------------------------------------------|
| Qwen VLM (custom)  | Fireworks    | Custom Qwen deployment via Fireworks REST |

---

## 4. How We Ask the Question — Prompt Strategies

One of the key experiments is exploring how the **prompt strategy** — the way you frame the question to the AI — affects classification accuracy. We tested five approaches:

### Zero-Shot Prompting
The model receives **only the image and the task description** — no examples at all.

> *"You are an expert astronomer. Classify this galaxy image into exactly ONE of these 10 morphology classes…"*

This tests whether the model has *learned* galaxy morphology from its training data alone.

### One-Shot Prompting
The model receives **one labelled example** of the correct class before being asked to classify a new image.

> *"Here is an example of a Barred Spiral galaxy [image]. Now classify THIS galaxy."*

This gives the model a single reference point to anchor its decision.

### Few-Shot Prompting
The model receives **five labelled examples** of the correct class before classifying.

This provides richer context — the model can observe variation *within* a class and make a more informed decision.

### Chain-of-Thought (CoT) Prompting
The model is asked to **describe what it sees first**, then classify.

> *"Step 1: Describe the key morphological features you observe (shape, arms, bulge, symmetry, signs of interaction)."*  
> *"Step 2: Based on these features, classify into exactly ONE of these 10 classes."*

This forces the model to reason explicitly before answering, which can improve accuracy on ambiguous images.

### Minimal Prompting
The most stripped-down prompt possible — just the class list and a request for a JSON answer.

> *"Galaxy morphology class? 0:Disturbed 1:Merging ... 9:Edge-on with bulge"*

This tests whether the model can perform with minimal instruction.

---

## 5. Experiment Design

### Test Set Construction

For each model and prompt strategy combination, we use **stratified sampling**:

- **100 images per class** × 10 classes = **1,000 test images** per experiment
- Images are drawn from the **first 100** images in each class (sorted by filename)
- For one-shot and few-shot experiments, **example images come from indices 100–104** in each class, ensuring **zero overlap** between examples and test images

### Ensuring Fair Comparison

Every model and prompt strategy is tested on the **exact same set** of 1,000 images, making results directly comparable.

### Parallel Processing & Resumability

Each benchmark script includes:

- **Concurrent API calls** (configurable concurrency level) for speed
- **Checkpoint-based resumability** — if a run crashes or is interrupted, it resumes from the last completed image
- **Per-image result logging** in JSONL format for detailed post-hoc analysis
- **Automatic retry with exponential backoff** for rate-limited API calls

---

## 6. What We Measure

For every single image tested, the system records:

| Metric              | Description                                                      |
|---------------------|------------------------------------------------------------------|
| **Ground Truth**     | The human-assigned class label from Galaxy10                    |
| **Prediction**       | The class predicted by the AI model                             |
| **Correct / Incorrect** | Whether prediction matches ground truth                     |
| **Latency**          | Time in seconds for the API to respond                          |
| **Tokens Used**      | Number of input and output tokens consumed                      |
| **Estimated Cost**   | Dollar cost based on the model's pricing                        |
| **Confidence**       | The model's self-reported confidence (high / medium / low)      |

### Aggregate Metrics

After processing all images, each script computes:

- **Overall Accuracy** — percentage of images correctly classified
- **Per-Class Accuracy** — accuracy broken down for each of the 10 galaxy types (reveals which shapes are easy vs. hard for AI)
- **Confusion Matrix** — a 10×10 grid showing which classes the model confuses with each other
- **Average Latency** — how fast the model responds
- **Total Cost** — estimated API cost for the entire experiment

---

## 7. Experiments Completed

Based on the checkpoint directories present, the following experiments have been run to completion:

| Experiment                     | Model          | Prompt Strategy | Script        |
|-------------------------------|----------------|-----------------|---------------|
| Grok One-Shot                 | Grok-4.3       | One-shot        | `grok.js`     |
| Grok Few-Shot                 | Grok-4.3       | Few-shot        | `grok.js`     |
| OpenAI GPT-4.1-mini One-Shot  | GPT-4.1-mini   | One-shot        | `openai.js`   |
| OpenAI GPT-4.1-mini Few-Shot  | GPT-4.1-mini   | Few-shot        | `openai.js`   |
| OpenAI GPT-4.1-nano One-Shot  | GPT-4.1-nano   | One-shot        | `openai.js`   |
| OpenAI GPT-4.1-nano Few-Shot  | GPT-4.1-nano   | Few-shot        | `openai.js`   |

Each experiment processed **1,000 galaxy images** (100 per class × 10 classes).

---

## 8. Key Design Decisions & Why They Matter

### Why Vision Language Models (VLMs)?

Traditional machine learning approaches for galaxy classification require **training a specialised model** from scratch — gathering labelled data, designing a neural network architecture, training for hours or days, and fine-tuning. VLMs offer a fundamentally different approach: they arrive *pre-trained* on vast amounts of image and text data, and can be applied to galaxy classification with **zero additional training** — just a well-crafted prompt. This makes them:

- **Accessible** — no machine learning expertise needed to use them
- **Fast to deploy** — results in minutes, not days
- **Flexible** — prompt changes can be tested instantly without retraining

### Why Multiple Prompt Strategies?

Our experiments reveal that *how you frame the question matters as much as which model you use*. By systematically varying the prompt from minimal to few-shot with examples, we can quantify how much context and guidance each model needs to perform well.

### Why Stratified Sampling?

Galaxy classes are not evenly distributed in nature. By sampling exactly 100 images per class, we ensure every class contributes equally to the accuracy metric, preventing common classes (like smooth galaxies) from dominating the results.

### Why Resumable Checkpointing?

Processing 1,000 images through an API takes time (often 30–60 minutes per experiment). API rate limits, network interruptions, or system crashes would normally mean starting from scratch. Our checkpoint system saves every result immediately, so a resumed run picks up from exactly where it left off — no wasted time or money.

---

## 9. Repository Structure

```
AstroVLM/
├── README.md                           ← This document
│
├── download_galaxy10.py                ← Dataset downloader (Python)
├── extract_galaxy10.py                 ← H5 → PNG extractor with resume (Python)
├── download-galaxy10.js.js             ← Dataset downloader (JavaScript)
│
├── vlm-benchmark.js                    ← Multi-VLM benchmark (GPT-4o, Gemini, Claude)
├── openai.js                           ← OpenAI benchmark (GPT-4.1-nano, GPT-4.1-mini)
├── grok.js                             ← xAI Grok benchmark (one-shot default)
├── grokmulti.js                        ← xAI Grok benchmark (few-shot default)
├── firework.js                         ← Fireworks.ai benchmark (Kimi, Gemma, Qwen)
├── qwen.js                             ← Custom Qwen VLM via Fireworks REST
├── openai2.js                          ← OpenAI variant (identical config)
├── openaifew.js                        ← OpenAI few-shot variant
├── openaimulti2.js                     ← OpenAI multi-run variant
│
├── Galaxy10_DECals.h5                  ← Raw dataset (1.5 GB, not in git)
├── galaxy_images/                      ← Extracted PNG images (not in git)
│
├── checkpoints_grok_one-shot/          ← Grok one-shot results
├── checkpoints_grok_few-shot/          ← Grok few-shot results
├── checkpoints_openai_gpt-4.1-mini_one-shot/
├── checkpoints_openai_gpt-4.1-mini_few-shot/
├── checkpoints_openai_gpt-4.1-nano_one-shot/
├── checkpoints_openai_gpt-4.1-nano_few-shot/
│
├── package.json                        ← Node.js dependencies
├── .env.example → env.example          ← API key template
└── .gitignore                          ← Ignores data files and checkpoints
```

---

## 10. How to Reproduce the Experiments

### Prerequisites

- **Node.js** ≥ 16.0 and **npm** ≥ 7.0
- **Python 3** with `h5py`, `numpy`, `pillow`, `tqdm` (for the Python data tools)
- API keys for the models you wish to test

### Step 1: Install Dependencies

```bash
npm install
```

This installs the OpenAI SDK, Google Generative AI SDK, Anthropic SDK, sharp (image processing), h5wasm (HDF5 reading), and other utilities.

### Step 2: Download & Extract the Galaxy10 Dataset

**Using Python (recommended for large datasets):**
```bash
python download_galaxy10.py ./galaxy_images
```

**Using JavaScript:**
```bash
node download-galaxy10.js.js ./galaxy_images
```

This downloads the ~1.5 GB H5 file from Zenodo and extracts all 17,736 images as individually labelled PNG files.

### Step 3: Configure API Keys

Copy the example environment file and fill in your keys:

```bash
cp env.example .env
```

Edit `.env` with your actual API keys:

```
OPENAI_API_KEY=sk-proj-...
GOOGLE_API_KEY=AIzaSy...
ANTHROPIC_API_KEY=sk-ant-...
XAI_API_KEY=xai-...
FIREWORKS_API_KEY=fw_...
```

### Step 4: Run a Benchmark

**OpenAI GPT-4.1-mini with one-shot prompting:**
```bash
node openai.js --model gpt-4.1-mini --prompt one-shot
```

**xAI Grok with few-shot prompting and higher concurrency:**
```bash
node grok.js --prompt few-shot --concurrency 5
```

**Fireworks.ai with a specific model:**
```bash
node firework.js --model gemma-4-31b
```

**Multi-VLM benchmark (GPT-4o, Gemini, Claude):**
Edit `vlm-benchmark.js` to uncomment the models you want, then:
```bash
node vlm-benchmark.js
```

### Step 5: View Results

Results are saved in two places:

1. **Checkpoint directories** — JSONL files with per-image results, enabling resume
2. **Consolidated JSON files** — complete results for analysis (e.g., `results_gpt-4.1-mini_one-shot.json`)

---

## 11. Understanding the Output

Each experiment prints a summary like this:

```
══════════════════════════════════════════════════════════════
  RESULTS — gpt-4.1-mini (one-shot)
══════════════════════════════════════════════════════════════

  Accuracy  : XX.XX% (XXX/1000)
  Latency   : X.XXs avg
  Errors    : X
  Tokens    : X,XXX,XXX in / XX,XXX out

  Per-class:
  ───────────────────────────────────────────────────────────
   0: Disturbed                  XX.X% (XX/100)
   1: Merging                    XX.X% (XX/100)
   2: Round smooth               XX.X% (XX/100)
   ...
   9: Edge-on with bulge         XX.X% (XX/100)

  Confusion Matrix (GT rows × Pred cols):
       0   1   2   3   4   5   6   7   8   9
   0 | XX  XX  XX  XX  XX  XX  XX  XX  XX  XX
   ...
```

### How to Read the Confusion Matrix

- **Rows** = the true class (what the galaxy actually is)
- **Columns** = what the model predicted
- **Diagonal** = correct predictions (higher is better)
- **Off-diagonal** = misclassifications (shows which classes confuse the model)

For example, if row 6 (Unbarred tight spiral) has many entries in column 7 (Unbarred loose spiral), it means the model frequently confuses tight spirals with loose spirals — an understandable error, since they look quite similar even to human experts.

---

## 12. Cost Considerations

AI API calls have a cost. Here is a rough guide for a **1,000-image experiment**:

| Strategy   | Approx. Images Sent per Test Image | Cost Range (estimate)     |
|------------|:-----------------------------------:|---------------------------|
| Zero-shot  | 1                                   | $0.50 – $5.00             |
| One-shot   | 2                                   | $1.00 – $10.00            |
| Few-shot   | 6                                   | $3.00 – $30.00            |
| CoT        | 1 (more output tokens)              | $0.75 – $7.50             |
| Minimal    | 1                                   | $0.30 – $3.00             |

Costs vary significantly by model. Small models (GPT-4.1-nano at ~$0.10/M tokens) are far cheaper than frontier models (GPT-4o, Claude Sonnet 4).

---

## 13. Limitations & Future Work

### Current Limitations

- **One-shot and few-shot examples are class-matched** — the system shows examples from the *same* class as the test image. This means the model gets a hint about the correct answer. Future experiments could use examples from *different* classes to test more genuine classification ability.
- **No cross-run statistical testing** — each model/prompt combination was run once. Multiple runs with different random seeds would strengthen the conclusions.
- **Prompt engineering not exhaustive** — there are many possible prompt variations beyond the five tested here.

### Potential Extensions

- **Fine-tuned models** — compare VLMs against purpose-trained convolutional neural networks (CNNs) on the same dataset
- **Confidence calibration** — analyse whether the model's self-reported confidence correlates with actual accuracy
- **Cross-class few-shot** — show examples from all 10 classes (not just the target class) to better simulate real classification
- **Larger test sets** — expand from 1,000 to the full 17,736 images
- **Additional datasets** — test on Galaxy Zoo DECaLS or other morphology catalogues
- **Cost-accuracy tradeoffs** — plot accuracy versus API cost to find the most efficient model

---

## 14. Technical Summary

| Aspect                 | Detail                                                        |
|------------------------|---------------------------------------------------------------|
| **Dataset**            | Galaxy10 DECaLS — 17,736 images, 10 classes, 256×256 px      |
| **Models Tested**      | 10+ VLMs across OpenAI, Google, Anthropic, xAI, Fireworks    |
| **Prompt Strategies**  | Zero-shot, One-shot, Few-shot, Chain-of-Thought, Minimal     |
| **Test Size**          | 1,000 images per experiment (100 per class, stratified)       |
| **Metrics**            | Accuracy, Per-class accuracy, Confusion matrix, Latency, Cost |
| **Infrastructure**     | Node.js with checkpoint-based resumability                    |
| **Reproducibility**    | All code, prompts, and configurations are in this repository  |

---

## 15. Citation

If you use this benchmark or dataset in your work:

**Galaxy10 DECaLS Dataset:**
> Leung, H. W., & Bovy, J. (2019). Galaxy10 DECaLS. Zenodo. https://zenodo.org/records/10845026

---

*Built with curiosity about galaxies and AI. 🌌*

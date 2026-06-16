#!/usr/bin/env node

/**
 * VLM Benchmark — OpenAI (Parallel + Prompt Strategies)
 * =======================================================
 * Galaxy10 morphology classification benchmark
 *
 * Image split per class:
 *   - Test set:  first 100 images (indices 0–99)
 *   - Examples:  next 5 images (indices 100–104), never overlap with test
 *   - One-shot:  1 example per class (index 100)
 *   - Few-shot:  5 examples per class (indices 100–104)
 *
 * Usage:
 *   node benchmark-openai.js --model gpt-4.1-nano --prompt zero
 *   node benchmark-openai.js --model gpt-4.1-nano --prompt one-shot
 *   node benchmark-openai.js --model gpt-4.1-nano --prompt few-shot
 *   node benchmark-openai.js --model gpt-4.1-nano --prompt cot
 *   node benchmark-openai.js --model gpt-4.1-nano --prompt minimal
 *   node benchmark-openai.js --model gpt-4.1-mini --prompt few-shot --concurrency 5
 */

const fs = require('fs');
const path = require('path');
require('dotenv').config();

// ============================================================
// CLI ARGS
// ============================================================
function getArg(name, defaultVal) {
  const idx = process.argv.indexOf(`--${name}`);
  if (idx === -1) return defaultVal;
  return process.argv[idx + 1] || defaultVal;
}

const MODEL = getArg('model', 'gpt-4.1-nano');
const PROMPT_STRATEGY = getArg('prompt', 'few-shot');
const IMAGES_PER_CLASS = parseInt(getArg('per-class', '100'));
const CONCURRENCY = parseInt(getArg('concurrency', '3'));
const EXAMPLES_PER_CLASS = 5;  // reserved for few-shot (indices 100–104)

const VLM_NAME = `${MODEL}_${PROMPT_STRATEGY}`;
const IMAGE_DIR = './galaxy_images';
const CHECKPOINT_DIR = `./checkpoints_openai_${VLM_NAME}`;
const MAX_RETRIES = 3;

const CLASSES = [
  "Disturbed", "Merging", "Round smooth",
  "In-between smooth", "Cigar smooth", "Barred spiral",
  "Unbarred tight spiral", "Unbarred loose spiral",
  "Edge-on without bulge", "Edge-on with bulge"
];

// ============================================================
// PROMPT TEMPLATES
// ============================================================
const PROMPTS = {
  zero: `You are an expert astronomer. Classify this galaxy image into exactly ONE of these 10 morphology classes:

0: Disturbed
1: Merging
2: Round smooth
3: In-between smooth
4: Cigar smooth
5: Barred spiral
6: Unbarred tight spiral
7: Unbarred loose spiral
8: Edge-on without bulge
9: Edge-on with bulge

Respond with ONLY a JSON object like this, nothing else:
{"class_id": 5, "class_name": "Barred spiral", "confidence": "high"}`,

  cot: `You are an expert astronomer. Look at this galaxy image carefully.

Step 1: Describe the key morphological features you observe (shape, arms, bulge, symmetry, signs of interaction).
Step 2: Based on these features, classify into exactly ONE of these 10 classes:

0: Disturbed  1: Merging  2: Round smooth  3: In-between smooth  4: Cigar smooth
5: Barred spiral  6: Unbarred tight spiral  7: Unbarred loose spiral
8: Edge-on without bulge  9: Edge-on with bulge

Format:
DESCRIPTION: <one sentence>
ANSWER: {"class_id": N, "class_name": "...", "confidence": "high/medium/low"}`,

  minimal: `Galaxy morphology class?
0:Disturbed 1:Merging 2:Round smooth 3:In-between smooth 4:Cigar smooth 5:Barred spiral 6:Unbarred tight spiral 7:Unbarred loose spiral 8:Edge-on without bulge 9:Edge-on with bulge
{"class_id": N}`,

  "one-shot": `You are an expert astronomer. I will show you one labeled example galaxy, then classify a new galaxy into one of 10 classes.

0: Disturbed  1: Merging  2: Round smooth  3: In-between smooth  4: Cigar smooth
5: Barred spiral  6: Unbarred tight spiral  7: Unbarred loose spiral
8: Edge-on without bulge  9: Edge-on with bulge

EXAMPLE:`,

  "few-shot": `You are an expert astronomer. I will show you 5 labeled example galaxies, then classify a new galaxy into one of 10 classes.

0: Disturbed  1: Merging  2: Round smooth  3: In-between smooth  4: Cigar smooth
5: Barred spiral  6: Unbarred tight spiral  7: Unbarred loose spiral
8: Edge-on without bulge  9: Edge-on with bulge

EXAMPLES:`,
};

// ============================================================
// IMAGE BUCKETS — sort all files by class once
// ============================================================
let bucketsCache = null;

function getClassBuckets() {
  if (bucketsCache) return bucketsCache;
  const files = fs.readdirSync(IMAGE_DIR).filter(f => f.endsWith('.png')).sort();
  const buckets = {};
  for (let i = 0; i < 10; i++) buckets[i] = [];
  for (const f of files) {
    const match = f.match(/class(\d+)/);
    if (match) {
      const c = parseInt(match[1]);
      if (c >= 0 && c <= 9) buckets[c].push(f);
    }
  }
  bucketsCache = buckets;
  return buckets;
}

// ============================================================
// STRATIFIED SAMPLE — first N per class (test set)
// ============================================================
function stratifiedSample(perClass) {
  const buckets = getClassBuckets();
  const selected = [];
  for (let c = 0; c < 10; c++) {
    const available = buckets[c];
    const n = Math.min(perClass, available.length);
    for (let i = 0; i < n; i++) {
      selected.push({ file: available[i], label: c });
    }
    console.log(`  Class ${c} (${CLASSES[c].padEnd(25)}): ${n} test / ${available.length} total`);
  }
  return selected;
}

// ============================================================
// EXAMPLE IMAGE LOADER — indices [perClass .. perClass+count) per class
// ============================================================
let exampleCache = null;

function loadExampleImages(count) {
  if (exampleCache && exampleCache.count === count) return exampleCache.data;

  const buckets = getClassBuckets();
  const startIdx = IMAGES_PER_CLASS; // examples start after test images
  const data = {};

  for (let c = 0; c < 10; c++) {
    const available = buckets[c];
    const endIdx = Math.min(startIdx + count, available.length);
    data[c] = [];
    for (let i = startIdx; i < endIdx; i++) {
      const imgPath = path.join(IMAGE_DIR, available[i]);
      data[c].push({
        file: available[i],
        base64: fs.readFileSync(imgPath).toString('base64'),
      });
    }
  }

  const totalLoaded = Object.values(data).reduce((s, arr) => s + arr.length, 0);
  console.log(`  ✓ Loaded ${totalLoaded} example images (${count} per class, indices ${startIdx}–${startIdx + count - 1})\n`);

  exampleCache = { count, data };
  return data;
}

// ============================================================
// BUILD MESSAGE CONTENT
// ============================================================
function buildMessageContent(imageBase64, label) {
  // Zero-shot, CoT, Minimal — just prompt + test image
  if (PROMPT_STRATEGY === 'zero' || PROMPT_STRATEGY === 'cot' || PROMPT_STRATEGY === 'minimal') {
    return [
      { type: "text", text: PROMPTS[PROMPT_STRATEGY] },
      { type: "image_url", image_url: { url: `data:image/png;base64,${imageBase64}` } },
    ];
  }

  // One-shot — 1 example from SAME class as test image (2 images total)
  if (PROMPT_STRATEGY === 'one-shot') {
    const examples = loadExampleImages(1);
    const content = [{ type: "text", text: PROMPTS["one-shot"] }];

    if (examples[label] && examples[label].length > 0) {
      content.push({ type: "text", text: `This is Class ${label}: ${CLASSES[label]}` });
      content.push({ type: "image_url", image_url: { url: `data:image/png;base64,${examples[label][0].base64}` } });
    }

    content.push({ type: "text", text: `\nNow classify THIS galaxy. Respond with ONLY a JSON object:\n{"class_id": N, "class_name": "...", "confidence": "high/medium/low"}` });
    content.push({ type: "image_url", image_url: { url: `data:image/png;base64,${imageBase64}` } });
    return content;
  }

  // Few-shot — 5 examples from SAME class as test image (6 images total)
  if (PROMPT_STRATEGY === 'few-shot') {
    const examples = loadExampleImages(EXAMPLES_PER_CLASS);
    const content = [{ type: "text", text: PROMPTS["few-shot"] }];

    content.push({ type: "text", text: `These are all Class ${label}: ${CLASSES[label]}` });
    if (examples[label]) {
      for (const ex of examples[label]) {
        content.push({ type: "image_url", image_url: { url: `data:image/png;base64,${ex.base64}` } });
      }
    }

    content.push({ type: "text", text: `\nNow classify THIS galaxy. Respond with ONLY a JSON object:\n{"class_id": N, "class_name": "...", "confidence": "high/medium/low"}` });
    content.push({ type: "image_url", image_url: { url: `data:image/png;base64,${imageBase64}` } });
    return content;
  }

  return [
    { type: "text", text: PROMPTS.zero },
    { type: "image_url", image_url: { url: `data:image/png;base64,${imageBase64}` } },
  ];
}

// ============================================================
// CHECKPOINT MANAGER
// ============================================================
class CheckpointManager {
  constructor(dir) {
    this.dir = dir;
    if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
  }
  get resultsFile() { return path.join(this.dir, 'results.jsonl'); }
  get stateFile() { return path.join(this.dir, 'state.json'); }

  loadState() {
    if (fs.existsSync(this.stateFile)) return JSON.parse(fs.readFileSync(this.stateFile, 'utf8'));
    return { processed_files: [], total_processed: 0, failed_count: 0 };
  }
  saveState(state) {
    state.timestamp = new Date().toISOString();
    fs.writeFileSync(this.stateFile, JSON.stringify(state, null, 2));
  }
  appendResults(results) {
    fs.appendFileSync(this.resultsFile, results.map(r => JSON.stringify(r)).join('\n') + '\n');
  }
  loadAllResults() {
    if (!fs.existsSync(this.resultsFile)) return [];
    return fs.readFileSync(this.resultsFile, 'utf8').split('\n').filter(l => l.trim()).map(l => JSON.parse(l));
  }
}

// ============================================================
// HELPERS
// ============================================================
function extractLabelFromFilename(f) {
  const m = f.match(/class(\d+)/);
  return m ? parseInt(m[1]) : -1;
}

function parseResponse(text) {
  try {
    const m = text.match(/\{[\s\S]*\}/);
    if (m) {
      const d = JSON.parse(m[0]);
      if (typeof d.class_id === 'number' && d.class_id >= 0 && d.class_id <= 9) return d.class_id;
    }
  } catch (e) {}
  return -1;
}

// ============================================================
// API CALLER
// ============================================================
async function callModel(client, imageBase64, label) {
  const maxTokens = PROMPT_STRATEGY === 'cot' ? 500 : 200;
  for (let attempt = 0; attempt < MAX_RETRIES; attempt++) {
    try {
      const start = Date.now();
      const response = await client.chat.completions.create({
        model: MODEL,
        messages: [{ role: "user", content: buildMessageContent(imageBase64, label) }],
        max_tokens: maxTokens,
      });
      const latency = (Date.now() - start) / 1000;
      const usage = response.usage || {};
      return {
        text: response.choices[0].message.content,
        latency, status: "success",
        tokens_in: usage.prompt_tokens || 0,
        tokens_out: usage.completion_tokens || 0,
      };
    } catch (error) {
      const isRL = error.status === 429 || (error.message || '').toLowerCase().includes('rate');
      if (isRL && attempt < MAX_RETRIES - 1) {
        await new Promise(r => setTimeout(r, Math.pow(2, attempt + 1) * 1000));
      } else if (isRL) {
        return { text: "", latency: 0, status: "rate_limit_exceeded", tokens_in: 0, tokens_out: 0 };
      } else {
        return { text: "", latency: 0, status: `api_error: ${error.message?.substring(0, 80)}`, tokens_in: 0, tokens_out: 0 };
      }
    }
  }
}

// ============================================================
// PROCESS SINGLE IMAGE
// ============================================================
async function processImage(client, file, label) {
  try {
    const imgBase64 = fs.readFileSync(path.join(IMAGE_DIR, file)).toString('base64');
    const { text, latency, status, tokens_in, tokens_out } = await callModel(client, imgBase64, label);
    if (status === "success") {
      const predicted = parseResponse(text);
      return {
        vlm: VLM_NAME, model: MODEL, prompt_strategy: PROMPT_STRATEGY,
        image_file: file, ground_truth: label, ground_truth_name: CLASSES[label],
        predicted, predicted_name: predicted >= 0 ? CLASSES[predicted] : "PARSE_ERROR",
        is_correct: predicted === label,
        latency_sec: Math.round(latency * 100) / 100,
        tokens_in, tokens_out, error_status: null,
        timestamp: new Date().toISOString(),
      };
    }
    return {
      vlm: VLM_NAME, model: MODEL, prompt_strategy: PROMPT_STRATEGY,
      image_file: file, ground_truth: label, ground_truth_name: CLASSES[label],
      predicted: -1, predicted_name: "ERROR", is_correct: false,
      latency_sec: 0, tokens_in: 0, tokens_out: 0, error_status: status,
      timestamp: new Date().toISOString(),
    };
  } catch (error) {
    return {
      vlm: VLM_NAME, model: MODEL, prompt_strategy: PROMPT_STRATEGY,
      image_file: file, ground_truth: label, ground_truth_name: CLASSES[label],
      predicted: -1, predicted_name: "EXCEPTION", is_correct: false,
      latency_sec: 0, tokens_in: 0, tokens_out: 0,
      error_status: `exception: ${error.message?.substring(0, 80)}`,
      timestamp: new Date().toISOString(),
    };
  }
}

// ============================================================
// MAIN
// ============================================================
async function main() {
  const validPrompts = ['zero', 'one-shot', 'few-shot', 'cot', 'minimal'];
  if (!validPrompts.includes(PROMPT_STRATEGY)) {
    console.error(`❌ Invalid --prompt: ${PROMPT_STRATEGY}\n   Valid: ${validPrompts.join(', ')}`);
    process.exit(1);
  }

  console.log("╔══════════════════════════════════════════════════════════════╗");
  console.log(`║  OpenAI: ${MODEL.padEnd(50)} ║`);
  console.log(`║  Prompt: ${PROMPT_STRATEGY.padEnd(10)} | Concurrency: ${String(CONCURRENCY).padEnd(3)} | Per-class: ${String(IMAGES_PER_CLASS).padEnd(4)} ║`);
  console.log("╚══════════════════════════════════════════════════════════════╝\n");

  if (!process.env.OPENAI_API_KEY) { console.error("❌ Missing OPENAI_API_KEY in .env"); process.exit(1); }
  console.log("✓ API key loaded");

  if (!fs.existsSync(IMAGE_DIR)) { console.error(`❌ ${IMAGE_DIR} not found`); process.exit(1); }

  // Pre-load examples
  if (PROMPT_STRATEGY === 'one-shot') {
    console.log("  Loading 1 example per class...");
    loadExampleImages(1);
  } else if (PROMPT_STRATEGY === 'few-shot') {
    console.log(`  Loading ${EXAMPLES_PER_CLASS} examples per class...`);
    loadExampleImages(EXAMPLES_PER_CLASS);
  } else {
    console.log();
  }

  // Test set
  console.log(`Test set: first ${IMAGES_PER_CLASS} images per class\n`);
  const samples = stratifiedSample(IMAGES_PER_CLASS);
  console.log(`\n✓ ${samples.length} test images selected\n`);

  // Checkpoint
  const ckpt = new CheckpointManager(CHECKPOINT_DIR);
  const state = ckpt.loadState();
  const processedSet = new Set(state.processed_files || []);
  const remaining = samples.filter(s => !processedSet.has(s.file));

  if (remaining.length < samples.length)
    console.log(`✓ Resuming: ${samples.length - remaining.length} done, ${remaining.length} remaining\n`);
  if (remaining.length === 0) { console.log("✓ All done!\n"); printSummary(ckpt); return; }

  const OpenAI = require('openai').default;
  const client = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });

  const startTime = Date.now();
  let completed = 0, correctCount = 0;

  // Parallel batches
  for (let i = 0; i < remaining.length; i += CONCURRENCY) {
    const batch = remaining.slice(i, i + CONCURRENCY);
    const results = await Promise.all(
      batch.map(({ file, label }) => processImage(client, file, label))
    );

    ckpt.appendResults(results);
    for (const r of results) {
      processedSet.add(r.image_file);
      if (r.is_correct) correctCount++;
      if (r.predicted === -1) state.failed_count = (state.failed_count || 0) + 1;
    }
    state.processed_files = [...processedSet];
    state.total_processed = processedSet.size;
    ckpt.saveState(state);

    completed += results.length;
    const bc = results.filter(r => r.is_correct).length;
    const be = results.filter(r => r.predicted === -1).length;
    const el = ((Date.now() - startTime) / 1000).toFixed(0);
    const eta = ((Date.now() - startTime) / completed * (remaining.length - completed) / 1000 / 60).toFixed(1);
    console.log(
      `  [${String(completed).padStart(4)}/${remaining.length}] ` +
      `✅ ${bc}/${batch.length}` +
      (be > 0 ? `  ⚠️ ${be} err` : '') +
      `  | ${el}s | ETA: ${eta}min | Acc: ${(correctCount / completed * 100).toFixed(1)}%`
    );
  }

  printSummary(ckpt);
  const allResults = ckpt.loadAllResults();
  const outFile = `results_${VLM_NAME}.json`;
  fs.writeFileSync(outFile, JSON.stringify(allResults, null, 2));
  console.log(`  ✓ Results: ${outFile}\n  ✓ Checkpoints: ${CHECKPOINT_DIR}/\n`);
}

function printSummary(ckpt) {
  const all = ckpt.loadAllResults();
  console.log("\n" + "═".repeat(62));
  console.log(`  RESULTS — ${MODEL} (${PROMPT_STRATEGY})`);
  console.log("═".repeat(62));
  const valid = all.filter(r => r.predicted !== -1);
  const tc = valid.filter(r => r.is_correct).length;
  const acc = valid.length > 0 ? (tc / valid.length * 100).toFixed(2) : "N/A";
  const lat = valid.length > 0 ? (valid.reduce((s, r) => s + r.latency_sec, 0) / valid.length).toFixed(2) : "N/A";
  const errs = all.filter(r => r.predicted === -1).length;
  const si = all.reduce((s, r) => s + (r.tokens_in || 0), 0);
  const so = all.reduce((s, r) => s + (r.tokens_out || 0), 0);
  console.log(`\n  Accuracy  : ${acc}% (${tc}/${valid.length})`);
  console.log(`  Latency   : ${lat}s avg`);
  console.log(`  Errors    : ${errs}`);
  console.log(`  Tokens    : ${si.toLocaleString()} in / ${so.toLocaleString()} out`);
  console.log("\n  Per-class:");
  console.log("  " + "─".repeat(55));
  for (let c = 0; c < 10; c++) {
    const cr = valid.filter(r => r.ground_truth === c);
    const cc = cr.filter(r => r.is_correct).length;
    const ca = cr.length > 0 ? (cc / cr.length * 100).toFixed(1) : "N/A";
    console.log(`  ${String(c).padStart(2)}: ${CLASSES[c].padEnd(25)} ${String(ca).padStart(6)}% (${cc}/${cr.length})`);
  }
  console.log("\n  Confusion Matrix (GT rows × Pred cols):");
  console.log("  " + "     " + Array.from({length:10},(_,i)=>String(i).padStart(4)).join(""));
  for (let gt = 0; gt < 10; gt++) {
    const row = Array(10).fill(0);
    valid.filter(r => r.ground_truth === gt).forEach(r => { if (r.predicted >= 0 && r.predicted <= 9) row[r.predicted]++; });
    console.log(`  ${String(gt).padStart(2)} | ${row.map(v=>String(v).padStart(4)).join("")}`);
  }
  console.log("═".repeat(62));
}

main().catch(err => { console.error(`\n❌ ${err.message}`); process.exit(1); });
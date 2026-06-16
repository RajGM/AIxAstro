#!/usr/bin/env node

/**
 * VLM Benchmark — Fireworks.ai (Open-Weight Vision Models)
 * =========================================================
 * Galaxy10 morphology classification benchmark
 *
 * Models (select via --model flag):
 *   qwen3-vl-8b    → Qwen3-VL 8B   ($0.20/M tokens)  — small, fast
 *   llama4-scout   → Llama 4 Scout  ($0.50/M tokens)  — Meta's latest multimodal
 *   qwen3-vl-30b   → Qwen3-VL 30B  ($0.50/M tokens)  — larger, better reasoning
 *
 * Setup:
 *   1. npm install dotenv openai
 *   2. Create .env with: FIREWORKS_API_KEY=fw_...
 *   3. Place galaxy images in ./galaxy_images/
 *   4. node benchmark-fireworks.js --model qwen3-vl-8b
 *
 * Usage:
 *   node benchmark-fireworks.js --model qwen3-vl-8b
 *   node benchmark-fireworks.js --model llama4-scout
 *   node benchmark-fireworks.js --model qwen3-vl-30b
 *   node benchmark-fireworks.js --model qwen3-vl-8b --per-class 200
 *
 * Features:
 *   ✓ 3 open-weight vision models via one script
 *   ✓ Stratified sampling: 100 images per class (1,000 total)
 *   ✓ Resumable: crashes don't lose progress
 *   ✓ Checkpointing: results saved after each image
 *   ✓ Per-class accuracy breakdown + confusion matrix
 */

const fs = require('fs');
const path = require('path');
require('dotenv').config();

// ============================================================
// MODEL REGISTRY
// ============================================================
const MODEL_REGISTRY = {
  "kimi-k2.5": {
    fireworksModel: "accounts/fireworks/models/kimi-k2p5",
    displayName: "Kimi-K2.5",
    costPerMInput: 0.60,
    costPerMOutput: 3.00,
  },
  "kimi-k2.6": {
    fireworksModel: "accounts/fireworks/models/kimi-k2p6",
    displayName: "Kimi-K2.6",
    costPerMInput: 0.95,
    costPerMOutput: 4.00,
  },
  "gemma-4-31b": {
    fireworksModel: "accounts/fireworks/models/gemma-4-31b-it",
    displayName: "Gemma-4-31B-IT",
    costPerMInput: 0.90,
    costPerMOutput: 0.90,
  },
  "qwen3-vl-235b": {
    fireworksModel: "accounts/fireworks/models/qwen3-vl-235b-a22b-instruct",
    displayName: "Qwen3-VL-235B-A22B",
    costPerMInput: 0.90,
    costPerMOutput: 0.90,
  },
  "qwen3.6-plus": {
    fireworksModel: "accounts/fireworks/models/qwen3p6-plus",
    displayName: "Qwen3.6-Plus",
    costPerMInput: 0.50,
    costPerMOutput: 3.00,
  },
};

// ============================================================
// CLI ARGS
// ============================================================
function parseArgs() {
  const args = process.argv.slice(2);
  let modelKey = "kimi-k2.6";
  let perClass = 100;

  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--model' && args[i + 1]) modelKey = args[i + 1];
    if (args[i] === '--per-class' && args[i + 1]) perClass = parseInt(args[i + 1]) || 100;
  }

  if (!MODEL_REGISTRY[modelKey]) {
    console.error(`❌ Unknown model: ${modelKey}`);
    console.error(`Available: ${Object.keys(MODEL_REGISTRY).join(', ')}`);
    process.exit(1);
  }

  return { modelKey, perClass };
}

const { modelKey, perClass: IMAGES_PER_CLASS } = parseArgs();
const MODEL_CONFIG = MODEL_REGISTRY[modelKey];

// ============================================================
// CONFIGURATION
// ============================================================
const BASE_URL = "https://api.fireworks.ai/inference/v1";
const VLM_NAME = MODEL_CONFIG.displayName;

const IMAGE_DIR = './galaxy_images';
const CHECKPOINT_DIR = `./checkpoints_fireworks_${modelKey}`;
const SLEEP_BETWEEN_MS = 500;
const MAX_RETRIES = 3;

const CLASSES = [
  "Disturbed", "Merging", "Round smooth",
  "In-between smooth", "Cigar smooth", "Barred spiral",
  "Unbarred tight spiral", "Unbarred loose spiral",
  "Edge-on without bulge", "Edge-on with bulge"
];

const PROMPT = `Classify this galaxy image into exactly ONE of these 10 morphology classes. Do NOT explain your reasoning. Output ONLY the JSON object.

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

Output ONLY this JSON, no other text:
{"class_id": 5, "class_name": "Barred spiral", "confidence": "high"}`;

// ============================================================
// CHECKPOINT MANAGER
// ============================================================
class CheckpointManager {
  constructor(dir) {
    this.dir = dir;
    if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
  }

  get resultsFile() { return path.join(this.dir, `results.jsonl`); }
  get stateFile() { return path.join(this.dir, `state.json`); }

  loadState() {
    if (fs.existsSync(this.stateFile)) {
      return JSON.parse(fs.readFileSync(this.stateFile, 'utf8'));
    }
    return { processed_files: [], total_processed: 0, failed_count: 0 };
  }

  saveState(state) {
    state.timestamp = new Date().toISOString();
    fs.writeFileSync(this.stateFile, JSON.stringify(state, null, 2));
  }

  appendResult(result) {
    fs.appendFileSync(this.resultsFile, JSON.stringify(result) + '\n');
  }

  loadAllResults() {
    if (!fs.existsSync(this.resultsFile)) return [];
    return fs.readFileSync(this.resultsFile, 'utf8')
      .split('\n').filter(l => l.trim()).map(l => JSON.parse(l));
  }
}

// ============================================================
// HELPERS
// ============================================================
function extractLabelFromFilename(filename) {
  const match = filename.match(/class(\d+)/);
  return match ? parseInt(match[1]) : -1;
}

function parseResponse(text) {
  try {
    const jsonMatch = text.match(/\{[\s\S]*\}/);
    if (jsonMatch) {
      const data = JSON.parse(jsonMatch[0]);
      if (typeof data.class_id === 'number' && data.class_id >= 0 && data.class_id <= 9) {
        return data.class_id;
      }
    }
  } catch (e) { /* parse error */ }
  return -1;
}

function stratifiedSample(imageDir, perClass) {
  const files = fs.readdirSync(imageDir).filter(f => f.endsWith('.png')).sort();
  const buckets = {};
  for (let i = 0; i < 10; i++) buckets[i] = [];

  for (const f of files) {
    const label = extractLabelFromFilename(f);
    if (label >= 0 && label <= 9) {
      buckets[label].push(f);
    }
  }

  const selected = [];
  for (let c = 0; c < 10; c++) {
    const available = buckets[c];
    const n = Math.min(perClass, available.length);
    for (let i = 0; i < n; i++) {
      selected.push({ file: available[i], label: c });
    }
    console.log(`  Class ${c} (${CLASSES[c].padEnd(25)}): ${n}/${available.length} images`);
  }

  return selected;
}

// ============================================================
// API CALLER — Fireworks (OpenAI-compatible)
// ============================================================
async function callModel(imageBase64) {
  const OpenAI = require('openai').default;
  const client = new OpenAI({
    apiKey: process.env.FIREWORKS_API_KEY,
    baseURL: BASE_URL,
  });

  for (let attempt = 0; attempt < MAX_RETRIES; attempt++) {
    try {
      const start = Date.now();
      const response = await client.chat.completions.create({
        model: MODEL_CONFIG.fireworksModel,
        messages: [
          {
            role: "user",
            content: [
              { type: "text", text: PROMPT },
              {
                type: "image_url",
                image_url: { url: `data:image/png;base64,${imageBase64}` },
              },
            ],
          },
        ],
      });
      const latency = (Date.now() - start) / 1000;
      const text = response.choices[0].message.content;
      const usage = response.usage || {};
      return {
        text, latency, status: "success",
        tokens_in: usage.prompt_tokens || 0,
        tokens_out: usage.completion_tokens || 0,
      };
    } catch (error) {
      const errMsg = (error.message || "").toLowerCase();
      const isRateLimit = error.status === 429 ||
        errMsg.includes('rate') || errMsg.includes('quota') || errMsg.includes('overload');

      if (isRateLimit && attempt < MAX_RETRIES - 1) {
        const wait = Math.pow(2, attempt + 1) * 1000;
        console.log(`    ⏳ Rate limited, waiting ${wait / 1000}s (attempt ${attempt + 1}/${MAX_RETRIES})...`);
        await new Promise(r => setTimeout(r, wait));
      } else if (isRateLimit) {
        return { text: "", latency: 0, status: "rate_limit_exceeded", tokens_in: 0, tokens_out: 0 };
      } else {
        return { text: "", latency: 0, status: `api_error: ${error.message?.substring(0, 80)}`, tokens_in: 0, tokens_out: 0 };
      }
    }
  }
}

// ============================================================
// MAIN BENCHMARK
// ============================================================
async function main() {
  console.log("╔══════════════════════════════════════════════════════════════╗");
  console.log(`║  VLM Benchmark — Fireworks.ai: ${VLM_NAME.padEnd(28)} ║`);
  console.log("║  Galaxy10 Morphology Classification                         ║");
  console.log(`║  Model: ${MODEL_CONFIG.fireworksModel.padEnd(50)} ║`);
  console.log("╚══════════════════════════════════════════════════════════════╝\n");

  // Validate API key
  if (!process.env.FIREWORKS_API_KEY) {
    console.error("❌ Missing FIREWORKS_API_KEY");
    console.error("");
    console.error("Create a .env file with:");
    console.error("  FIREWORKS_API_KEY=fw_...");
    process.exit(1);
  }
  console.log("✓ API key loaded from .env\n");

  // Validate image directory
  if (!fs.existsSync(IMAGE_DIR)) {
    console.error(`❌ Image directory not found: ${IMAGE_DIR}`);
    console.error('Run: node download-galaxy10.js');
    process.exit(1);
  }

  // Stratified sampling
  console.log(`Stratified sampling: ${IMAGES_PER_CLASS} images × 10 classes\n`);
  const samples = stratifiedSample(IMAGE_DIR, IMAGES_PER_CLASS);
  console.log(`\n✓ Selected ${samples.length} images total\n`);

  // Checkpoint
  const ckpt = new CheckpointManager(CHECKPOINT_DIR);
  const state = ckpt.loadState();
  const processedSet = new Set(state.processed_files || []);

  const remaining = samples.filter(s => !processedSet.has(s.file));
  if (remaining.length < samples.length) {
    console.log(`✓ Resuming: ${samples.length - remaining.length} already processed, ${remaining.length} remaining\n`);
  }

  const startTime = Date.now();
  let correct = 0, errors = 0;

  for (let i = 0; i < remaining.length; i++) {
    const { file, label } = remaining[i];
    const imgPath = path.join(IMAGE_DIR, file);

    try {
      const imgBase64 = fs.readFileSync(imgPath).toString('base64');
      const { text, latency, status, tokens_in, tokens_out } = await callModel(imgBase64);

      let result;
      if (status === "success") {
        const predicted = parseResponse(text);
        const isCorrect = predicted === label;
        if (isCorrect) correct++;

        result = {
          vlm: VLM_NAME,
          model_key: modelKey,
          image_file: file,
          ground_truth: label,
          ground_truth_name: CLASSES[label],
          predicted,
          predicted_name: predicted >= 0 ? CLASSES[predicted] : "PARSE_ERROR",
          is_correct: isCorrect,
          latency_sec: Math.round(latency * 100) / 100,
          tokens_in, tokens_out,
          error_status: null,
          timestamp: new Date().toISOString(),
        };

        const symbol = isCorrect ? "✅" : "❌";
        const progress = `[${String(i + 1).padStart(4)}/${remaining.length}]`;
        console.log(`  ${progress} ${symbol} GT: ${CLASSES[label].padEnd(25)} → ${result.predicted_name} (${latency.toFixed(1)}s)`);
      } else {
        errors++;
        result = {
          vlm: VLM_NAME,
          model_key: modelKey,
          image_file: file,
          ground_truth: label,
          ground_truth_name: CLASSES[label],
          predicted: -1,
          predicted_name: "ERROR",
          is_correct: false,
          latency_sec: 0,
          tokens_in: 0, tokens_out: 0,
          error_status: status,
          timestamp: new Date().toISOString(),
        };
        console.log(`  [${String(i + 1).padStart(4)}/${remaining.length}] ⚠️  ${status}`);
      }

      ckpt.appendResult(result);
      processedSet.add(file);
      state.processed_files = [...processedSet];
      state.total_processed = processedSet.size;
      if (status !== "success") state.failed_count = (state.failed_count || 0) + 1;
      ckpt.saveState(state);

    } catch (error) {
      errors++;
      const result = {
        vlm: VLM_NAME,
        model_key: modelKey,
        image_file: file,
        ground_truth: label,
        ground_truth_name: CLASSES[label],
        predicted: -1,
        predicted_name: "EXCEPTION",
        is_correct: false,
        latency_sec: 0,
        tokens_in: 0, tokens_out: 0,
        error_status: `exception: ${error.message?.substring(0, 80)}`,
        timestamp: new Date().toISOString(),
      };
      ckpt.appendResult(result);
      processedSet.add(file);
      state.processed_files = [...processedSet];
      state.failed_count = (state.failed_count || 0) + 1;
      ckpt.saveState(state);

      console.log(`  [${String(i + 1).padStart(4)}/${remaining.length}] 🔴 ${error.message?.substring(0, 60)}`);
    }

    if (i < remaining.length - 1) {
      await new Promise(r => setTimeout(r, SLEEP_BETWEEN_MS));
    }
  }

  // ============================================================
  // ANALYSIS
  // ============================================================
  const allResults = ckpt.loadAllResults();
  const elapsed = ((Date.now() - startTime) / 1000 / 60).toFixed(1);

  console.log("\n" + "═".repeat(62));
  console.log(`  RESULTS — Fireworks: ${VLM_NAME}`);
  console.log("═".repeat(62));

  const valid = allResults.filter(r => r.predicted !== -1);
  const totalCorrect = valid.filter(r => r.is_correct).length;
  const accuracy = valid.length > 0 ? (totalCorrect / valid.length * 100).toFixed(2) : "N/A";
  const avgLatency = valid.length > 0
    ? (valid.reduce((s, r) => s + r.latency_sec, 0) / valid.length).toFixed(2) : "N/A";
  const totalErrors = allResults.filter(r => r.predicted === -1).length;

  const sumIn = allResults.reduce((s, r) => s + (r.tokens_in || 0), 0);
  const sumOut = allResults.reduce((s, r) => s + (r.tokens_out || 0), 0);
  const costIn = (sumIn / 1_000_000) * MODEL_CONFIG.costPerMInput;
  const costOut = (sumOut / 1_000_000) * MODEL_CONFIG.costPerMOutput;
  const totalCost = costIn + costOut;

  console.log(`\n  Overall accuracy : ${accuracy}% (${totalCorrect}/${valid.length})`);
  console.log(`  Avg latency      : ${avgLatency}s`);
  console.log(`  Errors/failures  : ${totalErrors}`);
  console.log(`  Total tokens     : ${sumIn.toLocaleString()} in / ${sumOut.toLocaleString()} out`);
  console.log(`  Estimated cost   : $${totalCost.toFixed(4)} ($${costIn.toFixed(4)} in + $${costOut.toFixed(4)} out)`);
  console.log(`  Time elapsed     : ${elapsed} min`);

  // Per-class accuracy
  console.log("\n  Per-class accuracy:");
  console.log("  " + "─".repeat(58));
  for (let c = 0; c < 10; c++) {
    const classResults = valid.filter(r => r.ground_truth === c);
    const classCorrect = classResults.filter(r => r.is_correct).length;
    const classAcc = classResults.length > 0
      ? (classCorrect / classResults.length * 100).toFixed(1) : "N/A";
    console.log(`  ${String(c).padStart(2)}: ${CLASSES[c].padEnd(25)} ${String(classAcc).padStart(6)}%  (${classCorrect}/${classResults.length})`);
  }

  // Confusion matrix
  console.log("\n  Confusion Matrix (rows=GT, cols=Predicted):");
  console.log("  " + "─".repeat(58));
  const header = "     " + Array.from({ length: 10 }, (_, i) => String(i).padStart(4)).join("");
  console.log("  " + header);
  for (let gt = 0; gt < 10; gt++) {
    const row = Array(10).fill(0);
    valid.filter(r => r.ground_truth === gt).forEach(r => {
      if (r.predicted >= 0 && r.predicted <= 9) row[r.predicted]++;
    });
    const rowStr = row.map(v => String(v).padStart(4)).join("");
    console.log(`  ${String(gt).padStart(2)} | ${rowStr}`);
  }

  // Save consolidated
  const outputFile = `results_fireworks_${modelKey}.json`;
  fs.writeFileSync(outputFile, JSON.stringify(allResults, null, 2));
  console.log(`\n  ✓ Results saved to: ${outputFile}`);
  console.log(`  ✓ Checkpoints in:   ${CHECKPOINT_DIR}/`);
  console.log("═".repeat(62) + "\n");
}

main().catch(err => {
  console.error(`\n❌ Fatal error: ${err.message}`);
  process.exit(1);
});
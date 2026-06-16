#!/usr/bin/env node

/**
 * VLM Benchmark with Full Resumability — Node.js Production Version
 * ==================================================================
 * Single file, runs locally with proprietary models (OpenAI, Google, Anthropic)
 * 
 * USES REAL GALAXY IMAGES — No placeholders
 *
 * Setup:
 *   1. npm install dotenv axios openai @google/generative-ai @anthropic-ai/sdk sharp h5wasm
 *   2. node download-galaxy10.js              # Download & extract Galaxy10 dataset
 *   3. Create .env with API keys
 *   4. node vlm-benchmark.js
 *
 * Features:
 *   ✓ Resumable: crashes don't lose progress
 *   ✓ Checkpointing: results saved after each image
 *   ✓ VLM registry: clear mapping of which VLM uses what API
 *   ✓ State tracking: know exactly what's been processed
 *   ✓ Error resilience: auto-retry with exponential backoff
 *   ✓ Real galaxy images: no placeholders
 */

const fs = require('fs');
const path = require('path');
const sharp = require('sharp');
const axios = require('axios');
require('dotenv').config();

// ============================================================
// VLM-to-API REGISTRY — Know which VLM uses what API
// ============================================================
const VLM_REGISTRY = {
  "gpt-4o": {
    api: "openai",
    model: "gpt-4o",
    apiKeyEnv: "OPENAI_API_KEY",
    description: "OpenAI GPT-4o Vision",
  },
  "gemini-2.0-flash": {
    api: "google",
    model: "gemini-2.0-flash",
    apiKeyEnv: "GOOGLE_API_KEY",
    description: "Google Gemini 2.0 Flash",
  },
  "claude-sonnet": {
    api: "anthropic",
    model: "claude-sonnet-4-20250514",
    apiKeyEnv: "ANTHROPIC_API_KEY",
    description: "Anthropic Claude Sonnet 4",
  },
};

// ============================================================
// CONFIGURATION
// ============================================================
const CLASSES = [
  "Disturbed", "Merging", "Round smooth",
  "In-between smooth", "Cigar smooth", "Barred spiral",
  "Unbarred tight spiral", "Unbarred loose spiral",
  "Edge-on without bulge", "Edge-on with bulge"
];

const PROMPT = `You are an expert astronomer. Classify this galaxy image into exactly ONE of these 10 morphology classes:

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
{"class_id": 5, "class_name": "Barred spiral", "confidence": "high"}`;

// ============================================================
// CHECKPOINT MANAGER — Core of resumability
// ============================================================
class CheckpointManager {
  constructor(checkpointDir = "./vlm_checkpoints") {
    this.checkpointDir = checkpointDir;
    if (!fs.existsSync(checkpointDir)) {
      fs.mkdirSync(checkpointDir, { recursive: true });
    }
  }

  getResultsFile(vlmName) {
    const safeName = vlmName.replace(/\//g, "_").replace(/ /g, "_");
    return path.join(this.checkpointDir, `results_${safeName}.jsonl`);
  }

  getStateFile(vlmName) {
    const safeName = vlmName.replace(/\//g, "_").replace(/ /g, "_");
    return path.join(this.checkpointDir, `state_${safeName}.json`);
  }

  loadState(vlmName) {
    const stateFile = this.getStateFile(vlmName);
    if (fs.existsSync(stateFile)) {
      const data = fs.readFileSync(stateFile, 'utf8');
      return JSON.parse(data);
    }
    return {
      last_processed_idx: -1,
      total_processed: 0,
      failed_count: 0,
    };
  }

  saveState(vlmName, state) {
    const stateFile = this.getStateFile(vlmName);
    state.timestamp = new Date().toISOString();
    fs.writeFileSync(stateFile, JSON.stringify(state, null, 2));
  }

  appendResult(vlmName, result) {
    const resultsFile = this.getResultsFile(vlmName);
    fs.appendFileSync(resultsFile, JSON.stringify(result) + '\n');
  }

  loadAllResults(vlmName) {
    const resultsFile = this.getResultsFile(vlmName);
    const results = [];
    if (fs.existsSync(resultsFile)) {
      const data = fs.readFileSync(resultsFile, 'utf8');
      const lines = data.split('\n').filter(l => l.trim());
      for (const line of lines) {
        results.push(JSON.parse(line));
      }
    }
    return results;
  }

  clearCheckpoint(vlmName) {
    const resultsFile = this.getResultsFile(vlmName);
    const stateFile = this.getStateFile(vlmName);
    if (fs.existsSync(resultsFile)) fs.unlinkSync(resultsFile);
    if (fs.existsSync(stateFile)) fs.unlinkSync(stateFile);
    console.log(`✓ Cleared checkpoint for ${vlmName}`);
  }
}

const checkpointManager = new CheckpointManager();

// ============================================================
// HELPER FUNCTIONS
// ============================================================
async function imageToBase64(imagePath) {
  const data = await fs.promises.readFile(imagePath);
  return data.toString('base64');
}

function parseResponse(responseText) {
  try {
    const jsonMatch = responseText.match(/\{[\s\S]*\}/);
    if (jsonMatch) {
      const data = JSON.parse(jsonMatch[0]);
      const predicted = data.class_id;
      if (typeof predicted === 'number' && predicted >= 0 && predicted <= 9) {
        return predicted;
      }
    }
  } catch (e) {
    // Parsing failed
  }
  return -1;
}

function extractLabelFromFilename(filename) {
  // Filename format: galaxy_XXXXX_classY_ClassName.png
  // Extract classY
  const match = filename.match(/class(\d+)/);
  if (match) {
    return parseInt(match[1]);
  }
  return -1;
}

function validateApiKeys(vlmNames) {
  const missing = [];
  for (const vlmName of vlmNames) {
    if (!VLM_REGISTRY[vlmName]) {
      missing.push(`Unknown VLM: ${vlmName}`);
      continue;
    }
    const envVar = VLM_REGISTRY[vlmName].apiKeyEnv;
    if (!process.env[envVar]) {
      missing.push(`${vlmName} (missing ${envVar})`);
    }
  }

  if (missing.length > 0) {
    console.log(`⚠️  Warning: Missing API keys:\n  - ${missing.join('\n  - ')}`);
    return false;
  }
  return true;
}

// ============================================================
// VLM API CALLERS (with retry logic)
// ============================================================

async function callGpt4o(imageBase64, maxRetries = 2) {
  try {
    const OpenAI = require('openai').default;
    const client = new OpenAI({
      apiKey: process.env.OPENAI_API_KEY,
    });

    for (let attempt = 0; attempt < maxRetries; attempt++) {
      try {
        const start = Date.now();
        const response = await client.chat.completions.create({
          model: "gpt-4o",
          messages: [
            {
              role: "user",
              content: [
                { type: "text", text: PROMPT },
                {
                  type: "image_url",
                  image_url: {
                    url: `data:image/png;base64,${imageBase64}`,
                  },
                },
              ],
            },
          ],
          max_tokens: 200,
        });
        const latency = (Date.now() - start) / 1000;
        const text = response.choices[0].message.content;
        return { text, latency, status: "success" };
      } catch (error) {
        if (error.status === 429 && attempt < maxRetries - 1) {
          const waitTime = Math.pow(2, attempt) * 1000;
          console.log(`    [Retry ${attempt + 1}] Rate limited, waiting ${waitTime / 1000}s...`);
          await new Promise(r => setTimeout(r, waitTime));
        } else if (error.status === 429) {
          return { text: "", latency: 0, status: "rate_limit_exceeded" };
        } else {
          return { text: "", latency: 0, status: `api_error: ${error.message.substring(0, 50)}` };
        }
      }
    }
  } catch (error) {
    return { text: "", latency: 0, status: `error: ${error.message.substring(0, 50)}` };
  }
}

async function callGemini(imageBase64, maxRetries = 2) {
  try {
    const { GoogleGenerativeAI } = require("@google/generative-ai");
    const genAI = new GoogleGenerativeAI(process.env.GOOGLE_API_KEY);
    const model = genAI.getGenerativeModel({ model: "gemini-2.0-flash" });

    for (let attempt = 0; attempt < maxRetries; attempt++) {
      try {
        const start = Date.now();
        const response = await model.generateContent([
          PROMPT,
          {
            inlineData: {
              mimeType: "image/png",
              data: imageBase64,
            },
          },
        ]);
        const latency = (Date.now() - start) / 1000;
        const text = response.response.text();
        return { text, latency, status: "success" };
      } catch (error) {
        const errorStr = error.message.toLowerCase();
        if ((errorStr.includes("rate") || errorStr.includes("quota")) && attempt < maxRetries - 1) {
          const waitTime = Math.pow(2, attempt) * 1000;
          console.log(`    [Retry ${attempt + 1}] Rate limited, waiting ${waitTime / 1000}s...`);
          await new Promise(r => setTimeout(r, waitTime));
        } else if (errorStr.includes("rate") || errorStr.includes("quota")) {
          return { text: "", latency: 0, status: "rate_limit_exceeded" };
        } else {
          return { text: "", latency: 0, status: `error: ${error.message.substring(0, 50)}` };
        }
      }
    }
  } catch (error) {
    return { text: "", latency: 0, status: `error: ${error.message.substring(0, 50)}` };
  }
}

async function callClaude(imageBase64, maxRetries = 2) {
  try {
    const Anthropic = require("@anthropic-ai/sdk").default;
    const client = new Anthropic({
      apiKey: process.env.ANTHROPIC_API_KEY,
    });

    for (let attempt = 0; attempt < maxRetries; attempt++) {
      try {
        const start = Date.now();
        const message = await client.messages.create({
          model: "claude-sonnet-4-20250514",
          max_tokens: 200,
          messages: [
            {
              role: "user",
              content: [
                {
                  type: "image",
                  source: {
                    type: "base64",
                    media_type: "image/png",
                    data: imageBase64,
                  },
                },
                { type: "text", text: PROMPT },
              ],
            },
          ],
        });
        const latency = (Date.now() - start) / 1000;
        const text = message.content[0].text;
        return { text, latency, status: "success" };
      } catch (error) {
        const errorStr = error.message.toLowerCase();
        if ((errorStr.includes("overload") || errorStr.includes("rate")) && attempt < maxRetries - 1) {
          const waitTime = Math.pow(2, attempt) * 1000;
          console.log(`    [Retry ${attempt + 1}] Rate limited, waiting ${waitTime / 1000}s...`);
          await new Promise(r => setTimeout(r, waitTime));
        } else if (errorStr.includes("overload") || errorStr.includes("rate")) {
          return { text: "", latency: 0, status: "rate_limit_exceeded" };
        } else {
          return { text: "", latency: 0, status: `error: ${error.message.substring(0, 50)}` };
        }
      }
    }
  } catch (error) {
    return { text: "", latency: 0, status: `error: ${error.message.substring(0, 50)}` };
  }
}

const VLM_CALLERS = {
  "gpt-4o": callGpt4o,
  "gemini-2.0-flash": callGemini,
  "claude-sonnet": callClaude,
};

// ============================================================
// IMAGE LOADER — Load real galaxy images
// ============================================================
async function loadGalaxyImages(imageDir, maxImages = null) {
  if (!fs.existsSync(imageDir)) {
    console.error(`\n❌ Image directory not found: ${imageDir}`);
    console.error('\nPlease download the Galaxy10 dataset first:');
    console.error('  node download-galaxy10.js');
    process.exit(1);
  }

  console.log(`Loading images from: ${imageDir}\n`);

  const files = fs.readdirSync(imageDir)
    .filter(f => f.endsWith('.png'))
    .sort();

  if (files.length === 0) {
    console.error(`\n❌ No PNG images found in ${imageDir}`);
    console.error('Run: node download-galaxy10.js');
    process.exit(1);
  }

  const imagePaths = [];
  const labels = [];

  const filesToProcess = maxImages ? Math.min(maxImages, files.length) : files.length;

  for (let i = 0; i < filesToProcess; i++) {
    const filename = files[i];
    const imagePath = path.join(imageDir, filename);
    const label = extractLabelFromFilename(filename);

    if (label >= 0 && label < 10) {
      imagePaths.push(imagePath);
      labels.push(label);
    }
  }

  console.log(`✓ Loaded ${imagePaths.length} galaxy images`);
  console.log(`  Classes: ${new Set(labels).size} unique classes`);
  console.log(`  First image: ${imagePaths[0]}`);
  console.log(`  Last image: ${imagePaths[imagePaths.length - 1]}\n`);

  return { imagePaths, labels };
}

// ============================================================
// RESUMABLE BENCHMARK RUNNER
// ============================================================
async function runBenchmarkResumable(vlmNames, imagePaths, labels, sleepBetween = 1500, clearOld = false) {
  console.log("\n" + "=".repeat(70));
  console.log("RESUMABLE VLM BENCHMARK (Node.js with Real Galaxy Images)");
  console.log("=".repeat(70));
  console.log(`\nVLM-to-API Mapping:`);

  for (const vlm of vlmNames) {
    if (VLM_REGISTRY[vlm]) {
      const reg = VLM_REGISTRY[vlm];
      console.log(`  ${vlm.padEnd(25)} → ${reg.api.padEnd(10)} (${reg.description})`);
    }
  }
  console.log("=".repeat(70) + "\n");

  validateApiKeys(vlmNames);

  const totalImages = imagePaths.length;
  let allResults = [];

  for (const vlmName of vlmNames) {
    if (!VLM_CALLERS[vlmName]) {
      console.log(`❌ Unknown VLM: ${vlmName}`);
      continue;
    }

    console.log(`\n${"─".repeat(70)}`);
    console.log(`Processing: ${vlmName}`);
    console.log(`${"─".repeat(70)}`);

    // Load checkpoint
    let state = checkpointManager.loadState(vlmName);
    let lastIdx = state.last_processed_idx;

    if (clearOld) {
      checkpointManager.clearCheckpoint(vlmName);
      lastIdx = -1;
    }

    const startIdx = lastIdx + 1;
    if (startIdx > 0) {
      console.log(`  ✓ Resuming from image ${startIdx}/${totalImages}`);
      console.log(`    (Already processed: ${startIdx} images)`);
    } else {
      console.log(`  Starting fresh: ${totalImages} images`);
    }

    const existingResults = checkpointManager.loadAllResults(vlmName);
    allResults = allResults.concat(existingResults);

    const caller = VLM_CALLERS[vlmName];
    const totalToProcess = totalImages - startIdx;

    for (let i = startIdx; i < totalImages; i++) {
      const imgPath = imagePaths[i];
      const gtLabel = labels[i];

      try {
        const imgBase64 = await imageToBase64(imgPath);
        const { text: responseText, latency, status } = await caller(imgBase64);

        let result;

        if (status === "success") {
          const predicted = parseResponse(responseText);
          const isCorrect = predicted === gtLabel;

          result = {
            vlm: vlmName,
            image_idx: i,
            image_file: path.basename(imgPath),
            ground_truth: parseInt(gtLabel),
            ground_truth_name: CLASSES[parseInt(gtLabel)],
            predicted: predicted,
            predicted_name: predicted >= 0 && predicted <= 9 ? CLASSES[predicted] : "PARSE_ERROR",
            is_correct: isCorrect,
            latency_sec: Math.round(latency * 100) / 100,
            error_status: null,
            timestamp: new Date().toISOString(),
          };
          const symbol = isCorrect ? "✅" : "❌";
          console.log(`  [${String(i - startIdx + 1).padStart(4, " ")}/${totalToProcess}] ${symbol} GT: ${CLASSES[parseInt(gtLabel)].padEnd(25)} → ${result.predicted_name}`);
        } else {
          result = {
            vlm: vlmName,
            image_idx: i,
            image_file: path.basename(imgPath),
            ground_truth: parseInt(gtLabel),
            ground_truth_name: CLASSES[parseInt(gtLabel)],
            predicted: -1,
            predicted_name: "ERROR",
            is_correct: false,
            latency_sec: 0,
            error_status: status,
            timestamp: new Date().toISOString(),
          };
          console.log(`  [${String(i - startIdx + 1).padStart(4, " ")}/${totalToProcess}] ⚠️  ${status}`);
        }

        // WRITE RESULT IMMEDIATELY (resumability!)
        checkpointManager.appendResult(vlmName, result);
        allResults.push(result);

        // Update state
        state.last_processed_idx = i;
        state.total_processed = i - startIdx + 1;
        if (status !== "success") {
          state.failed_count = (state.failed_count || 0) + 1;
        }
        checkpointManager.saveState(vlmName, state);
      } catch (error) {
        const result = {
          vlm: vlmName,
          image_idx: i,
          image_file: path.basename(imagePaths[i]),
          ground_truth: parseInt(labels[i]),
          ground_truth_name: CLASSES[parseInt(labels[i])],
          predicted: -1,
          predicted_name: "EXCEPTION",
          is_correct: false,
          latency_sec: 0,
          error_status: `exception: ${error.message.substring(0, 50)}`,
          timestamp: new Date().toISOString(),
        };

        checkpointManager.appendResult(vlmName, result);
        allResults.push(result);

        state.last_processed_idx = i;
        state.failed_count = (state.failed_count || 0) + 1;
        checkpointManager.saveState(vlmName, state);

        console.log(`  [${String(i - startIdx + 1).padStart(4, " ")}/${totalToProcess}] 🔴 EXCEPTION: ${error.message.substring(0, 40)}`);
      }

      // Sleep between calls
      await new Promise(r => setTimeout(r, sleepBetween));
    }
  }

  return allResults;
}

// ============================================================
// MAIN EXECUTION
// ============================================================
async function main() {
  console.log("VLM Benchmark Runner — Node.js (Production)");
  console.log("==========================================\n");

  // ===== SET YOUR API KEYS =====
  // Create a .env file with:
  // OPENAI_API_KEY=sk-proj-...
  // GOOGLE_API_KEY=AIzaSy...
  // ANTHROPIC_API_KEY=sk-ant-...

  // ===== CONFIGURATION =====
  const IMAGE_DIR = './galaxy_images';  // Directory with extracted images
  const VLM_NAMES = [
    // "gemini-2.0-flash",    // Uncomment to test
    // "gpt-4o",              // Uncomment to test
    // "claude-sonnet",       // Uncomment to test
  ];

  const CLEAR_CHECKPOINTS = false;  // Set to true to restart from scratch
  const SLEEP_BETWEEN_MS = 1500;    // Sleep between API calls (ms)
  const MAX_IMAGES = null;          // null = all images, or set to a number

  if (!VLM_NAMES.length) {
    console.log("⚠️  No VLMs selected!");
    console.log("Edit VLM_NAMES in the script to uncomment VLMs to test.");
    console.log("\nExample:");
    console.log('  const VLM_NAMES = ["gemini-2.0-flash", "gpt-4o"];');
    return;
  }

  try {
    // Load galaxy images
    const { imagePaths, labels } = await loadGalaxyImages(IMAGE_DIR, MAX_IMAGES);

    console.log(`Testing VLMs: ${VLM_NAMES.join(", ")}`);
    console.log(`Clear old checkpoints: ${CLEAR_CHECKPOINTS}`);
    console.log(`Estimated time: ~${(imagePaths.length * VLM_NAMES.length * 2) / 60} minutes\n`);

    // Run benchmark
    const results = await runBenchmarkResumable(
      VLM_NAMES,
      imagePaths,
      labels,
      SLEEP_BETWEEN_MS,
      CLEAR_CHECKPOINTS
    );

    // Save consolidated results
    fs.writeFileSync(
      "vlm_benchmark_results.json",
      JSON.stringify(results, null, 2)
    );

    console.log(`\n✓ Results saved!`);
    console.log(`  Checkpoints: ./vlm_checkpoints/`);
    console.log(`  Consolidated: vlm_benchmark_results.json`);

    // ===== ANALYSIS =====
    if (results.length > 0) {
      console.log("\n" + "=".repeat(60));
      console.log("RESULTS SUMMARY");
      console.log("=".repeat(60));

      const uniqueVlms = [...new Set(results.map(r => r.vlm))];

      for (const vlm of uniqueVlms) {
        const vlmResults = results.filter(r => r.vlm === vlm);
        const valid = vlmResults.filter(r => r.predicted !== -1);
        const acc = valid.length > 0
          ? (valid.filter(r => r.is_correct).length / valid.length * 100).toFixed(1)
          : 0;
        const avgLat = valid.length > 0
          ? (valid.reduce((sum, r) => sum + r.latency_sec, 0) / valid.length).toFixed(1)
          : 0;
        const errors = vlmResults.filter(r => r.predicted === -1).length;

        console.log(`\n${vlm}:`);
        console.log(`  Accuracy: ${acc}%  |  Avg latency: ${avgLat}s  |  Errors: ${errors}`);
      }
    }
  } catch (error) {
    console.error(`\n❌ Error: ${error.message}`);
    process.exit(1);
  }
}

main();
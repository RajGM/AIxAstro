#!/usr/bin/env node

/**
 * Galaxy10 DECaLS Dataset Downloader & Extractor
 * ================================================
 * 
 * Downloads the Galaxy10 DECaLS dataset (H5 format) from Zenodo
 * and extracts all images as PNG files for benchmarking.
 * 
 * Usage:
 *   node download-galaxy10.js [output_dir] [num_images]
 * 
 * Examples:
 *   node download-galaxy10.js                    # Default: ./galaxy_images, all 17736
 *   node download-galaxy10.js ./my_images        # Custom dir, all images
 *   node download-galaxy10.js ./my_images 100    # Custom dir, first 100 images
 */

const fs = require('fs');
const path = require('path');
const https = require('https');
const { createWriteStream } = require('fs');
const sharp = require('sharp');

// H5 file parsing - using h5wasm library
let h5wasm;
try {
  h5wasm = require('h5wasm');
} catch (e) {
  console.error('Error: h5wasm not installed');
  console.error('Install with: npm install h5wasm');
  process.exit(1);
}

// Configuration
const ZENODO_URL = 'https://zenodo.org/records/10845026/files/Galaxy10_DECals.h5';
const CLASSES = [
  "Disturbed", "Merging", "Round smooth",
  "In-between smooth", "Cigar smooth", "Barred spiral",
  "Unbarred tight spiral", "Unbarred loose spiral",
  "Edge-on without bulge", "Edge-on with bulge"
];

/**
 * Download file from URL
 */
function downloadFile(url, filePath) {
  return new Promise((resolve, reject) => {
    const file = createWriteStream(filePath);
    console.log(`Downloading from: ${url}`);
    console.log(`Saving to: ${filePath}`);
    
    https.get(url, (response) => {
      const totalSize = parseInt(response.headers['content-length'], 10);
      let downloadedSize = 0;

      response.on('data', (chunk) => {
        downloadedSize += chunk.length;
        const percent = ((downloadedSize / totalSize) * 100).toFixed(1);
        process.stdout.write(`Progress: ${percent}% (${(downloadedSize / 1024 / 1024).toFixed(1)} MB / ${(totalSize / 1024 / 1024).toFixed(1)} MB)\r`);
      });

      response.pipe(file);
      file.on('finish', () => {
        file.close();
        console.log(`\n✓ Downloaded successfully (${(totalSize / 1024 / 1024).toFixed(1)} MB)`);
        resolve();
      });
    }).on('error', (err) => {
      fs.unlink(filePath, () => {}); // Delete the file
      reject(err);
    });
  });
}

/**
 * Read H5 file and extract images
 */
async function extractImagesFromH5(h5Path, outputDir, numImages = null) {
  console.log(`\nReading H5 file: ${h5Path}`);
  
  try {
    // Initialize h5wasm
    await h5wasm.ready;
    
    const file = new h5wasm.File(h5Path, 'r');
    
    // Get datasets
    const imagesDataset = file.get('images');
    const labelsDataset = file.get('ans');
    
    if (!imagesDataset || !labelsDataset) {
      throw new Error('Could not find "images" or "ans" dataset in H5 file');
    }
    
    // Get shapes
    const imagesShape = imagesDataset.shape; // [N, 256, 256, 3]
    const labelsShape = labelsDataset.shape; // [N]
    
    console.log(`Images shape: ${imagesShape.join(', ')}`);
    console.log(`Labels shape: ${labelsShape.join(', ')}`);
    
    const totalImages = imagesShape[0];
    const imagesToProcess = numImages ? Math.min(numImages, totalImages) : totalImages;
    
    console.log(`Total images in dataset: ${totalImages}`);
    console.log(`Processing: ${imagesToProcess} images`);
    
    // Create output directory
    if (!fs.existsSync(outputDir)) {
      fs.mkdirSync(outputDir, { recursive: true });
    }
    
    // Extract images
    const labels = new Uint8Array(labelsDataset.data);
    
    for (let i = 0; i < imagesToProcess; i++) {
      // Get image data for this index
      const imageData = imagesDataset.slice([i, 0, 0, 0], [i + 1, 256, 256, 3]);
      const imageBuffer = new Uint8Array(imageData.data);
      
      // Reshape to 256x256x3
      const pixels = Buffer.alloc(256 * 256 * 3);
      for (let j = 0; j < imageBuffer.length; j++) {
        pixels[j] = imageBuffer[j];
      }
      
      // Get label
      const label = labels[i];
      const className = CLASSES[label];
      
      // Save as PNG
      const filename = `galaxy_${String(i).padStart(5, '0')}_class${label}_${className.replace(/ /g, '_')}.png`;
      const filePath = path.join(outputDir, filename);
      
      try {
        await sharp(pixels, {
          raw: {
            width: 256,
            height: 256,
            channels: 3,
          },
        })
          .png()
          .toFile(filePath);
        
        if ((i + 1) % 100 === 0 || i === 0) {
          console.log(`Extracted ${i + 1}/${imagesToProcess} images`);
        }
      } catch (err) {
        console.error(`Error saving image ${i}: ${err.message}`);
      }
    }
    
    file.close();
    console.log(`\n✓ Successfully extracted ${imagesToProcess} images to ${outputDir}`);
    
    return {
      extractedCount: imagesToProcess,
      outputDir: outputDir,
      images: imagesToProcess,
    };
    
  } catch (error) {
    console.error(`Error reading H5 file: ${error.message}`);
    throw error;
  }
}

/**
 * Create metadata JSON file
 */
function createMetadata(outputDir, stats) {
  const metadata = {
    dataset: 'Galaxy10 DECaLS',
    url: 'https://zenodo.org/records/10845026',
    totalImages: stats.extractedCount,
    outputDirectory: stats.outputDir,
    classes: CLASSES,
    imageFormat: 'PNG',
    imageDimensions: [256, 256, 3],
    extractedAt: new Date().toISOString(),
  };
  
  const metadataPath = path.join(outputDir, 'metadata.json');
  fs.writeFileSync(metadataPath, JSON.stringify(metadata, null, 2));
  console.log(`✓ Metadata saved to ${metadataPath}`);
}

/**
 * Main function
 */
async function main() {
  const args = process.argv.slice(2);
  const outputDir = args[0] || './galaxy_images';
  const numImages = args[1] ? parseInt(args[1]) : null;
  
  console.log('Galaxy10 DECaLS Dataset Downloader & Extractor');
  console.log('==============================================\n');
  
  const h5FileName = 'Galaxy10_DECals.h5';
  const h5FilePath = path.join(process.cwd(), h5FileName);
  
  try {
    // Check if H5 file exists
    if (!fs.existsSync(h5FilePath)) {
      console.log('Downloading Galaxy10 DECaLS dataset...');
      console.log('(This is ~1.5 GB and will take a few minutes)\n');
      await downloadFile(ZENODO_URL, h5FilePath);
    } else {
      console.log(`✓ H5 file already exists: ${h5FilePath}\n`);
    }
    
    // Extract images
    console.log('Extracting images from H5 file...\n');
    const stats = await extractImagesFromH5(h5FilePath, outputDir, numImages);
    
    // Create metadata
    createMetadata(outputDir, stats);
    
    console.log('\n' + '='.repeat(60));
    console.log('EXTRACTION COMPLETE');
    console.log('='.repeat(60));
    console.log(`Images extracted: ${stats.extractedCount}`);
    console.log(`Output directory: ${stats.outputDir}`);
    console.log('\nNext steps:');
    console.log('1. Update vlm-benchmark.js to use these images');
    console.log('2. Replace generateSampleImages() call with:');
    console.log(`   const imagePaths = fs.readdirSync('${stats.outputDir}')`);
    console.log(`     .filter(f => f.endsWith('.png'))`);
    console.log(`     .map(f => path.join('${stats.outputDir}', f))`);
    console.log('3. Extract labels from filenames (class in filename)');
    console.log('4. Run: node vlm-benchmark.js\n');
    
  } catch (error) {
    console.error(`\n✗ Error: ${error.message}`);
    process.exit(1);
  }
}

main();
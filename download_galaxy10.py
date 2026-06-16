#!/usr/bin/env python3

"""
Galaxy10 DECaLS Dataset Downloader & Extractor
===============================================
Downloads the Galaxy10 DECaLS dataset (H5 format) from Zenodo
and extracts all images as PNG files for benchmarking.

Requirements:
  pip install h5py numpy pillow requests tqdm

Usage:
  python download_galaxy10.py [output_dir] [num_images]

Examples:
  python download_galaxy10.py                    # Default: ./galaxy_images, all 17736
  python download_galaxy10.py ./my_images        # Custom dir, all images
  python download_galaxy10.py ./my_images 100    # Custom dir, first 100 images
"""

import os
import sys
import json
import h5py
import numpy as np
from pathlib import Path
from PIL import Image
import requests
from tqdm import tqdm
import urllib.request

ZENODO_URL = 'https://zenodo.org/records/10845026/files/Galaxy10_DECals.h5'

CLASSES = [
    "Disturbed", "Merging", "Round smooth",
    "In-between smooth", "Cigar smooth", "Barred spiral",
    "Unbarred tight spiral", "Unbarred loose spiral",
    "Edge-on without bulge", "Edge-on with bulge"
]


def download_file(url, file_path):
    """Download file from URL with progress bar."""
    print(f"Downloading from: {url}")
    print(f"Saving to: {file_path}\n")
    
    try:
        # Use urllib with progress
        def download_with_progress(url, filepath):
            response = urllib.request.urlopen(url)
            total_size = int(response.headers.get('content-length', 0))
            
            downloaded = 0
            chunk_size = 1024 * 1024  # 1 MB chunks
            
            with open(filepath, 'wb') as f:
                while True:
                    chunk = response.read(chunk_size)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    
                    if total_size > 0:
                        percent = (downloaded / total_size) * 100
                        mb_downloaded = downloaded / (1024 * 1024)
                        mb_total = total_size / (1024 * 1024)
                        print(f"Progress: {percent:.1f}% ({mb_downloaded:.1f} MB / {mb_total:.1f} MB)", end='\r')
        
        download_with_progress(url, file_path)
        total_size = os.path.getsize(file_path)
        print(f"\n✓ Downloaded successfully ({total_size / (1024**2):.1f} MB)")
        return True
        
    except Exception as e:
        print(f"\n✗ Download failed: {e}")
        if os.path.exists(file_path):
            os.remove(file_path)
        return False


def extract_images_from_h5(h5_path, output_dir, num_images=None):
    """Read H5 file and extract images as PNG."""
    print(f"\nReading H5 file: {h5_path}")
    
    try:
        with h5py.File(h5_path, 'r') as f:
            # Get datasets
            images = f['images']  # Shape: (17736, 256, 256, 3)
            labels = f['ans']     # Shape: (17736,)
            
            total_images = len(images)
            images_to_process = num_images if num_images else total_images
            images_to_process = min(images_to_process, total_images)
            
            print(f"Total images in dataset: {total_images}")
            print(f"Processing: {images_to_process} images\n")
            
            # Create output directory
            os.makedirs(output_dir, exist_ok=True)
            
            # Extract images
            extracted_count = 0
            for i in tqdm(range(images_to_process), desc="Extracting images"):
                # Get image data
                img_data = images[i]  # (256, 256, 3)
                label = labels[i]
                
                # Convert to 0-255 range if needed
                if img_data.max() <= 1.0:
                    img_data = (img_data * 255).astype(np.uint8)
                else:
                    img_data = img_data.astype(np.uint8)
                
                # Create PIL Image
                img = Image.fromarray(img_data, mode='RGB')
                
                # Get class name
                class_name = CLASSES[int(label)]
                
                # Save as PNG
                filename = f"galaxy_{str(i).zfill(5)}_class{int(label)}_{class_name.replace(' ', '_')}.png"
                filepath = os.path.join(output_dir, filename)
                img.save(filepath)
                
                extracted_count += 1
            
            print(f"\n✓ Successfully extracted {extracted_count} images to {output_dir}")
            
            return {
                'extracted_count': extracted_count,
                'output_dir': output_dir,
                'total_in_dataset': total_images,
            }
            
    except Exception as e:
        print(f"✗ Error reading H5 file: {e}")
        raise


def create_metadata(output_dir, stats):
    """Create metadata JSON file."""
    metadata = {
        'dataset': 'Galaxy10 DECaLS',
        'url': 'https://zenodo.org/records/10845026',
        'total_images_in_dataset': stats['total_in_dataset'],
        'extracted_count': stats['extracted_count'],
        'output_directory': stats['output_dir'],
        'classes': CLASSES,
        'image_format': 'PNG',
        'image_dimensions': [256, 256, 3],
        'file_naming': 'galaxy_XXXXX_classY_ClassName.png',
    }
    
    metadata_path = os.path.join(output_dir, 'metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"✓ Metadata saved to {metadata_path}")


def main():
    # Parse arguments
    output_dir = sys.argv[1] if len(sys.argv) > 1 else './galaxy_images'
    num_images = int(sys.argv[2]) if len(sys.argv) > 2 else None
    
    print("Galaxy10 DECaLS Dataset Downloader & Extractor")
    print("==============================================\n")
    
    h5_filename = 'Galaxy10_DECals.h5'
    h5_filepath = h5_filename
    
    try:
        # Check if H5 file exists
        if not os.path.exists(h5_filepath):
            print("Downloading Galaxy10 DECaLS dataset...")
            print("(This is ~1.5 GB and will take a few minutes)\n")
            if not download_file(ZENODO_URL, h5_filepath):
                print("Download failed. Please try again.")
                return
        else:
            print(f"✓ H5 file already exists: {h5_filepath}\n")
        
        # Extract images
        print("Extracting images from H5 file...\n")
        stats = extract_images_from_h5(h5_filepath, output_dir, num_images)
        
        # Create metadata
        create_metadata(output_dir, stats)
        
        print("\n" + "="*60)
        print("EXTRACTION COMPLETE")
        print("="*60)
        print(f"Images extracted: {stats['extracted_count']}")
        print(f"Output directory: {stats['output_dir']}")
        print(f"\nNext steps:")
        print(f"1. Edit vlm-benchmark-production.js")
        print(f"2. Change: const IMAGE_DIR = '{output_dir}';")
        print(f"3. Uncomment VLMs to test")
        print(f"4. Run: node vlm-benchmark-production.js\n")
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
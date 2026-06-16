#!/usr/bin/env python3

"""
Galaxy10 H5 to PNG Extractor (Resumable)
=========================================
Extracts images from H5 file to PNG format.
Supports resumable extraction with checkpoints.

Requirements:
  pip install h5py numpy pillow tqdm

Usage:
  python extract_galaxy10.py <h5_file> <output_dir> [num_images]

Examples:
  python extract_galaxy10.py Galaxy10_DECals.h5 ./galaxy_images
  python extract_galaxy10.py Galaxy10_DECals.h5 ./galaxy_images 100
"""

import os
import sys
import json
import h5py
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from datetime import datetime

CLASSES = [
    "Disturbed", "Merging", "Round smooth",
    "In-between smooth", "Cigar smooth", "Barred spiral",
    "Unbarred tight spiral", "Unbarred loose spiral",
    "Edge-on without bulge", "Edge-on with bulge"
]


def load_checkpoint(output_dir):
    """Load extraction checkpoint if it exists."""
    checkpoint_file = os.path.join(output_dir, '.extraction_checkpoint.json')
    if os.path.exists(checkpoint_file):
        with open(checkpoint_file, 'r') as f:
            return json.load(f)
    return {
        'last_extracted_idx': -1,
        'total_extracted': 0,
        'failed_indices': []
    }


def save_checkpoint(output_dir, checkpoint):
    """Save extraction checkpoint."""
    os.makedirs(output_dir, exist_ok=True)
    checkpoint_file = os.path.join(output_dir, '.extraction_checkpoint.json')
    checkpoint['timestamp'] = datetime.now().isoformat()
    with open(checkpoint_file, 'w') as f:
        json.dump(checkpoint, f, indent=2)


def extract_images(h5_path, output_dir, num_images=None):
    """Extract images from H5 file with resumable checkpoints."""
    
    if not os.path.exists(h5_path):
        print(f"✗ H5 file not found: {h5_path}")
        return False
    
    print(f"Reading H5 file: {h5_path}")
    
    try:
        with h5py.File(h5_path, 'r') as f:
            images = f['images']  # Shape: (17736, 256, 256, 3)
            labels = f['ans']     # Shape: (17736,)
            
            total_images = len(images)
            images_to_process = num_images if num_images else total_images
            images_to_process = min(images_to_process, total_images)
            
            print(f"Total images in H5: {total_images}")
            print(f"Images to extract: {images_to_process}\n")
            
            # Load checkpoint
            checkpoint = load_checkpoint(output_dir)
            os.makedirs(output_dir, exist_ok=True)
            
            # Determine start point
            last_idx = checkpoint['last_extracted_idx']
            if last_idx >= 0:
                print(f"✓ Resuming from image {last_idx + 1}/{images_to_process}")
                print(f"  Already extracted: {checkpoint['total_extracted']} images\n")
                start_idx = last_idx + 1
            else:
                print(f"Starting fresh extraction\n")
                start_idx = 0
            
            # Extract with progress bar
            extracted_count = checkpoint['total_extracted']
            failed_indices = checkpoint['failed_indices']
            
            for i in tqdm(range(start_idx, images_to_process),
                         desc="Extracting images",
                         initial=extracted_count,
                         total=images_to_process):
                try:
                    # Read image
                    img_data = images[i]  # (256, 256, 3)
                    label = labels[i]
                    
                    # Convert to uint8 if needed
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
                    
                    # Update checkpoint
                    extracted_count += 1
                    checkpoint['last_extracted_idx'] = i
                    checkpoint['total_extracted'] = extracted_count
                    
                    # Remove from failed list if previously failed
                    if i in failed_indices:
                        failed_indices.remove(i)
                    
                    checkpoint['failed_indices'] = failed_indices
                    save_checkpoint(output_dir, checkpoint)
                    
                except Exception as e:
                    # Log failure but continue
                    if i not in failed_indices:
                        failed_indices.append(i)
                    checkpoint['failed_indices'] = failed_indices
                    save_checkpoint(output_dir, checkpoint)
            
            # Create metadata
            create_metadata(output_dir, images_to_process, extracted_count, failed_indices)
            
            # Remove checkpoint on success
            checkpoint_file = os.path.join(output_dir, '.extraction_checkpoint.json')
            if os.path.exists(checkpoint_file):
                os.remove(checkpoint_file)
            
            print(f"\n✓ Extraction complete!")
            print(f"  Extracted: {extracted_count}/{images_to_process} images")
            print(f"  Location: {output_dir}")
            
            if failed_indices:
                print(f"  Failed: {len(failed_indices)} images")
                print(f"  Indices: {failed_indices}")
            
            return True
            
    except KeyboardInterrupt:
        print(f"\n\n⚠️  Extraction interrupted by user")
        print(f"✓ Checkpoint saved - run again to resume\n")
        return False
    except Exception as e:
        print(f"\n✗ Error: {e}")
        return False


def create_metadata(output_dir, total, extracted, failed):
    """Create metadata JSON file."""
    metadata = {
        'dataset': 'Galaxy10 DECaLS',
        'url': 'https://zenodo.org/records/10845026',
        'total_requested': total,
        'extracted_count': extracted,
        'failed_count': len(failed),
        'failed_indices': failed,
        'classes': CLASSES,
        'image_format': 'PNG',
        'image_dimensions': [256, 256, 3],
        'file_naming': 'galaxy_XXXXX_classY_ClassName.png',
        'timestamp': datetime.now().isoformat(),
    }
    
    metadata_path = os.path.join(output_dir, 'metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)


def main():
    print("Galaxy10 H5 to PNG Extractor (Resumable)")
    print("=" * 50 + "\n")
    
    # Parse arguments
    if len(sys.argv) < 3:
        print("Usage: python extract_galaxy10.py <h5_file> <output_dir> [num_images]")
        print("\nExamples:")
        print("  python extract_galaxy10.py Galaxy10_DECals.h5 ./galaxy_images")
        print("  python extract_galaxy10.py Galaxy10_DECals.h5 ./galaxy_images 100")
        sys.exit(1)
    
    h5_file = sys.argv[1]
    output_dir = sys.argv[2]
    num_images = int(sys.argv[3]) if len(sys.argv) > 3 else None
    
    # Extract
    success = extract_images(h5_file, output_dir, num_images)
    
    if success:
        print(f"\nNext: node vlm-benchmark-production.js")
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
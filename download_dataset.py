"""
Dataset download and preparation script.

Usage:
    python download_dataset.py              # Download and prepare dataset
    python download_dataset.py --skip-download  # Just organize existing data
"""

import argparse
import os
import sys
import shutil
import zipfile
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import config
from src.utils import ensure_dirs, set_seed
from src.data_preprocessing import scan_dataset, clean_dataset, create_data_splits


def download_with_kaggle(dest_dir):
    """Try downloading with the Kaggle API."""
    try:
        import kaggle
        print("Downloading PlantVillage dataset via Kaggle API...")
        kaggle.api.authenticate()
        kaggle.api.dataset_download_files(
            'arjuntejaswi/plant-village',
            path=str(dest_dir),
            unzip=True
        )
        print("Download complete!")
        return True
    except ImportError:
        print("Kaggle package not installed. Install with: pip install kaggle")
        return False
    except Exception as e:
        print(f"Kaggle download failed: {e}")
        return False


def find_and_organize_tomato_classes(download_dir, raw_dir):
    """
    Search for Tomato___ folders in the downloaded data and organize
    them into data/raw/.
    """
    download_path = Path(download_dir)
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)

    # Search recursively for Tomato___ directories
    tomato_dirs = []
    for root, dirs, files in os.walk(download_path):
        for d in dirs:
            if d.startswith('Tomato___'):
                tomato_dirs.append(Path(root) / d)

    if not tomato_dirs:
        print("ERROR: No Tomato___ folders found in downloaded data!")
        print(f"Searched in: {download_path}")
        print("\nPlease verify the downloaded dataset structure.")
        return False

    print(f"\nFound {len(tomato_dirs)} tomato class folders:")
    for d in tomato_dirs:
        # Count images
        imgs = [f for f in d.iterdir() if f.suffix.lower() in ['.jpg', '.jpeg', '.png']]
        print(f"  {d.name}: {len(imgs)} images")

        # Copy to raw_dir if not already there
        dest = raw_path / d.name
        if dest.exists():
            print(f"    (already exists in raw/, skipping)")
            continue
        shutil.copytree(str(d), str(dest))
        print(f"    -> Copied to {dest}")

    return True


def print_manual_instructions():
    """Print manual download instructions."""
    print("\n" + "=" * 60)
    print("MANUAL DOWNLOAD INSTRUCTIONS")
    print("=" * 60)
    print("""
1. Go to: https://www.kaggle.com/datasets/arjuntejaswi/plant-village

2. Click the "Download" button (requires free Kaggle account)

3. Extract the downloaded ZIP file

4. Copy the Tomato___ folders into:
   {raw_dir}

   The folder structure should look like:
   data/raw/
   ├── Tomato___Bacterial_spot/
   │   ├── image1.jpg
   │   ├── image2.jpg
   │   └── ...
   ├── Tomato___Early_blight/
   ├── Tomato___Late_blight/
   ├── Tomato___Leaf_Mold/
   ├── Tomato___Septoria_leaf_spot/
   ├── Tomato___Spider_mites_Two-spotted_spider_mite/
   ├── Tomato___Target_Spot/
   ├── Tomato___Tomato_Yellow_Leaf_Curl_Virus/
   ├── Tomato___Tomato_mosaic_virus/
   └── Tomato___healthy/

5. Then run: python download_dataset.py --skip-download
""".format(raw_dir=config.DATA_RAW_DIR))


def main():
    parser = argparse.ArgumentParser(
        description="Download and prepare the PlantVillage dataset"
    )
    parser.add_argument(
        '--skip-download',
        action='store_true',
        help="Skip download, just organize existing data in data/raw/"
    )
    args = parser.parse_args()

    print("=" * 60)
    print("PLANTVILLAGE DATASET PREPARATION")
    print("=" * 60)
    print(f"Dataset: PlantVillage (Tomato subset)")
    print(f"Source: https://www.kaggle.com/datasets/arjuntejaswi/plant-village")
    print(f"Target: {config.DATA_RAW_DIR}")

    ensure_dirs()

    if not args.skip_download:
        # Try Kaggle API download
        success = download_with_kaggle(config.DATA_RAW_DIR.parent)

        if success:
            # Organize tomato classes
            find_and_organize_tomato_classes(config.DATA_RAW_DIR.parent, config.DATA_RAW_DIR)
        else:
            print_manual_instructions()
            return

    # Check if raw data exists
    raw_path = Path(config.DATA_RAW_DIR)
    tomato_folders = [d for d in raw_path.iterdir() if d.is_dir() and d.name.startswith('Tomato')]

    if not tomato_folders:
        print(f"\nERROR: No Tomato class folders found in {config.DATA_RAW_DIR}")
        print_manual_instructions()
        return

    # Scan dataset
    print("\n" + "-" * 40)
    print("DATASET INSPECTION")
    print("-" * 40)
    stats = scan_dataset(config.DATA_RAW_DIR)
    print(f"\nTotal classes: {len(stats['classes'])}")
    print(f"Total images: {stats['total']}")
    print(f"\nClass distribution:")
    for cls_name, count in sorted(stats['classes'].items()):
        display_name = cls_name.replace('Tomato___', '')
        print(f"  {display_name:<45} {count:>6} images")

    # Clean corrupted images
    print("\nChecking for corrupted images...")
    removed = clean_dataset(config.DATA_RAW_DIR)
    if removed > 0:
        print(f"  Removed {removed} corrupted/invalid images")
    else:
        print("  No corrupted images found")

    # Create train/val/test splits
    print(f"\nCreating data splits (train: {1-config.TEST_SPLIT-config.VAL_SPLIT:.0%}, "
          f"val: {config.VAL_SPLIT:.0%}, test: {config.TEST_SPLIT:.0%})...")
    set_seed(config.RANDOM_SEED)
    create_data_splits(config.DATA_RAW_DIR, config.DATA_PROCESSED_DIR)

    # Verify splits
    print("\nVerifying data splits...")
    processed = Path(config.DATA_PROCESSED_DIR)
    for split in ['train', 'val', 'test']:
        split_dir = processed / split
        total = 0
        for class_dir in split_dir.iterdir():
            if class_dir.is_dir():
                count = len(list(class_dir.glob('*')))
                total += count
        print(f"  {split}: {total} images")

    print("\n" + "=" * 60)
    print("DATASET PREPARATION COMPLETE")
    print("=" * 60)
    print(f"\nRaw data: {config.DATA_RAW_DIR}")
    print(f"Processed data: {config.DATA_PROCESSED_DIR}")
    print(f"\nNext step: Train models")
    print(f"  python -m src.train --model all")
    print(f"  python -m src.train --model all --quick-test  (for quick test)")


if __name__ == '__main__':
    main()

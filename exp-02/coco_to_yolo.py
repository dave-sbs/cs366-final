"""
Convert COCO annotations to YOLO format for potato_early_blight detection.

This script:
1. Loads COCO annotations for train/val/test splits
2. Filters for potato_early_blight images
3. Converts bbox format from COCO [x,y,w,h] to YOLO [x_center, y_center, w, h] (normalized)
4. Creates YOLO directory structure with images and labels
5. Generates data.yaml configuration file

Output structure:
    exp-02/yolo_data/
    ├── data.yaml
    ├── train/
    │   ├── images/
    │   └── labels/
    ├── val/
    │   ├── images/
    │   └── labels/
    └── test/
        ├── images/
        └── labels/
"""

import os
import shutil
import yaml
from pathlib import Path
from tqdm import tqdm
from utils import (
    load_coco_annotations,
    bbox_coco_to_yolo,
    get_image_annotations,
    analyze_bbox_distribution,
    print_dataset_stats
)


# Configuration
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "plantsegv3"
OUTPUT_DIR = PROJECT_ROOT / "exp-02" / "yolo_data"

DISEASE_CLASS = "potato_early_blight"
CLASS_ID = 0  # Single class, ID = 0

SPLITS = ["train", "val", "test"]


def create_yolo_label_file(
    annotations: list,
    image_info: dict,
    output_path: str
) -> int:
    """
    Create YOLO format label file for a single image.

    Args:
        annotations: List of annotations for this image
        image_info: Image metadata (width, height)
        output_path: Path to save the .txt label file

    Returns:
        Number of annotations written
    """
    img_width = image_info['width']
    img_height = image_info['height']

    with open(output_path, 'w') as f:
        for ann in annotations:
            coco_bbox = ann['bbox']  # [x, y, w, h]
            yolo_bbox = bbox_coco_to_yolo(coco_bbox, img_width, img_height)

            # YOLO format: <class_id> <x_center> <y_center> <width> <height>
            line = f"{CLASS_ID} {yolo_bbox[0]:.6f} {yolo_bbox[1]:.6f} {yolo_bbox[2]:.6f} {yolo_bbox[3]:.6f}\n"
            f.write(line)

    return len(annotations)


def process_split(
    split: str,
    coco_annotation_path: str,
    source_image_dir: str,
    output_dir: Path
) -> dict:
    """
    Process one data split (train/val/test).

    Args:
        split: Split name ('train', 'val', or 'test')
        coco_annotation_path: Path to COCO annotation JSON
        source_image_dir: Directory containing source images
        output_dir: Root output directory for YOLO data

    Returns:
        Statistics dictionary
    """
    print(f"\n{'='*60}")
    print(f"Processing {split.upper()} split")
    print(f"{'='*60}")

    # Load and filter COCO annotations
    images, annotations = load_coco_annotations(
        coco_annotation_path,
        disease_filter=DISEASE_CLASS
    )

    if len(images) == 0:
        print(f"WARNING: No images found for {DISEASE_CLASS} in {split} split!")
        return {}

    # Create output directories
    split_dir = output_dir / split
    images_dir = split_dir / "images"
    labels_dir = split_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    # Create image ID to info mapping
    image_dict = {img['id']: img for img in images}

    # Process each image
    total_annotations = 0
    images_processed = 0

    for img_info in tqdm(images, desc=f"Converting {split}"):
        img_id = img_info['id']
        img_filename = img_info['file_name']

        # Get annotations for this image
        img_annotations = get_image_annotations(img_id, annotations)

        if len(img_annotations) == 0:
            print(f"  WARNING: No annotations for {img_filename}, skipping...")
            continue

        # Copy/link image file
        source_path = Path(source_image_dir) / img_filename
        dest_image_path = images_dir / img_filename

        if not source_path.exists():
            print(f"  WARNING: Source image not found: {source_path}, skipping...")
            continue

        # Create symlink instead of copying to save space
        # Use copy if symlinks cause issues
        try:
            if dest_image_path.exists():
                dest_image_path.unlink()
            os.symlink(source_path, dest_image_path)
        except OSError:
            # Fallback to copying if symlink fails
            shutil.copy2(source_path, dest_image_path)

        # Create YOLO label file
        label_filename = img_filename.replace('.jpg', '.txt').replace('.png', '.txt')
        label_path = labels_dir / label_filename

        num_annotations = create_yolo_label_file(
            img_annotations,
            img_info,
            str(label_path)
        )

        total_annotations += num_annotations
        images_processed += 1

    # Calculate statistics
    stats = analyze_bbox_distribution(annotations, images)
    stats['images_processed'] = images_processed
    stats['total_annotations_written'] = total_annotations

    print(f"\n{split.upper()} Split Summary:")
    print(f"  Images processed: {images_processed}")
    print(f"  Annotations written: {total_annotations}")
    print(f"  Avg annotations per image: {total_annotations / images_processed:.2f}")

    return stats


def create_data_yaml(output_dir: Path, train_stats: dict, val_stats: dict, test_stats: dict):
    """
    Create YOLO data.yaml configuration file.

    Args:
        output_dir: Root output directory
        train_stats: Training set statistics
        val_stats: Validation set statistics
        test_stats: Test set statistics
    """
    data_config = {
        'path': str(output_dir.absolute()),
        'train': 'train/images',
        'val': 'val/images',
        'test': 'test/images',
        'nc': 1,  # number of classes
        'names': [DISEASE_CLASS],

        # Add metadata for reference
        'metadata': {
            'train_images': train_stats.get('images_processed', 0),
            'val_images': val_stats.get('images_processed', 0),
            'test_images': test_stats.get('images_processed', 0),
            'train_annotations': train_stats.get('total_annotations_written', 0),
            'val_annotations': val_stats.get('total_annotations_written', 0),
            'test_annotations': test_stats.get('total_annotations_written', 0),
        }
    }

    yaml_path = output_dir / 'data.yaml'
    with open(yaml_path, 'w') as f:
        yaml.dump(data_config, f, default_flow_style=False, sort_keys=False)

    print(f"\nCreated data.yaml at: {yaml_path}")


def main():
    """Main conversion pipeline."""
    print("\n" + "="*60)
    print("COCO to YOLO Conversion for Potato Early Blight Detection")
    print("="*60)

    print(f"\nConfiguration:")
    print(f"  Disease class: {DISEASE_CLASS}")
    print(f"  Source data: {DATA_DIR}")
    print(f"  Output directory: {OUTPUT_DIR}")

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Process each split
    all_stats = {}

    for split in SPLITS:
        coco_path = DATA_DIR / f"annotation_{split}.json"
        image_dir = DATA_DIR / "images" / split

        if not coco_path.exists():
            print(f"\nWARNING: Annotation file not found: {coco_path}")
            continue

        if not image_dir.exists():
            print(f"\nWARNING: Image directory not found: {image_dir}")
            continue

        stats = process_split(
            split=split,
            coco_annotation_path=str(coco_path),
            source_image_dir=str(image_dir),
            output_dir=OUTPUT_DIR
        )

        all_stats[split] = stats

    # Create data.yaml
    if all_stats:
        create_data_yaml(
            OUTPUT_DIR,
            all_stats.get('train', {}),
            all_stats.get('val', {}),
            all_stats.get('test', {})
        )

    # Print final statistics
    print("\n" + "="*60)
    print("CONVERSION COMPLETE")
    print("="*60)

    for split in SPLITS:
        if split in all_stats:
            print(f"\n{split.upper()} Split:")
            print_dataset_stats(all_stats[split])

    print("\nYOLO dataset ready for training!")
    print(f"Data location: {OUTPUT_DIR}")
    print(f"\nNext step: Run train_yolo.py to train the detector")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()

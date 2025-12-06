"""
Visualize YOLO training data to verify conversion from COCO format.

This script helps verify that the COCO → YOLO conversion was successful by:
1. Loading YOLO label files (.txt) and converting back to pixel coordinates
2. Loading original COCO annotations for comparison
3. Creating side-by-side visualizations
4. Generating sample grids for quality inspection

Usage:
    # Visualize random samples from train set
    python visualize_yolo_data.py --split train --num-samples 9

    # Visualize specific image
    python visualize_yolo_data.py --split test --image potato_early_blight_33.jpg

    # Generate comparison grid
    python visualize_yolo_data.py --split val --num-samples 6 --mode comparison
"""

import argparse
import random
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
from typing import List, Tuple, Optional

from utils import (
    load_coco_annotations,
    bbox_yolo_to_coco,
    get_image_annotations
)


# Configuration
PROJECT_ROOT = Path(__file__).parent.parent
YOLO_DATA_DIR = PROJECT_ROOT / "exp-02" / "yolo_data"
COCO_DATA_DIR = PROJECT_ROOT / "data" / "plantsegv3"
RESULTS_DIR = PROJECT_ROOT / "results" / "exp-02" / "init_data_transformation_visualization"


def load_yolo_labels(label_path: Path, img_width: int, img_height: int) -> List[List[float]]:
    """
    Load YOLO labels from .txt file and convert to pixel coordinates.

    Args:
        label_path: Path to YOLO label file
        img_width: Image width in pixels
        img_height: Image height in pixels

    Returns:
        List of bboxes in COCO format [x, y, w, h] (pixels)
    """
    if not label_path.exists():
        return []

    bboxes = []
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue

            class_id = int(parts[0])
            x_center, y_center, width, height = map(float, parts[1:5])

            # Convert YOLO format (normalized) to COCO format (pixels)
            bbox_yolo = [x_center, y_center, width, height]
            bbox_coco = bbox_yolo_to_coco(bbox_yolo, img_width, img_height)

            bboxes.append(bbox_coco)

    return bboxes


def visualize_single_image(
    image: np.ndarray,
    coco_bboxes: List[List[float]],
    yolo_bboxes: List[List[float]],
    title: str,
    save_path: Optional[Path] = None
):
    """
    Visualize single image with COCO vs YOLO bboxes side by side.

    Args:
        image: Input image (RGB)
        coco_bboxes: Bboxes from COCO annotations
        yolo_bboxes: Bboxes from YOLO label files
        title: Image title
        save_path: Path to save visualization
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Original image
    axes[0].imshow(image)
    axes[0].set_title('Original Image', fontsize=12, fontweight='bold')
    axes[0].axis('off')

    # COCO annotations
    axes[1].imshow(image)
    for bbox in coco_bboxes:
        x, y, w, h = bbox
        rect = patches.Rectangle(
            (x, y), w, h,
            linewidth=2,
            edgecolor='red',
            facecolor='none'
        )
        axes[1].add_patch(rect)
    axes[1].set_title(f'COCO Annotations ({len(coco_bboxes)} boxes)', fontsize=12, fontweight='bold')
    axes[1].axis('off')

    # YOLO annotations
    axes[2].imshow(image)
    for bbox in yolo_bboxes:
        x, y, w, h = bbox
        rect = patches.Rectangle(
            (x, y), w, h,
            linewidth=2,
            edgecolor='lime',
            facecolor='none'
        )
        axes[2].add_patch(rect)
    axes[2].set_title(f'YOLO Labels ({len(yolo_bboxes)} boxes)', fontsize=12, fontweight='bold')
    axes[2].axis('off')

    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def visualize_overlay_comparison(
    image: np.ndarray,
    coco_bboxes: List[List[float]],
    yolo_bboxes: List[List[float]],
    title: str,
    save_path: Optional[Path] = None
):
    """
    Visualize COCO and YOLO bboxes overlaid on same image to check accuracy.

    Args:
        image: Input image (RGB)
        coco_bboxes: Bboxes from COCO annotations (red)
        yolo_bboxes: Bboxes from YOLO label files (green)
        title: Image title
        save_path: Path to save visualization
    """
    fig, ax = plt.subplots(1, 1, figsize=(12, 10))

    ax.imshow(image)

    # Draw COCO bboxes in red
    for bbox in coco_bboxes:
        x, y, w, h = bbox
        rect = patches.Rectangle(
            (x, y), w, h,
            linewidth=2,
            edgecolor='red',
            facecolor='none',
            label='COCO' if bbox == coco_bboxes[0] else None
        )
        ax.add_patch(rect)

    # Draw YOLO bboxes in green
    for bbox in yolo_bboxes:
        x, y, w, h = bbox
        rect = patches.Rectangle(
            (x, y), w, h,
            linewidth=2,
            edgecolor='lime',
            facecolor='none',
            linestyle='--',
            label='YOLO' if bbox == yolo_bboxes[0] else None
        )
        ax.add_patch(rect)

    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.axis('off')

    # Add legend
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, loc='upper right', fontsize=12)

    plt.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def visualize_grid(
    image_data: List[Tuple[np.ndarray, List, List, str]],
    save_path: Optional[Path] = None,
    mode: str = 'yolo_only'
):
    """
    Visualize multiple images in a grid.

    Args:
        image_data: List of (image, coco_bboxes, yolo_bboxes, filename) tuples
        save_path: Path to save visualization
        mode: 'yolo_only' or 'overlay'
    """
    n_images = len(image_data)
    cols = min(3, n_images)
    rows = (n_images + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(6*cols, 6*rows))

    if n_images == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for idx, (image, coco_bboxes, yolo_bboxes, filename) in enumerate(image_data):
        ax = axes[idx]
        ax.imshow(image)

        if mode == 'yolo_only':
            # Show only YOLO labels
            for bbox in yolo_bboxes:
                x, y, w, h = bbox
                rect = patches.Rectangle(
                    (x, y), w, h,
                    linewidth=2,
                    edgecolor='lime',
                    facecolor='none'
                )
                ax.add_patch(rect)
            title = f'{filename}\n{len(yolo_bboxes)} boxes'

        elif mode == 'overlay':
            # Show COCO (red) and YOLO (green) overlaid
            for bbox in coco_bboxes:
                x, y, w, h = bbox
                rect = patches.Rectangle(
                    (x, y), w, h,
                    linewidth=2,
                    edgecolor='red',
                    facecolor='none',
                    alpha=0.7
                )
                ax.add_patch(rect)

            for bbox in yolo_bboxes:
                x, y, w, h = bbox
                rect = patches.Rectangle(
                    (x, y), w, h,
                    linewidth=2,
                    edgecolor='lime',
                    facecolor='none',
                    linestyle='--'
                )
                ax.add_patch(rect)
            title = f'{filename}\nCOCO: {len(coco_bboxes)} | YOLO: {len(yolo_bboxes)}'

        ax.set_title(title, fontsize=10, fontweight='bold')
        ax.axis('off')

    # Hide unused subplots
    for idx in range(n_images, len(axes)):
        axes[idx].axis('off')

    plt.suptitle(f'YOLO Data Verification - {mode.replace("_", " ").title()}',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Grid visualization saved to: {save_path}")
    else:
        plt.show()


def calculate_bbox_difference(coco_bboxes: List, yolo_bboxes: List) -> dict:
    """
    Calculate difference between COCO and YOLO bboxes to verify conversion accuracy.

    Args:
        coco_bboxes: Original COCO bboxes
        yolo_bboxes: Converted YOLO bboxes

    Returns:
        Dictionary with difference statistics
    """
    if len(coco_bboxes) != len(yolo_bboxes):
        return {
            'count_match': False,
            'coco_count': len(coco_bboxes),
            'yolo_count': len(yolo_bboxes)
        }

    # Calculate per-coordinate differences
    diffs = []
    for coco_bbox, yolo_bbox in zip(coco_bboxes, yolo_bboxes):
        diff = [abs(c - y) for c, y in zip(coco_bbox, yolo_bbox)]
        diffs.append(diff)

    diffs = np.array(diffs)
    max_diff = np.max(diffs)
    mean_diff = np.mean(diffs)

    return {
        'count_match': True,
        'max_pixel_diff': max_diff,
        'mean_pixel_diff': mean_diff,
        'accurate': max_diff < 1.0  # Less than 1 pixel difference is acceptable
    }


def main():
    """Main visualization pipeline."""
    parser = argparse.ArgumentParser(
        description="Visualize YOLO training data to verify conversion"
    )

    parser.add_argument(
        '--split', type=str, default='train', choices=['train', 'val', 'test'],
        help='Data split to visualize (default: train)'
    )
    parser.add_argument(
        '--num-samples', type=int, default=9,
        help='Number of random samples to visualize (default: 9)'
    )
    parser.add_argument(
        '--image', type=str, default=None,
        help='Specific image filename to visualize (e.g., potato_early_blight_33.jpg)'
    )
    parser.add_argument(
        '--mode', type=str, default='comparison',
        choices=['comparison', 'overlay', 'yolo_only', 'grid'],
        help='Visualization mode (default: comparison)'
    )
    parser.add_argument(
        '--output-dir', type=str, default=None,
        help='Output directory for visualizations (default: results/exp-02/data_visualization)'
    )

    args = parser.parse_args()

    # Setup output directory
    output_dir = Path(args.output_dir) if args.output_dir else RESULTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "="*60)
    print("YOLO Data Visualization & Verification")
    print("="*60)
    print(f"\nSplit: {args.split}")
    print(f"Mode: {args.mode}")
    print(f"Output: {output_dir}")

    # Load COCO annotations for ground truth
    coco_json = COCO_DATA_DIR / f"annotation_{args.split}.json"
    coco_images, coco_annotations = load_coco_annotations(
        str(coco_json),
        disease_filter='potato_early_blight'
    )

    # Create filename to image info mapping
    filename_to_info = {img['file_name']: img for img in coco_images}

    # Get YOLO data paths
    yolo_images_dir = YOLO_DATA_DIR / args.split / 'images'
    yolo_labels_dir = YOLO_DATA_DIR / args.split / 'labels'

    # Determine which images to visualize
    if args.image:
        # Specific image
        image_files = [args.image]
    else:
        # Random samples
        all_images = sorted(yolo_images_dir.glob('*.jpg'))
        image_files = random.sample(all_images, min(args.num_samples, len(all_images)))
        image_files = [img.name for img in image_files]

    print(f"\nVisualizing {len(image_files)} images...")

    # Collect data for grid mode
    grid_data = []
    accuracy_stats = []

    for img_filename in image_files:
        # Load image
        img_path = yolo_images_dir / img_filename
        if not img_path.exists():
            print(f"WARNING: Image not found: {img_path}")
            continue

        image = cv2.imread(str(img_path))
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        img_height, img_width = image.shape[:2]

        # Get COCO ground truth
        if img_filename not in filename_to_info:
            print(f"WARNING: No COCO annotations for {img_filename}")
            continue

        img_info = filename_to_info[img_filename]
        img_anns = get_image_annotations(img_info['id'], coco_annotations)
        coco_bboxes = [ann['bbox'] for ann in img_anns]

        # Load YOLO labels
        label_path = yolo_labels_dir / img_filename.replace('.jpg', '.txt')
        yolo_bboxes = load_yolo_labels(label_path, img_width, img_height)

        # Calculate accuracy
        diff_stats = calculate_bbox_difference(coco_bboxes, yolo_bboxes)
        accuracy_stats.append({
            'filename': img_filename,
            **diff_stats
        })

        # Print per-image stats
        print(f"\n{img_filename}:")
        print(f"  COCO boxes: {len(coco_bboxes)}")
        print(f"  YOLO boxes: {len(yolo_bboxes)}")
        if diff_stats['count_match']:
            print(f"  Max pixel diff: {diff_stats['max_pixel_diff']:.4f}")
            print(f"  Mean pixel diff: {diff_stats['mean_pixel_diff']:.4f}")
            print(f"  Accurate: {'✓' if diff_stats['accurate'] else '✗'}")
        else:
            print(f"  WARNING: Box count mismatch!")

        # Store for grid
        grid_data.append((image_rgb, coco_bboxes, yolo_bboxes, img_filename))

        # Generate individual visualizations
        if args.mode == 'comparison':
            save_path = output_dir / f"{args.split}_{img_filename.replace('.jpg', '_comparison.jpg')}"
            visualize_single_image(image_rgb, coco_bboxes, yolo_bboxes, img_filename, save_path)

        elif args.mode == 'overlay':
            save_path = output_dir / f"{args.split}_{img_filename.replace('.jpg', '_overlay.jpg')}"
            visualize_overlay_comparison(image_rgb, coco_bboxes, yolo_bboxes, img_filename, save_path)

    # Generate grid visualization
    if args.mode == 'grid' or args.mode == 'yolo_only':
        grid_save_path = output_dir / f"{args.split}_grid_{args.mode}.jpg"
        visualize_grid(grid_data, grid_save_path, mode=args.mode if args.mode != 'grid' else 'yolo_only')

    # Print overall accuracy summary
    print("\n" + "="*60)
    print("ACCURACY SUMMARY")
    print("="*60)

    accurate_count = sum(1 for stat in accuracy_stats if stat.get('accurate', False))
    count_match = sum(1 for stat in accuracy_stats if stat.get('count_match', False))

    print(f"\nTotal images checked: {len(accuracy_stats)}")
    print(f"Box count matches: {count_match}/{len(accuracy_stats)}")
    print(f"Conversion accurate (<1px error): {accurate_count}/{len(accuracy_stats)}")

    if accurate_count == len(accuracy_stats):
        print("\n✓ All conversions are accurate!")
        print("→ YOLO data is ready for training")
    else:
        print("\n⚠ Some conversions have errors")
        print("→ Review visualizations and check coco_to_yolo.py")

    print(f"\nVisualizations saved to: {output_dir}")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()

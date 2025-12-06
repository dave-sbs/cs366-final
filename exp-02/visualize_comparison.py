"""
Visualize AMG Baseline vs YOLO-SAM Comparison

Generate side-by-side visualizations comparing:
- Ground Truth
- AMG Baseline masks
- YOLO-SAM masks

Usage:
    python visualize_comparison.py
    python visualize_comparison.py --num-images 5
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pickle
import argparse


# Configuration
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "plantsegv3"
BASELINE_DIR = PROJECT_ROOT / "results" / "exp-01" / "potato_early_blight_baseline" / "raw_outputs"
YOLO_SAM_DIR = PROJECT_ROOT / "results" / "exp-02" / "yolo_sam_pipeline" / "potato_early_blight" / "raw_outputs"
OUTPUT_DIR = PROJECT_ROOT / "results" / "exp-02" / "comparison_visualizations"


def load_results(pickle_path: Path) -> dict:
    """Load results from pickle file."""
    with open(pickle_path, 'rb') as f:
        return pickle.load(f)


def visualize_comparison(
    image_name: str,
    save_path: Path,
    split: str = "test"
):
    """
    Create side-by-side comparison visualization for a single image.
    """
    # Load image and ground truth
    image_path = DATA_DIR / "images" / split / image_name
    annotation_path = DATA_DIR / "annotations" / split / image_name.replace('.jpg', '.png')

    image = cv2.imread(str(image_path))
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    gt_mask = cv2.imread(str(annotation_path), cv2.IMREAD_GRAYSCALE)

    # Load baseline results
    baseline_pickle = BASELINE_DIR / image_name.replace('.jpg', '.pkl')
    baseline_data = load_results(baseline_pickle)

    # Extract AMG masks
    if baseline_data['sam_results'] is not None and len(baseline_data['sam_results']) > 0:
        sam_results = baseline_data['sam_results'][0]
        if hasattr(sam_results, 'masks') and sam_results.masks is not None:
            amg_masks = sam_results.masks.data.cpu().numpy()
        else:
            amg_masks = np.array([])
    else:
        amg_masks = np.array([])

    # Load YOLO-SAM results
    yolo_sam_pickle = YOLO_SAM_DIR / image_name.replace('.jpg', '.pkl')
    yolo_sam_data = load_results(yolo_sam_pickle)
    yolo_sam_masks = yolo_sam_data.get('sam_masks', [])

    if not isinstance(yolo_sam_masks, np.ndarray):
        yolo_sam_masks = np.array([])

    # Create visualization
    fig, axes = plt.subplots(1, 4, figsize=(24, 6))

    # 1. Original image
    axes[0].imshow(image_rgb)
    axes[0].set_title(f'Original\n{image_name}', fontsize=12, fontweight='bold')
    axes[0].axis('off')

    # 2. Ground truth
    axes[1].imshow(image_rgb)
    axes[1].imshow(gt_mask, alpha=0.5, cmap='jet')

    # Count GT instances
    num_labels, _ = cv2.connectedComponents((gt_mask > 0).astype(np.uint8))
    num_gt_instances = num_labels - 1  # Subtract background

    axes[1].set_title(f'Ground Truth\n{num_gt_instances} lesions', fontsize=12, fontweight='bold')
    axes[1].axis('off')

    # 3. AMG Baseline
    axes[2].imshow(image_rgb)
    if len(amg_masks) > 0:
        combined_amg = np.any(amg_masks, axis=0).astype(np.uint8)
        axes[2].imshow(combined_amg, alpha=0.5, cmap='jet')

    axes[2].set_title(f'AMG Baseline\n{len(amg_masks)} masks', fontsize=12, fontweight='bold')
    axes[2].axis('off')

    # 4. YOLO-SAM
    axes[3].imshow(image_rgb)
    if len(yolo_sam_masks) > 0:
        combined_yolo_sam = np.any(yolo_sam_masks, axis=0).astype(np.uint8)
        axes[3].imshow(combined_yolo_sam, alpha=0.5, cmap='jet')

        # Overlay YOLO boxes
        yolo_boxes = yolo_sam_data.get('yolo_boxes', [])
        for box in yolo_boxes:
            x1, y1, x2, y2 = box
            rect = plt.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                fill=False,
                edgecolor='lime',
                linewidth=1.5,
                linestyle='--',
                alpha=0.6
            )
            axes[3].add_patch(rect)

    axes[3].set_title(f'YOLO-SAM\n{len(yolo_sam_masks)} masks (guided)', fontsize=12, fontweight='bold')
    axes[3].axis('off')

    plt.suptitle(f'Comparison: AMG vs YOLO-SAM', fontsize=16, fontweight='bold')
    plt.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def main():
    """Main visualization pipeline."""
    parser = argparse.ArgumentParser(
        description="Visualize AMG vs YOLO-SAM comparison"
    )

    parser.add_argument(
        '--num-images', type=int, default=10,
        help='Number of images to visualize (default: 10)'
    )

    args = parser.parse_args()

    print("\n" + "="*70)
    print("AMG vs YOLO-SAM Comparison Visualization")
    print("="*70)

    # Get list of images (from YOLO-SAM results)
    yolo_sam_pickles = sorted(YOLO_SAM_DIR.glob('*.pkl'))[:args.num_images]

    print(f"\nGenerating {len(yolo_sam_pickles)} comparison visualizations...")

    for idx, pickle_path in enumerate(yolo_sam_pickles):
        image_name = pickle_path.stem + '.jpg'

        print(f"[{idx+1}/{len(yolo_sam_pickles)}] {image_name}")

        output_path = OUTPUT_DIR / image_name.replace('.jpg', '_comparison.jpg')
        visualize_comparison(image_name, output_path)

    print(f"\nVisualizations saved to: {OUTPUT_DIR}")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()

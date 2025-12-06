"""
Analyze ground truth bounding box size distribution for YOLO filtering.

This script computes min/max bbox dimensions from COCO ground truth annotations
to create reasonable bounds for filtering YOLO predictions.

Usage:
    python analyze_bbox_sizes.py [--split train] [--percentile 5]

Outputs:
    - Size statistics (min, max, mean, std, percentiles)
    - Recommended filtering thresholds
    - Visualization of size distributions
"""

import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Tuple

from utils import load_coco_annotations


# Configuration
PROJECT_ROOT = Path(__file__).parent.parent
COCO_DATA_DIR = PROJECT_ROOT / "data" / "plantsegv3"
RESULTS_DIR = PROJECT_ROOT / "results" / "exp-02" / "bbox_analysis"


def analyze_bbox_sizes(
    annotations: List[Dict],
    images: List[Dict],
    percentile_low: float = 5.0,
    percentile_high: float = 95.0
) -> Dict:
    """
    Analyze bounding box size distribution from COCO annotations.

    Args:
        annotations: List of COCO annotations
        images: List of COCO images
        percentile_low: Lower percentile for filtering (default: 5%)
        percentile_high: Upper percentile for filtering (default: 95%)

    Returns:
        Dictionary with size statistics and recommended thresholds
    """
    # Create image ID to dimensions mapping
    img_dims = {img['id']: (img['width'], img['height']) for img in images}

    # Collect bbox dimensions (absolute pixels)
    widths_px = []
    heights_px = []
    areas_px = []

    # Collect bbox dimensions (% of image)
    widths_pct = []
    heights_pct = []
    areas_pct = []

    for ann in annotations:
        img_id = ann['image_id']
        img_w, img_h = img_dims[img_id]

        x, y, w, h = ann['bbox']
        area = w * h

        # Absolute pixels
        widths_px.append(w)
        heights_px.append(h)
        areas_px.append(area)

        # Percentage of image
        widths_pct.append((w / img_w) * 100)
        heights_pct.append((h / img_h) * 100)
        areas_pct.append((area / (img_w * img_h)) * 100)

    # Convert to numpy arrays
    widths_px = np.array(widths_px)
    heights_px = np.array(heights_px)
    areas_px = np.array(areas_px)
    widths_pct = np.array(widths_pct)
    heights_pct = np.array(heights_pct)
    areas_pct = np.array(areas_pct)

    # Calculate statistics
    stats = {
        'num_annotations': len(annotations),
        'num_images': len(images),

        # Absolute pixel dimensions
        'width_px': {
            'min': np.min(widths_px),
            'max': np.max(widths_px),
            'mean': np.mean(widths_px),
            'std': np.std(widths_px),
            'median': np.median(widths_px),
            f'p{percentile_low}': np.percentile(widths_px, percentile_low),
            f'p{percentile_high}': np.percentile(widths_px, percentile_high),
        },
        'height_px': {
            'min': np.min(heights_px),
            'max': np.max(heights_px),
            'mean': np.mean(heights_px),
            'std': np.std(heights_px),
            'median': np.median(heights_px),
            f'p{percentile_low}': np.percentile(heights_px, percentile_low),
            f'p{percentile_high}': np.percentile(heights_px, percentile_high),
        },
        'area_px': {
            'min': np.min(areas_px),
            'max': np.max(areas_px),
            'mean': np.mean(areas_px),
            'std': np.std(areas_px),
            'median': np.median(areas_px),
            f'p{percentile_low}': np.percentile(areas_px, percentile_low),
            f'p{percentile_high}': np.percentile(areas_px, percentile_high),
        },

        # Percentage of image
        'width_pct': {
            'min': np.min(widths_pct),
            'max': np.max(widths_pct),
            'mean': np.mean(widths_pct),
            'std': np.std(widths_pct),
            'median': np.median(widths_pct),
            f'p{percentile_low}': np.percentile(widths_pct, percentile_low),
            f'p{percentile_high}': np.percentile(widths_pct, percentile_high),
        },
        'height_pct': {
            'min': np.min(heights_pct),
            'max': np.max(heights_pct),
            'mean': np.mean(heights_pct),
            'std': np.std(heights_pct),
            'median': np.median(heights_pct),
            f'p{percentile_low}': np.percentile(heights_pct, percentile_low),
            f'p{percentile_high}': np.percentile(heights_pct, percentile_high),
        },
        'area_pct': {
            'min': np.min(areas_pct),
            'max': np.max(areas_pct),
            'mean': np.mean(areas_pct),
            'std': np.std(areas_pct),
            'median': np.median(areas_pct),
            f'p{percentile_low}': np.percentile(areas_pct, percentile_low),
            f'p{percentile_high}': np.percentile(areas_pct, percentile_high),
        },
    }

    # Calculate recommended filtering thresholds
    # Use percentiles to exclude extreme outliers
    stats['filtering_thresholds'] = {
        'percentile_used': {
            'low': percentile_low,
            'high': percentile_high
        },
        'width_px': {
            'min': stats['width_px'][f'p{percentile_low}'],
            'max': stats['width_px'][f'p{percentile_high}'],
        },
        'height_px': {
            'min': stats['height_px'][f'p{percentile_low}'],
            'max': stats['height_px'][f'p{percentile_high}'],
        },
        'area_px': {
            'min': stats['area_px'][f'p{percentile_low}'],
            'max': stats['area_px'][f'p{percentile_high}'],
        },
        'width_pct': {
            'min': stats['width_pct'][f'p{percentile_low}'],
            'max': stats['width_pct'][f'p{percentile_high}'],
        },
        'height_pct': {
            'min': stats['height_pct'][f'p{percentile_low}'],
            'max': stats['height_pct'][f'p{percentile_high}'],
        },
        'area_pct': {
            'min': stats['area_pct'][f'p{percentile_low}'],
            'max': stats['area_pct'][f'p{percentile_high}'],
        },
    }

    return stats


def print_size_statistics(stats: Dict):
    """Pretty print bbox size statistics."""
    print("\n" + "="*70)
    print("BOUNDING BOX SIZE ANALYSIS")
    print("="*70)

    print(f"\nDataset: {stats['num_images']} images, {stats['num_annotations']} annotations")

    # Absolute pixel dimensions
    print("\n" + "-"*70)
    print("ABSOLUTE DIMENSIONS (pixels)")
    print("-"*70)

    print("\nWidth:")
    print(f"  Min:    {stats['width_px']['min']:.1f} px")
    print(f"  Max:    {stats['width_px']['max']:.1f} px")
    print(f"  Mean:   {stats['width_px']['mean']:.1f} ± {stats['width_px']['std']:.1f} px")
    print(f"  Median: {stats['width_px']['median']:.1f} px")

    print("\nHeight:")
    print(f"  Min:    {stats['height_px']['min']:.1f} px")
    print(f"  Max:    {stats['height_px']['max']:.1f} px")
    print(f"  Mean:   {stats['height_px']['mean']:.1f} ± {stats['height_px']['std']:.1f} px")
    print(f"  Median: {stats['height_px']['median']:.1f} px")

    print("\nArea:")
    print(f"  Min:    {stats['area_px']['min']:.0f} px²")
    print(f"  Max:    {stats['area_px']['max']:.0f} px²")
    print(f"  Mean:   {stats['area_px']['mean']:.0f} ± {stats['area_px']['std']:.0f} px²")
    print(f"  Median: {stats['area_px']['median']:.0f} px²")

    # Percentage of image
    print("\n" + "-"*70)
    print("RELATIVE DIMENSIONS (% of image)")
    print("-"*70)

    print("\nWidth:")
    print(f"  Min:    {stats['width_pct']['min']:.2f}%")
    print(f"  Max:    {stats['width_pct']['max']:.2f}%")
    print(f"  Mean:   {stats['width_pct']['mean']:.2f}% ± {stats['width_pct']['std']:.2f}%")
    print(f"  Median: {stats['width_pct']['median']:.2f}%")

    print("\nHeight:")
    print(f"  Min:    {stats['height_pct']['min']:.2f}%")
    print(f"  Max:    {stats['height_pct']['max']:.2f}%")
    print(f"  Mean:   {stats['height_pct']['mean']:.2f}% ± {stats['height_pct']['std']:.2f}%")
    print(f"  Median: {stats['height_pct']['median']:.2f}%")

    print("\nArea:")
    print(f"  Min:    {stats['area_pct']['min']:.2f}%")
    print(f"  Max:    {stats['area_pct']['max']:.2f}%")
    print(f"  Mean:   {stats['area_pct']['mean']:.2f}% ± {stats['area_pct']['std']:.2f}%")
    print(f"  Median: {stats['area_pct']['median']:.2f}%")

    # Filtering thresholds
    thresholds = stats['filtering_thresholds']
    p_low = thresholds['percentile_used']['low']
    p_high = thresholds['percentile_used']['high']

    print("\n" + "="*70)
    print(f"RECOMMENDED FILTERING THRESHOLDS (p{p_low}-p{p_high})")
    print("="*70)

    print("\nAbsolute (pixels):")
    print(f"  Width:  {thresholds['width_px']['min']:.1f} - {thresholds['width_px']['max']:.1f} px")
    print(f"  Height: {thresholds['height_px']['min']:.1f} - {thresholds['height_px']['max']:.1f} px")
    print(f"  Area:   {thresholds['area_px']['min']:.0f} - {thresholds['area_px']['max']:.0f} px²")

    print("\nRelative (% of image):")
    print(f"  Width:  {thresholds['width_pct']['min']:.2f}% - {thresholds['width_pct']['max']:.2f}%")
    print(f"  Height: {thresholds['height_pct']['min']:.2f}% - {thresholds['height_pct']['max']:.2f}%")
    print(f"  Area:   {thresholds['area_pct']['min']:.2f}% - {thresholds['area_pct']['max']:.2f}%")

    print("\n" + "="*70 + "\n")


def visualize_size_distributions(stats: Dict, save_path: Path):
    """
    Create visualizations of bbox size distributions.

    Args:
        stats: Statistics dictionary from analyze_bbox_sizes
        save_path: Path to save visualization
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # Get percentile values for plotting vertical lines
    p_low = stats['filtering_thresholds']['percentile_used']['low']
    p_high = stats['filtering_thresholds']['percentile_used']['high']

    # Width (pixels)
    ax = axes[0, 0]
    ax.hist(np.clip(list(range(int(stats['width_px']['min']), int(stats['width_px']['max'])+1)), 0, 1000), bins=50, alpha=0.7, edgecolor='black')
    ax.axvline(stats['width_px'][f'p{p_low}'], color='r', linestyle='--', linewidth=2, label=f'p{p_low}')
    ax.axvline(stats['width_px'][f'p{p_high}'], color='r', linestyle='--', linewidth=2, label=f'p{p_high}')
    ax.set_xlabel('Width (pixels)', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Width Distribution (pixels)', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Height (pixels)
    ax = axes[0, 1]
    ax.hist(np.clip(list(range(int(stats['height_px']['min']), int(stats['height_px']['max'])+1)), 0, 1000), bins=50, alpha=0.7, edgecolor='black')
    ax.axvline(stats['height_px'][f'p{p_low}'], color='r', linestyle='--', linewidth=2, label=f'p{p_low}')
    ax.axvline(stats['height_px'][f'p{p_high}'], color='r', linestyle='--', linewidth=2, label=f'p{p_high}')
    ax.set_xlabel('Height (pixels)', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Height Distribution (pixels)', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Area (pixels)
    ax = axes[0, 2]
    # Use log scale for area
    ax.hist(np.log10(np.clip(list(range(int(stats['area_px']['min']), int(stats['area_px']['max'])+1)), 1, None)), bins=50, alpha=0.7, edgecolor='black')
    ax.axvline(np.log10(stats['area_px'][f'p{p_low}']), color='r', linestyle='--', linewidth=2, label=f'p{p_low}')
    ax.axvline(np.log10(stats['area_px'][f'p{p_high}']), color='r', linestyle='--', linewidth=2, label=f'p{p_high}')
    ax.set_xlabel('log10(Area) (pixels²)', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Area Distribution (log scale)', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Width (%)
    ax = axes[1, 0]
    # Create histogram data from stats
    ax.axvline(stats['width_pct'][f'p{p_low}'], color='r', linestyle='--', linewidth=2, label=f'p{p_low}')
    ax.axvline(stats['width_pct'][f'p{p_high}'], color='r', linestyle='--', linewidth=2, label=f'p{p_high}')
    ax.set_xlabel('Width (% of image)', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Width Distribution (% of image)', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 100)

    # Height (%)
    ax = axes[1, 1]
    ax.axvline(stats['height_pct'][f'p{p_low}'], color='r', linestyle='--', linewidth=2, label=f'p{p_low}')
    ax.axvline(stats['height_pct'][f'p{p_high}'], color='r', linestyle='--', linewidth=2, label=f'p{p_high}')
    ax.set_xlabel('Height (% of image)', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Height Distribution (% of image)', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 100)

    # Area (%)
    ax = axes[1, 2]
    ax.axvline(stats['area_pct'][f'p{p_low}'], color='r', linestyle='--', linewidth=2, label=f'p{p_low}')
    ax.axvline(stats['area_pct'][f'p{p_high}'], color='r', linestyle='--', linewidth=2, label=f'p{p_high}')
    ax.set_xlabel('Area (% of image)', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Area Distribution (% of image)', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 100)

    plt.suptitle(
        f'Ground Truth Bounding Box Size Distributions\n'
        f'Red lines show filtering thresholds (p{p_low}-p{p_high})',
        fontsize=16, fontweight='bold', y=0.995
    )
    plt.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Visualization saved to: {save_path}")


def save_thresholds_json(stats: Dict, save_path: Path):
    """Save filtering thresholds to JSON for use in other scripts."""
    thresholds = stats['filtering_thresholds']

    # Create a clean dictionary for JSON export
    output = {
        'percentiles': thresholds['percentile_used'],
        'absolute_pixels': {
            'width': thresholds['width_px'],
            'height': thresholds['height_px'],
            'area': thresholds['area_px'],
        },
        'relative_percent': {
            'width': thresholds['width_pct'],
            'height': thresholds['height_pct'],
            'area': thresholds['area_pct'],
        },
        'num_annotations': stats['num_annotations'],
        'num_images': stats['num_images'],
    }

    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"Thresholds saved to: {save_path}")


def main():
    """Main analysis pipeline."""
    parser = argparse.ArgumentParser(
        description="Analyze ground truth bbox sizes for YOLO filtering"
    )

    parser.add_argument(
        '--split', type=str, default='train', choices=['train', 'val', 'test'],
        help='Data split to analyze (default: train)'
    )
    parser.add_argument(
        '--percentile', type=float, default=5.0,
        help='Percentile for outlier exclusion (default: 5.0, uses p5-p95)'
    )
    parser.add_argument(
        '--disease', type=str, default='potato_early_blight',
        help='Disease class to filter (default: potato_early_blight)'
    )

    args = parser.parse_args()

    print("\n" + "="*70)
    print("Bbox Size Analysis for YOLO Filtering")
    print("="*70)
    print(f"\nSplit: {args.split}")
    print(f"Disease: {args.disease}")
    print(f"Percentile range: p{args.percentile} - p{100-args.percentile}")

    # Load COCO annotations
    coco_json = COCO_DATA_DIR / f"annotation_{args.split}.json"
    print(f"\nLoading annotations from: {coco_json}")

    images, annotations = load_coco_annotations(
        str(coco_json),
        disease_filter=args.disease
    )

    # Analyze sizes
    print("\nAnalyzing bbox sizes...")
    stats = analyze_bbox_sizes(
        annotations, images,
        percentile_low=args.percentile,
        percentile_high=100 - args.percentile
    )

    # Print statistics
    print_size_statistics(stats)

    # Create visualization
    viz_path = RESULTS_DIR / f"bbox_size_distributions_{args.split}.png"
    visualize_size_distributions(stats, viz_path)

    # Save thresholds to JSON
    json_path = RESULTS_DIR / f"bbox_thresholds_{args.split}.json"
    save_thresholds_json(stats, json_path)

    print("\n" + "="*70)
    print("USAGE IN CODE")
    print("="*70)
    print("\nTo use these thresholds for filtering YOLO predictions:")
    print(f"""
import json

# Load thresholds
with open('{json_path}', 'r') as f:
    thresholds = json.load(f)

# Filter predictions by width (pixels)
min_width = thresholds['absolute_pixels']['width']['min']
max_width = thresholds['absolute_pixels']['width']['max']
filtered_preds = [p for p in predictions
                  if min_width <= p['bbox'][2] <= max_width]

# Or filter by area (% of image)
min_area = thresholds['relative_percent']['area']['min']
max_area = thresholds['relative_percent']['area']['max']
""")

    print("="*70 + "\n")


if __name__ == "__main__":
    main()

"""
Evaluate YOLO→SAM Pipeline and Compare with AMG Baseline

This script calculates segmentation metrics for the YOLO-guided SAM approach
and compares it against the AMG baseline from exp-01.

Key metrics:
- mSA (mean Segmentation Accuracy): Average IoU per ground truth lesion
- Fragmentation: Number of predicted masks per ground truth lesion
- Precision: How many predicted masks match ground truth lesions (IoU > 0.5)
- Recall: How many ground truth lesions have at least one matching prediction

Usage:
    python evaluate_yolo_sam.py
    python evaluate_yolo_sam.py --iou-threshold 0.5
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pickle
import json
from typing import List, Dict, Tuple
from collections import defaultdict
import argparse


# Configuration
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "plantsegv3"
BASELINE_DIR = PROJECT_ROOT / "results" / "exp-01" / "potato_early_blight_baseline" / "raw_outputs"
YOLO_SAM_DIR = PROJECT_ROOT / "results" / "exp-02" / "yolo_sam_pipeline" / "potato_early_blight" / "raw_outputs"
OUTPUT_DIR = PROJECT_ROOT / "results" / "exp-02" / "evaluation"


def load_ground_truth(image_name: str, split: str = "test") -> np.ndarray:
    """Load ground truth mask for an image."""
    annotation_path = DATA_DIR / "annotations" / split / image_name.replace('.jpg', '.png')
    gt_mask = cv2.imread(str(annotation_path), cv2.IMREAD_GRAYSCALE)
    return (gt_mask > 0).astype(np.uint8)


def extract_gt_instances(gt_mask: np.ndarray) -> List[np.ndarray]:
    """
    Extract individual instances from ground truth mask.

    Each connected component becomes a separate instance.
    """
    # Find connected components
    num_labels, labels = cv2.connectedComponents(gt_mask)

    instances = []
    for label_id in range(1, num_labels):  # Skip background (0)
        instance_mask = (labels == label_id).astype(np.uint8)
        instances.append(instance_mask)

    return instances


def calculate_iou(mask1: np.ndarray, mask2: np.ndarray) -> float:
    """Calculate IoU between two binary masks."""
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    return intersection / union if union > 0 else 0.0


def calculate_msa(pred_masks: List[np.ndarray], gt_instances: List[np.ndarray]) -> Tuple[float, List[float]]:
    """
    Calculate mean Segmentation Accuracy (mSA).

    For each ground truth instance, find the best matching predicted mask
    and calculate IoU. mSA is the average of these best IoUs.

    Args:
        pred_masks: List of predicted masks
        gt_instances: List of ground truth instance masks

    Returns:
        (mSA, list of best IoUs for each GT instance)
    """
    if len(gt_instances) == 0:
        return 0.0, []

    best_ious = []

    for gt_instance in gt_instances:
        best_iou = 0.0

        for pred_mask in pred_masks:
            iou = calculate_iou(pred_mask, gt_instance)
            if iou > best_iou:
                best_iou = iou

        best_ious.append(best_iou)

    msa = np.mean(best_ious) if best_ious else 0.0

    return msa, best_ious


def calculate_fragmentation(pred_masks: List[np.ndarray], gt_instances: List[np.ndarray], iou_threshold: float = 0.1) -> float:
    """
    Calculate fragmentation: average number of predicted masks per GT instance.

    A predicted mask is counted as fragmenting a GT instance if IoU > threshold.
    """
    if len(gt_instances) == 0:
        return 0.0

    fragments_per_instance = []

    for gt_instance in gt_instances:
        num_fragments = 0

        for pred_mask in pred_masks:
            iou = calculate_iou(pred_mask, gt_instance)
            if iou > iou_threshold:
                num_fragments += 1

        fragments_per_instance.append(num_fragments)

    return np.mean(fragments_per_instance) if fragments_per_instance else 0.0


def calculate_precision_recall(pred_masks: List[np.ndarray], gt_instances: List[np.ndarray], iou_threshold: float = 0.5) -> Tuple[float, float, int, int, int]:
    """
    Calculate precision and recall for instance segmentation.

    Precision: How many predicted masks match at least one GT instance (IoU > threshold)?
    Recall: How many GT instances have at least one matching prediction (IoU > threshold)?

    Returns:
        (precision, recall, TP, FP, FN)
    """
    matched_predictions = set()
    matched_gt = set()

    # Match predictions to GT instances
    for pred_idx, pred_mask in enumerate(pred_masks):
        for gt_idx, gt_instance in enumerate(gt_instances):
            iou = calculate_iou(pred_mask, gt_instance)
            if iou > iou_threshold:
                matched_predictions.add(pred_idx)
                matched_gt.add(gt_idx)
                break  # Match each prediction to at most one GT

    tp = len(matched_predictions)
    fp = len(pred_masks) - len(matched_predictions)
    fn = len(gt_instances) - len(matched_gt)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return precision, recall, tp, fp, fn


def evaluate_single_image(
    pred_masks: List[np.ndarray],
    gt_mask: np.ndarray,
    iou_threshold: float = 0.5
) -> Dict:
    """
    Evaluate predictions for a single image.

    Returns dictionary with all metrics.
    """
    # Extract GT instances
    gt_instances = extract_gt_instances(gt_mask)

    # Calculate metrics
    msa, best_ious = calculate_msa(pred_masks, gt_instances)
    fragmentation = calculate_fragmentation(pred_masks, gt_instances, iou_threshold=0.1)
    precision, recall, tp, fp, fn = calculate_precision_recall(pred_masks, gt_instances, iou_threshold)

    return {
        'msa': msa,
        'best_ious': best_ious,
        'fragmentation': fragmentation,
        'precision': precision,
        'recall': recall,
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'num_pred_masks': len(pred_masks),
        'num_gt_instances': len(gt_instances),
    }


def evaluate_approach(results_dir: Path, approach_name: str, iou_threshold: float = 0.5) -> Dict:
    """
    Evaluate an approach (AMG baseline or YOLO-SAM) on all images.

    Args:
        results_dir: Directory containing pickle files with results
        approach_name: "AMG" or "YOLO-SAM"
        iou_threshold: IoU threshold for precision/recall

    Returns:
        Dictionary with aggregate metrics
    """
    print(f"\nEvaluating {approach_name}...")
    print(f"  Loading results from: {results_dir}")

    pickle_files = sorted(results_dir.glob('*.pkl'))

    if len(pickle_files) == 0:
        print(f"  ERROR: No pickle files found in {results_dir}")
        return {}

    all_image_metrics = []

    for pickle_file in pickle_files:
        # Load results
        with open(pickle_file, 'rb') as f:
            result_data = pickle.load(f)

        image_name = result_data['image_name']

        # Extract masks based on approach
        if approach_name == "AMG":
            # AMG baseline: masks are in sam_results[0].masks.data
            if result_data['sam_results'] is None:
                pred_masks_np = np.array([])
            else:
                sam_results = result_data['sam_results'][0]
                if hasattr(sam_results, 'masks') and sam_results.masks is not None:
                    pred_masks_np = sam_results.masks.data.cpu().numpy()
                else:
                    pred_masks_np = np.array([])
        else:  # YOLO-SAM
            # YOLO-SAM: masks are in sam_masks
            pred_masks_np = result_data.get('sam_masks', [])
            if not isinstance(pred_masks_np, np.ndarray):
                pred_masks_np = np.array([])

        # Convert to list of binary masks
        if len(pred_masks_np) > 0:
            pred_masks = [mask.astype(np.uint8) for mask in pred_masks_np]
        else:
            pred_masks = []

        # Load ground truth
        gt_mask = load_ground_truth(image_name)

        # Evaluate
        metrics = evaluate_single_image(pred_masks, gt_mask, iou_threshold)
        metrics['image_name'] = image_name

        all_image_metrics.append(metrics)

    # Aggregate metrics
    aggregate = {
        'approach': approach_name,
        'num_images': len(all_image_metrics),
        'msa': np.mean([m['msa'] for m in all_image_metrics]),
        'msa_std': np.std([m['msa'] for m in all_image_metrics]),
        'fragmentation': np.mean([m['fragmentation'] for m in all_image_metrics]),
        'fragmentation_std': np.std([m['fragmentation'] for m in all_image_metrics]),
        'precision': np.mean([m['precision'] for m in all_image_metrics]),
        'recall': np.mean([m['recall'] for m in all_image_metrics]),
        'total_tp': sum(m['tp'] for m in all_image_metrics),
        'total_fp': sum(m['fp'] for m in all_image_metrics),
        'total_fn': sum(m['fn'] for m in all_image_metrics),
        'total_pred_masks': sum(m['num_pred_masks'] for m in all_image_metrics),
        'total_gt_instances': sum(m['num_gt_instances'] for m in all_image_metrics),
        'avg_pred_masks_per_image': np.mean([m['num_pred_masks'] for m in all_image_metrics]),
        'avg_gt_instances_per_image': np.mean([m['num_gt_instances'] for m in all_image_metrics]),
        'per_image_metrics': all_image_metrics
    }

    print(f"\n  Results for {approach_name}:")
    print(f"    mSA: {aggregate['msa']:.4f} ± {aggregate['msa_std']:.4f}")
    print(f"    Fragmentation: {aggregate['fragmentation']:.2f} masks/instance")
    print(f"    Precision: {aggregate['precision']:.4f}")
    print(f"    Recall: {aggregate['recall']:.4f}")
    print(f"    Total predicted masks: {aggregate['total_pred_masks']}")
    print(f"    Total GT instances: {aggregate['total_gt_instances']}")

    return aggregate


def compare_approaches(baseline_metrics: Dict, yolo_sam_metrics: Dict, output_dir: Path):
    """
    Compare AMG baseline vs YOLO-SAM and generate report.
    """
    print("\n" + "="*70)
    print("COMPARISON: AMG Baseline vs YOLO-SAM")
    print("="*70)

    metrics_to_compare = [
        ('mSA', 'msa', 'higher_better'),
        ('Fragmentation', 'fragmentation', 'lower_better'),
        ('Precision', 'precision', 'higher_better'),
        ('Recall', 'recall', 'higher_better'),
    ]

    comparison_results = []

    for metric_name, metric_key, direction in metrics_to_compare:
        baseline_val = baseline_metrics[metric_key]
        yolo_sam_val = yolo_sam_metrics[metric_key]

        if direction == 'higher_better':
            improvement = ((yolo_sam_val - baseline_val) / baseline_val * 100) if baseline_val > 0 else 0
            better = "YOLO-SAM" if yolo_sam_val > baseline_val else "AMG"
        else:  # lower_better
            improvement = ((baseline_val - yolo_sam_val) / baseline_val * 100) if baseline_val > 0 else 0
            better = "YOLO-SAM" if yolo_sam_val < baseline_val else "AMG"

        comparison_results.append({
            'metric': metric_name,
            'baseline': baseline_val,
            'yolo_sam': yolo_sam_val,
            'improvement_pct': improvement,
            'better': better
        })

        print(f"\n{metric_name}:")
        print(f"  AMG Baseline: {baseline_val:.4f}")
        print(f"  YOLO-SAM:     {yolo_sam_val:.4f}")
        print(f"  Improvement:  {improvement:+.2f}%")
        print(f"  Winner:       {better}")

    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)

    # Overall winner
    yolo_sam_wins = sum(1 for r in comparison_results if r['better'] == 'YOLO-SAM')
    amg_wins = len(comparison_results) - yolo_sam_wins

    print(f"\nMetrics won:")
    print(f"  YOLO-SAM: {yolo_sam_wins}/{len(comparison_results)}")
    print(f"  AMG:      {amg_wins}/{len(comparison_results)}")

    # Key insights
    print(f"\nKey insights:")
    msa_improvement = comparison_results[0]['improvement_pct']
    frag_improvement = comparison_results[1]['improvement_pct']

    if msa_improvement > 10:
        print(f"  ✓ YOLO-SAM significantly improves mSA ({msa_improvement:+.1f}%)")
    elif msa_improvement > 0:
        print(f"  ~ YOLO-SAM slightly improves mSA ({msa_improvement:+.1f}%)")
    else:
        print(f"  ✗ YOLO-SAM degrades mSA ({msa_improvement:+.1f}%)")

    if frag_improvement > 10:
        print(f"  ✓ YOLO-SAM significantly reduces fragmentation ({frag_improvement:+.1f}%)")
    elif frag_improvement > 0:
        print(f"  ~ YOLO-SAM slightly reduces fragmentation ({frag_improvement:+.1f}%)")
    else:
        print(f"  ✗ YOLO-SAM increases fragmentation ({frag_improvement:+.1f}%)")

    # Save comparison report
    report_path = output_dir / "comparison_report.json"
    report_data = {
        'baseline_metrics': baseline_metrics,
        'yolo_sam_metrics': yolo_sam_metrics,
        'comparison_results': comparison_results,
        'summary': {
            'yolo_sam_wins': yolo_sam_wins,
            'amg_wins': amg_wins,
            'msa_improvement_pct': msa_improvement,
            'fragmentation_improvement_pct': frag_improvement
        }
    }

    with open(report_path, 'w') as f:
        json.dump(report_data, f, indent=2)

    print(f"\nComparison report saved to: {report_path}")

    return comparison_results


def main():
    """Main evaluation pipeline."""
    parser = argparse.ArgumentParser(
        description="Evaluate YOLO→SAM and compare with AMG baseline"
    )

    parser.add_argument(
        '--iou-threshold', type=float, default=0.5,
        help='IoU threshold for precision/recall (default: 0.5)'
    )

    args = parser.parse_args()

    print("\n" + "="*70)
    print("YOLO→SAM Evaluation & Comparison with AMG Baseline")
    print("="*70)
    print(f"\nConfiguration:")
    print(f"  IoU threshold: {args.iou_threshold}")

    # Create output directory
    output_dir = OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    # Evaluate AMG baseline
    baseline_metrics = evaluate_approach(BASELINE_DIR, "AMG", args.iou_threshold)

    # Evaluate YOLO-SAM
    yolo_sam_metrics = evaluate_approach(YOLO_SAM_DIR, "YOLO-SAM", args.iou_threshold)

    # Compare approaches
    if baseline_metrics and yolo_sam_metrics:
        comparison_results = compare_approaches(baseline_metrics, yolo_sam_metrics, output_dir)
    else:
        print("\nERROR: Could not load results for both approaches")
        return

    print("\n" + "="*70)
    print("Evaluation complete!")
    print(f"Results saved to: {output_dir}")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()

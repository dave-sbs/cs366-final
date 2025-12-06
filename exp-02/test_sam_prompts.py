"""
Test YOLO detections with optimized inference parameters for SAM prompting.

This script evaluates whether strict filtering (high confidence, low NMS, limited detections)
can reduce false positives while maintaining sufficient recall for SAM prompting.

Goal: <20 false positives per image, >40% recall on actual lesions

Usage:
    python test_sam_prompts.py --conf 0.85 --iou 0.3 --max-det 50
    python test_sam_prompts.py --conf 0.90 --iou 0.2 --max-det 30
"""

import argparse
import json
import random
from pathlib import Path
from typing import List, Dict, Tuple
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from ultralytics import YOLO

from utils import (
    load_coco_annotations,
    get_image_annotations,
    bbox_coco_to_sam,
    calculate_iou
)


# Configuration
PROJECT_ROOT = Path(__file__).parent.parent
YOLO_DATA_DIR = PROJECT_ROOT / "exp-02" / "yolo_data"
COCO_DATA_DIR = PROJECT_ROOT / "data" / "plantsegv3"
MODEL_PATH = PROJECT_ROOT / "exp-02" / "runs" / "detect" / "potato_early_blight_v1" / "weights" / "best.pt"
RESULTS_DIR = PROJECT_ROOT / "results" / "exp-02" / "filtered_detections"


def run_filtered_inference(
    model: YOLO,
    image_path: Path,
    conf: float = 0.85,
    iou: float = 0.3,
    max_det: int = 50
) -> List[Dict]:
    """
    Run YOLO inference with strict filtering parameters.

    Args:
        model: Loaded YOLO model
        image_path: Path to input image
        conf: Confidence threshold (higher = fewer false positives)
        iou: IoU threshold for NMS (lower = more aggressive merging)
        max_det: Maximum detections per image

    Returns:
        List of detections with format [{'bbox': [x,y,w,h], 'conf': float}]
    """
    results = model.predict(
        source=str(image_path),
        conf=conf,
        iou=iou,
        max_det=max_det,
        verbose=False
    )[0]

    detections = []
    if results.boxes is not None:
        boxes = results.boxes.xyxy.cpu().numpy()  # [x_min, y_min, x_max, y_max]
        confidences = results.boxes.conf.cpu().numpy()

        for box, conf_score in zip(boxes, confidences):
            # Convert to COCO format [x, y, w, h]
            x_min, y_min, x_max, y_max = box
            x = x_min
            y = y_min
            w = x_max - x_min
            h = y_max - y_min

            detections.append({
                'bbox': [float(x), float(y), float(w), float(h)],
                'conf': float(conf_score)
            })

    return detections


def evaluate_detections(
    predictions: List[Dict],
    ground_truths: List[Dict],
    iou_threshold: float = 0.5
) -> Dict:
    """
    Evaluate predictions against ground truth.

    Args:
        predictions: List of predicted bboxes with confidence
        ground_truths: List of ground truth bboxes
        iou_threshold: IoU threshold for matching

    Returns:
        Dictionary with metrics
    """
    # Convert to SAM format for IoU calculation
    pred_boxes = [bbox_coco_to_sam(p['bbox']) for p in predictions]
    gt_boxes = [bbox_coco_to_sam(gt['bbox']) for gt in ground_truths]

    tp = 0
    fp = 0
    matched_gts = set()

    # Sort predictions by confidence
    sorted_preds = sorted(enumerate(predictions), key=lambda x: x[1]['conf'], reverse=True)

    for pred_idx, pred in sorted_preds:
        pred_box = pred_boxes[pred_idx]
        best_iou = 0
        best_gt_idx = -1

        for gt_idx, gt_box in enumerate(gt_boxes):
            if gt_idx in matched_gts:
                continue

            iou = calculate_iou(pred_box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        if best_iou >= iou_threshold:
            tp += 1
            matched_gts.add(best_gt_idx)
        else:
            fp += 1

    fn = len(gt_boxes) - len(matched_gts)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return {
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'total_preds': len(predictions),
        'total_gt': len(ground_truths),
        'matched_gt': len(matched_gts)
    }


def visualize_filtered_detections(
    image: np.ndarray,
    predictions: List[Dict],
    ground_truths: List[Dict],
    metrics: Dict,
    filename: str,
    save_path: Path
):
    """
    Visualize filtered detections vs ground truth.

    Args:
        image: Input image (RGB)
        predictions: List of predicted bboxes
        ground_truths: List of GT bboxes
        metrics: Evaluation metrics
        filename: Image filename
        save_path: Path to save visualization
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    # Ground Truth
    axes[0].imshow(image)
    for gt in ground_truths:
        x, y, w, h = gt['bbox']
        rect = patches.Rectangle(
            (x, y), w, h,
            linewidth=2,
            edgecolor='lime',
            facecolor='none'
        )
        axes[0].add_patch(rect)
    axes[0].set_title(f'Ground Truth\n{len(ground_truths)} lesions',
                      fontsize=12, fontweight='bold')
    axes[0].axis('off')

    # Filtered Predictions
    axes[1].imshow(image)

    # Color predictions by confidence
    for pred in predictions:
        x, y, w, h = pred['bbox']
        conf = pred['conf']

        # High confidence = green, low = yellow
        if conf >= 0.90:
            color = 'lime'
        elif conf >= 0.80:
            color = 'yellow'
        else:
            color = 'orange'

        rect = patches.Rectangle(
            (x, y), w, h,
            linewidth=2,
            edgecolor=color,
            facecolor='none',
            alpha=0.8
        )
        axes[1].add_patch(rect)

        # Add confidence label
        axes[1].text(
            x, y - 5,
            f'{conf:.2f}',
            color=color,
            fontsize=8,
            bbox=dict(boxstyle='round', facecolor='black', alpha=0.6)
        )

    title = (f'Filtered Predictions: {len(predictions)} boxes\n'
             f'TP={metrics["tp"]} FP={metrics["fp"]} FN={metrics["fn"]} | '
             f'P={metrics["precision"]:.2f} R={metrics["recall"]:.2f} F1={metrics["f1"]:.2f}')
    axes[1].set_title(title, fontsize=12, fontweight='bold')
    axes[1].axis('off')

    plt.suptitle(filename, fontsize=14, fontweight='bold')
    plt.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def main():
    """Main evaluation pipeline."""
    parser = argparse.ArgumentParser(
        description="Test YOLO with optimized inference for SAM prompting"
    )

    parser.add_argument(
        '--conf', type=float, default=0.85,
        help='Confidence threshold (default: 0.85)'
    )
    parser.add_argument(
        '--iou', type=float, default=0.3,
        help='NMS IoU threshold (default: 0.3)'
    )
    parser.add_argument(
        '--max-det', type=int, default=50,
        help='Maximum detections per image (default: 50)'
    )
    parser.add_argument(
        '--num-samples', type=int, default=10,
        help='Number of test images to evaluate (default: 10)'
    )
    parser.add_argument(
        '--split', type=str, default='test', choices=['train', 'val', 'test'],
        help='Data split to test (default: test)'
    )

    args = parser.parse_args()

    print("\n" + "="*70)
    print("YOLO Filtered Inference Test for SAM Prompting")
    print("="*70)
    print(f"\nInference parameters:")
    print(f"  Confidence threshold: {args.conf}")
    print(f"  NMS IoU threshold: {args.iou}")
    print(f"  Max detections: {args.max_det}")
    print(f"  Split: {args.split}")
    print(f"  Samples: {args.num_samples}")

    # Load model
    if not MODEL_PATH.exists():
        print(f"\nERROR: Model not found at {MODEL_PATH}")
        print("Run train_yolo.py first to train the model")
        return

    print(f"\nLoading model from: {MODEL_PATH}")
    model = YOLO(str(MODEL_PATH))

    # Load COCO annotations for ground truth
    coco_json = COCO_DATA_DIR / f"annotation_{args.split}.json"
    print(f"Loading COCO annotations from: {coco_json}")

    coco_images, coco_annotations = load_coco_annotations(
        str(coco_json),
        disease_filter='potato_early_blight'
    )

    # Create filename to image info mapping
    filename_to_info = {img['file_name']: img for img in coco_images}

    # Get image directory
    image_dir = YOLO_DATA_DIR / args.split / 'images'

    # Select random sample of images
    all_images = sorted(image_dir.glob('*.jpg'))
    sample_images = random.sample(all_images, min(args.num_samples, len(all_images)))

    print(f"\nEvaluating {len(sample_images)} images...")
    print("="*70)

    # Track overall metrics
    all_metrics = []

    for img_path in sample_images:
        img_filename = img_path.name

        # Load image
        image = cv2.imread(str(img_path))
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Get ground truth
        if img_filename not in filename_to_info:
            print(f"WARNING: No COCO annotations for {img_filename}, skipping")
            continue

        img_info = filename_to_info[img_filename]
        img_anns = get_image_annotations(img_info['id'], coco_annotations)
        ground_truths = [{'bbox': ann['bbox']} for ann in img_anns]

        # Run filtered inference
        predictions = run_filtered_inference(
            model, img_path,
            conf=args.conf,
            iou=args.iou,
            max_det=args.max_det
        )

        # Evaluate
        metrics = evaluate_detections(predictions, ground_truths)
        all_metrics.append(metrics)

        # Print per-image results
        print(f"\n{img_filename}:")
        print(f"  GT lesions: {metrics['total_gt']}")
        print(f"  Predictions: {metrics['total_preds']}")
        print(f"  TP={metrics['tp']} FP={metrics['fp']} FN={metrics['fn']}")
        print(f"  Precision: {metrics['precision']:.3f}")
        print(f"  Recall: {metrics['recall']:.3f}")
        print(f"  F1: {metrics['f1']:.3f}")

        # Visualize
        save_path = RESULTS_DIR / f"{img_filename.replace('.jpg', '_filtered.jpg')}"
        visualize_filtered_detections(
            image_rgb, predictions, ground_truths,
            metrics, img_filename, save_path
        )

    # Calculate average metrics
    print("\n" + "="*70)
    print("OVERALL RESULTS")
    print("="*70)

    avg_metrics = {
        'precision': np.mean([m['precision'] for m in all_metrics]),
        'recall': np.mean([m['recall'] for m in all_metrics]),
        'f1': np.mean([m['f1'] for m in all_metrics]),
        'avg_preds_per_image': np.mean([m['total_preds'] for m in all_metrics]),
        'avg_fp_per_image': np.mean([m['fp'] for m in all_metrics]),
        'total_tp': sum(m['tp'] for m in all_metrics),
        'total_fp': sum(m['fp'] for m in all_metrics),
        'total_fn': sum(m['fn'] for m in all_metrics),
        'total_gt': sum(m['total_gt'] for m in all_metrics)
    }

    print(f"\nAverage metrics across {len(all_metrics)} images:")
    print(f"  Precision: {avg_metrics['precision']:.3f}")
    print(f"  Recall: {avg_metrics['recall']:.3f}")
    print(f"  F1 Score: {avg_metrics['f1']:.3f}")
    print(f"\nDetection counts:")
    print(f"  Avg predictions/image: {avg_metrics['avg_preds_per_image']:.1f}")
    print(f"  Avg false positives/image: {avg_metrics['avg_fp_per_image']:.1f}")
    print(f"\nOverall confusion matrix:")
    print(f"  True Positives: {avg_metrics['total_tp']}")
    print(f"  False Positives: {avg_metrics['total_fp']}")
    print(f"  False Negatives: {avg_metrics['total_fn']}")
    print(f"  Total GT lesions: {avg_metrics['total_gt']}")

    # Verdict
    print("\n" + "="*70)
    print("VERDICT FOR SAM PROMPTING")
    print("="*70)

    fp_per_image = avg_metrics['avg_fp_per_image']
    recall = avg_metrics['recall']

    print(f"\nTarget: <20 FP/image, >40% recall")
    print(f"Achieved: {fp_per_image:.1f} FP/image, {recall*100:.1f}% recall")

    if fp_per_image < 20 and recall > 0.40:
        print("\n✓ SUCCESS: Filtering is effective!")
        print("→ Proceed to SAM integration with these parameters")
        print(f"   Recommended: conf={args.conf}, iou={args.iou}, max_det={args.max_det}")
    elif fp_per_image < 20:
        print("\n⚠ PARTIAL SUCCESS: Low FP but recall too low")
        print("→ Try lowering confidence threshold (e.g., conf=0.75)")
        print("   OR proceed to Phase 2 retraining")
    elif recall > 0.40:
        print("\n⚠ PARTIAL SUCCESS: Good recall but too many FP")
        print("→ Try higher confidence threshold (e.g., conf=0.90)")
        print("   OR proceed to Phase 2 retraining")
    else:
        print("\n✗ FAILED: Both FP and recall need improvement")
        print("→ Proceed to Phase 2: Retrain with reduced augmentation")

    print(f"\nVisualizations saved to: {RESULTS_DIR}")
    print("="*70 + "\n")

    # Save summary to JSON
    summary_path = RESULTS_DIR / "filter_test_summary.json"
    summary = {
        'parameters': {
            'conf': args.conf,
            'iou': args.iou,
            'max_det': args.max_det,
            'split': args.split
        },
        'metrics': avg_metrics,
        'per_image': all_metrics
    }

    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"Summary saved to: {summary_path}\n")


if __name__ == "__main__":
    main()

"""
Evaluate YOLO11 object detector for potato_early_blight detection.

This script:
1. Loads trained YOLO model
2. Runs inference on test set
3. Calculates quantitative metrics (mAP, precision, recall)
4. Tunes confidence threshold for optimal SAM prompting
5. Creates visualizations
6. Generates evaluation report

Usage:
    python evaluate_yolo.py --weights runs/detect/potato_early_blight_v1/weights/best.pt
"""

import argparse
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
from tqdm import tqdm
from ultralytics import YOLO
import yaml

from utils import (
    load_coco_annotations,
    bbox_coco_to_yolo,
    visualize_detections,
    calculate_detection_metrics,
    get_image_annotations
)


# Configuration
PROJECT_ROOT = Path(__file__).parent.parent
YOLO_DATA_DIR = PROJECT_ROOT / "exp-02" / "yolo_data"
DATA_YAML = YOLO_DATA_DIR / "data.yaml"
RESULTS_DIR = PROJECT_ROOT / "results" / "exp-02"


def load_trained_model(weights_path: str) -> YOLO:
    """Load trained YOLO model from weights."""
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Model weights not found: {weights_path}")

    print(f"Loading model from: {weights_path}")
    model = YOLO(weights_path)
    return model


def run_official_validation(model: YOLO, data_yaml: str) -> dict:
    """
    Run YOLO's built-in validation on test set.

    Args:
        model: Trained YOLO model
        data_yaml: Path to data.yaml

    Returns:
        Validation metrics dictionary
    """
    print("\n" + "="*60)
    print("Running Official YOLO Validation")
    print("="*60 + "\n")

    metrics = model.val(
        data=data_yaml,
        split='test',  # Validate on test set
        batch=16,
        imgsz=640,
        plots=True,
        save_json=True,
        verbose=True
    )

    print("\nValidation Results:")
    print(f"  mAP@0.5: {metrics.box.map50:.4f}")
    print(f"  mAP@0.5:0.95: {metrics.box.map:.4f}")
    print(f"  Precision: {metrics.box.mp:.4f}")
    print(f"  Recall: {metrics.box.mr:.4f}")

    return {
        'map50': metrics.box.map50,
        'map50_95': metrics.box.map,
        'precision': metrics.box.mp,
        'recall': metrics.box.mr
    }


def evaluate_confidence_thresholds(
    model: YOLO,
    test_images_dir: Path,
    ground_truth_annotations: list,
    ground_truth_images: list,
    thresholds: list = [0.1, 0.25, 0.5, 0.7]
) -> dict:
    """
    Evaluate model at different confidence thresholds.

    Args:
        model: Trained YOLO model
        test_images_dir: Directory with test images
        ground_truth_annotations: COCO annotations
        ground_truth_images: COCO images metadata
        thresholds: List of confidence thresholds to test

    Returns:
        Dictionary mapping threshold to metrics
    """
    print("\n" + "="*60)
    print("Evaluating Confidence Thresholds")
    print("="*60)

    # Create image filename to ID mapping
    filename_to_info = {img['file_name']: img for img in ground_truth_images}

    results_by_threshold = {}

    for conf_thresh in thresholds:
        print(f"\nTesting confidence threshold: {conf_thresh}")

        predictions = []
        ground_truths = []

        # Get all test images
        test_images = sorted(test_images_dir.glob('*.jpg'))

        for img_path in tqdm(test_images, desc=f"Conf={conf_thresh}"):
            img_filename = img_path.name

            # Get ground truth for this image
            if img_filename not in filename_to_info:
                continue

            img_info = filename_to_info[img_filename]
            img_id = img_info['id']
            img_width = img_info['width']
            img_height = img_info['height']

            # Get ground truth bboxes
            gt_anns = get_image_annotations(img_id, ground_truth_annotations)
            for ann in gt_anns:
                ground_truths.append({
                    'bbox': ann['bbox'],
                    'image_id': img_id
                })

            # Run YOLO prediction
            results = model.predict(
                source=str(img_path),
                conf=conf_thresh,
                verbose=False,
                save=False
            )

            # Extract predictions
            if len(results) > 0 and results[0].boxes is not None:
                boxes = results[0].boxes
                for i in range(len(boxes)):
                    # Get xyxy format
                    xyxy = boxes.xyxy[i].cpu().numpy()
                    score = boxes.conf[i].cpu().item()

                    # Convert to COCO format [x, y, w, h]
                    x_min, y_min, x_max, y_max = xyxy
                    bbox_coco = [x_min, y_min, x_max - x_min, y_max - y_min]

                    predictions.append({
                        'bbox': bbox_coco,
                        'score': score,
                        'image_id': img_id
                    })

        # Calculate metrics
        metrics = calculate_detection_metrics(
            predictions,
            ground_truths,
            iou_threshold=0.5
        )

        results_by_threshold[conf_thresh] = {
            'num_predictions': len(predictions),
            'num_ground_truths': len(ground_truths),
            **metrics
        }

        print(f"  Predictions: {len(predictions)}")
        print(f"  Ground truths: {len(ground_truths)}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall: {metrics['recall']:.4f}")
        print(f"  F1: {metrics['f1']:.4f}")

    return results_by_threshold


def plot_threshold_analysis(results_by_threshold: dict, save_path: Path):
    """
    Plot precision, recall, F1 vs confidence threshold.

    Args:
        results_by_threshold: Results from evaluate_confidence_thresholds
        save_path: Path to save plot
    """
    thresholds = sorted(results_by_threshold.keys())
    precisions = [results_by_threshold[t]['precision'] for t in thresholds]
    recalls = [results_by_threshold[t]['recall'] for t in thresholds]
    f1_scores = [results_by_threshold[t]['f1'] for t in thresholds]

    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    ax.plot(thresholds, precisions, 'b-o', label='Precision', linewidth=2)
    ax.plot(thresholds, recalls, 'r-s', label='Recall', linewidth=2)
    ax.plot(thresholds, f1_scores, 'g-^', label='F1 Score', linewidth=2)

    ax.set_xlabel('Confidence Threshold', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Detection Metrics vs Confidence Threshold', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1.05])

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"\nThreshold analysis plot saved to: {save_path}")


def visualize_predictions_with_gt(
    model: YOLO,
    test_images_dir: Path,
    ground_truth_annotations: list,
    ground_truth_images: list,
    output_dir: Path,
    conf_threshold: float = 0.25,
    num_images: int = 10
):
    """
    Visualize model predictions side-by-side with ground truth annotations.

    Args:
        model: Trained YOLO model
        test_images_dir: Directory with test images
        ground_truth_annotations: COCO ground truth annotations
        ground_truth_images: COCO images metadata
        output_dir: Directory to save visualizations
        conf_threshold: Confidence threshold to use
        num_images: Number of images to visualize
    """
    print("\n" + "="*60)
    print(f"Visualizing Predictions vs Ground Truth (conf={conf_threshold})")
    print("="*60)

    output_dir.mkdir(parents=True, exist_ok=True)

    # Create image filename to ID mapping
    filename_to_info = {img['file_name']: img for img in ground_truth_images}

    # Get sample test images
    test_images = sorted(test_images_dir.glob('*.jpg'))[:num_images]

    for img_path in tqdm(test_images, desc="Creating comparison visualizations"):
        img_filename = img_path.name

        # Skip if no ground truth
        if img_filename not in filename_to_info:
            continue

        # Load image
        image = cv2.imread(str(img_path))
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Get ground truth bboxes
        img_info = filename_to_info[img_filename]
        img_id = img_info['id']
        gt_anns = get_image_annotations(img_id, ground_truth_annotations)
        gt_bboxes = [ann['bbox'] for ann in gt_anns]

        # Run prediction
        results = model.predict(
            source=str(img_path),
            conf=conf_threshold,
            save=False,
            verbose=False
        )

        # Extract predictions
        pred_bboxes = []
        pred_scores = []

        if len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            for i in range(len(boxes)):
                # Get xyxy format
                xyxy = boxes.xyxy[i].cpu().numpy()
                score = boxes.conf[i].cpu().item()

                # Convert to COCO format
                x_min, y_min, x_max, y_max = xyxy
                bbox_coco = [x_min, y_min, x_max - x_min, y_max - y_min]

                pred_bboxes.append(bbox_coco)
                pred_scores.append(score)

        # Create side-by-side visualization
        fig, axes = plt.subplots(1, 3, figsize=(21, 7))

        # 1. Original image
        axes[0].imshow(image_rgb)
        axes[0].set_title('Original Image', fontsize=12, fontweight='bold')
        axes[0].axis('off')

        # 2. Ground truth
        axes[1].imshow(image_rgb)
        for bbox in gt_bboxes:
            x, y, w, h = bbox
            rect = patches.Rectangle(
                (x, y), w, h,
                linewidth=3,
                edgecolor='red',
                facecolor='none'
            )
            axes[1].add_patch(rect)
        axes[1].set_title(f'Ground Truth ({len(gt_bboxes)} lesions)',
                         fontsize=12, fontweight='bold', color='red')
        axes[1].axis('off')

        # 3. Model predictions
        axes[2].imshow(image_rgb)
        for bbox, score in zip(pred_bboxes, pred_scores):
            x, y, w, h = bbox
            rect = patches.Rectangle(
                (x, y), w, h,
                linewidth=3,
                edgecolor='lime',
                facecolor='none'
            )
            axes[2].add_patch(rect)
            # Add confidence score
            axes[2].text(
                x, y - 5,
                f'{score:.2f}',
                color='lime',
                fontsize=10,
                fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.7)
            )
        axes[2].set_title(f'Model Predictions ({len(pred_bboxes)} detections)',
                         fontsize=12, fontweight='bold', color='lime')
        axes[2].axis('off')

        plt.suptitle(f'{img_filename} - Confidence Threshold: {conf_threshold}',
                    fontsize=14, fontweight='bold')
        plt.tight_layout()

        # Save
        save_path = output_dir / f"{img_path.stem}_comparison.jpg"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

    print(f"\nComparison visualizations saved to: {output_dir}")


def visualize_predictions(
    model: YOLO,
    test_images_dir: Path,
    output_dir: Path,
    conf_threshold: float = 0.25,
    num_images: int = 10
):
    """
    Visualize model predictions on sample test images.

    Args:
        model: Trained YOLO model
        test_images_dir: Directory with test images
        output_dir: Directory to save visualizations
        conf_threshold: Confidence threshold to use
        num_images: Number of images to visualize
    """
    print("\n" + "="*60)
    print(f"Visualizing Predictions (conf={conf_threshold})")
    print("="*60)

    output_dir.mkdir(parents=True, exist_ok=True)

    # Get sample test images
    test_images = sorted(test_images_dir.glob('*.jpg'))[:num_images]

    for img_path in tqdm(test_images, desc="Creating visualizations"):
        # Run prediction
        results = model.predict(
            source=str(img_path),
            conf=conf_threshold,
            save=False,
            verbose=False
        )

        # Load image
        image = cv2.imread(str(img_path))
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Extract predictions
        bboxes = []
        scores = []

        if len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            for i in range(len(boxes)):
                # Get xyxy format
                xyxy = boxes.xyxy[i].cpu().numpy()
                score = boxes.conf[i].cpu().item()

                # Convert to COCO format
                x_min, y_min, x_max, y_max = xyxy
                bbox_coco = [x_min, y_min, x_max - x_min, y_max - y_min]

                bboxes.append(bbox_coco)
                scores.append(score)

        # Visualize
        save_path = output_dir / f"{img_path.stem}_pred.jpg"
        visualize_detections(
            image_rgb,
            bboxes,
            scores=scores,
            labels=['lesion'] * len(bboxes),
            save_path=str(save_path),
            show=False
        )

    print(f"\nVisualizations saved to: {output_dir}")


def generate_evaluation_report(
    official_metrics: dict,
    threshold_results: dict,
    save_path: Path
):
    """
    Generate text evaluation report.

    Args:
        official_metrics: Results from official validation
        threshold_results: Results from threshold tuning
        save_path: Path to save report
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)

    with open(save_path, 'w') as f:
        f.write("="*60 + "\n")
        f.write("YOLO11 Evaluation Report - Potato Early Blight Detection\n")
        f.write("="*60 + "\n\n")

        f.write("1. Official Validation Metrics (Test Set)\n")
        f.write("-" * 60 + "\n")
        f.write(f"mAP@0.5:      {official_metrics['map50']:.4f}\n")
        f.write(f"mAP@0.5:0.95: {official_metrics['map50_95']:.4f}\n")
        f.write(f"Precision:    {official_metrics['precision']:.4f}\n")
        f.write(f"Recall:       {official_metrics['recall']:.4f}\n\n")

        f.write("2. Confidence Threshold Analysis\n")
        f.write("-" * 60 + "\n")
        f.write(f"{'Threshold':<12} {'Precision':<12} {'Recall':<12} {'F1':<12} {'Predictions'}\n")
        f.write("-" * 60 + "\n")

        for thresh in sorted(threshold_results.keys()):
            res = threshold_results[thresh]
            f.write(
                f"{thresh:<12.2f} "
                f"{res['precision']:<12.4f} "
                f"{res['recall']:<12.4f} "
                f"{res['f1']:<12.4f} "
                f"{res['num_predictions']}\n"
            )

        # Find optimal threshold (best F1)
        best_thresh = max(
            threshold_results.keys(),
            key=lambda t: threshold_results[t]['f1']
        )
        best_metrics = threshold_results[best_thresh]

        f.write("\n3. Recommended Confidence Threshold for SAM Prompting\n")
        f.write("-" * 60 + "\n")
        f.write(f"Optimal threshold: {best_thresh:.2f}\n")
        f.write(f"  Precision: {best_metrics['precision']:.4f}\n")
        f.write(f"  Recall:    {best_metrics['recall']:.4f}\n")
        f.write(f"  F1 Score:  {best_metrics['f1']:.4f}\n\n")

        f.write("4. Success Criteria Assessment\n")
        f.write("-" * 60 + "\n")
        f.write(f"mAP@0.5 > 0.6:    {'✓ PASS' if official_metrics['map50'] > 0.6 else '✗ FAIL'}\n")
        f.write(f"Precision > 0.7:  {'✓ PASS' if best_metrics['precision'] > 0.7 else '✗ FAIL'}\n")
        f.write(f"Recall > 0.6:     {'✓ PASS' if best_metrics['recall'] > 0.6 else '✗ FAIL'}\n\n")

        # Decision
        meets_criteria = (
            official_metrics['map50'] > 0.6 and
            best_metrics['precision'] > 0.7 and
            best_metrics['recall'] > 0.6
        )

        f.write("5. Decision\n")
        f.write("-" * 60 + "\n")
        if meets_criteria:
            f.write("✓ YOLO performance meets success criteria\n")
            f.write("→ Proceed to Phase 1.2: YOLO → SAM Pipeline Integration\n")
        else:
            f.write("⚠ YOLO performance below success criteria\n")
            f.write("→ Consider: Longer training, larger model, or hyperparameter tuning\n")

        f.write("\n" + "="*60 + "\n")

    print(f"\nEvaluation report saved to: {save_path}")


def main():
    """Main evaluation pipeline."""
    parser = argparse.ArgumentParser(
        description="Evaluate YOLO11 for potato early blight detection"
    )

    parser.add_argument(
        '--weights', type=str,
        default='runs/detect/potato_early_blight_v1/weights/best.pt',
        help='Path to trained model weights'
    )
    parser.add_argument(
        '--conf', type=float, default=0.7,
        help='Confidence threshold for visualization (default: 0.25)'
    )
    parser.add_argument(
        '--num-vis', type=int, default=None,
        help='Number of images to visualize (default: all)'
    )

    args = parser.parse_args()

    # Convert to absolute path if relative
    weights_path = args.weights
    if not os.path.isabs(weights_path):
        weights_path = str(PROJECT_ROOT / "exp-02" / weights_path)

    print("\n" + "="*60)
    print("YOLO11 Evaluation for Potato Early Blight Detection")
    print("="*60)

    # Load model
    model = load_trained_model(weights_path)

    # Load data config
    with open(DATA_YAML, 'r') as f:
        data_config = yaml.safe_load(f)

    # Get test set info
    test_images_dir = Path(data_config['path']) / data_config['test']
    coco_test_json = PROJECT_ROOT / "data" / "plantsegv3" / "annotation_test.json"

    # Load ground truth annotations
    print("\nLoading ground truth annotations...")
    gt_images, gt_annotations = load_coco_annotations(
        str(coco_test_json),
        disease_filter='potato_early_blight'
    )

    # 1. Official validation
    official_metrics = run_official_validation(model, str(DATA_YAML))

    # 2. Threshold analysis
    threshold_results = evaluate_confidence_thresholds(
        model,
        test_images_dir,
        gt_annotations,
        gt_images,
        thresholds=[0.1, 0.25, 0.5, 0.7]
    )

    # 3. Plot threshold analysis
    plot_save_path = RESULTS_DIR / "threshold_analysis.png"
    plot_threshold_analysis(threshold_results, plot_save_path)

    # 4. Visualize predictions with ground truth comparison
    vis_output_dir = RESULTS_DIR / "visualizations_comparison"
    visualize_predictions_with_gt(
        model,
        test_images_dir,
        gt_annotations,
        gt_images,
        vis_output_dir,
        conf_threshold=args.conf,
        num_images=args.num_vis if args.num_vis else len(gt_images)
    )

    # 5. Generate report
    report_path = RESULTS_DIR / "evaluation_report.txt"
    generate_evaluation_report(
        official_metrics,
        threshold_results,
        report_path
    )

    print("\n" + "="*60)
    print("Evaluation Complete!")
    print("="*60)
    print(f"\nResults directory: {RESULTS_DIR}")
    print(f"  - Report: {report_path}")
    print(f"  - Threshold analysis: {plot_save_path}")
    print(f"  - Comparison visualizations: {vis_output_dir}")
    print(f"    (Red = Ground Truth, Green = Model Predictions @ conf={args.conf})")
    print("\nReview the evaluation report to decide next steps.")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()

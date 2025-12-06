"""
Utility functions for YOLO detection and SAM segmentation pipeline.

This module provides:
- COCO annotation loading and filtering
- Bounding box format conversion (COCO ↔ YOLO ↔ SAM)
- Reusable functions from exp-01
- Metrics calculation and visualization
"""

import json
import os
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Tuple, Optional

# Import reusable functions from exp-01
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'exp-01'))
from inspect_sam_masks import load_image_and_gt, analyze_masks


def load_coco_annotations(
    json_path: str,
    disease_filter: Optional[str] = None
) -> Tuple[List[Dict], List[Dict]]:
    """
    Load COCO annotations and optionally filter by disease class.

    Args:
        json_path: Path to COCO annotation JSON file
        disease_filter: Disease name to filter (e.g., 'potato_early_blight')
                       If None, returns all annotations

    Returns:
        Tuple of (filtered_images, filtered_annotations)
    """
    with open(json_path, 'r') as f:
        coco_data = json.load(f)

    images = coco_data['images']
    annotations = coco_data['annotations']

    if disease_filter is None:
        return images, annotations

    # Filter images by disease class in filename
    filtered_images = [
        img for img in images
        if disease_filter in img['file_name']
    ]

    # Get image IDs for filtered images
    image_ids = {img['id'] for img in filtered_images}

    # Filter annotations for these images
    filtered_annotations = [
        ann for ann in annotations
        if ann['image_id'] in image_ids
    ]

    print(f"Loaded {len(filtered_images)} images with {len(filtered_annotations)} annotations")
    print(f"Average annotations per image: {len(filtered_annotations) / len(filtered_images):.2f}")

    return filtered_images, filtered_annotations


def bbox_coco_to_yolo(
    bbox: List[float],
    img_width: int,
    img_height: int
) -> List[float]:
    """
    Convert COCO bbox format to YOLO format with proper boundary clamping.

    Args:
        bbox: [x, y, width, height] in absolute pixels (COCO format)
        img_width: Image width in pixels
        img_height: Image height in pixels

    Returns:
        [x_center, y_center, width, height] normalized to [0, 1] (YOLO format)
    """
    x, y, w, h = bbox

    # Clamp COCO bbox to image boundaries FIRST (in pixel coordinates)
    x_min = max(0, x)
    y_min = max(0, y)
    x_max = min(img_width, x + w)
    y_max = min(img_height, y + h)

    # Recalculate width/height from clamped bounds
    w_clamped = x_max - x_min
    h_clamped = y_max - y_min

    # Now convert to YOLO format (normalized center coordinates + dimensions)
    x_center = (x_min + w_clamped / 2) / img_width
    y_center = (y_min + h_clamped / 2) / img_height
    width = w_clamped / img_width
    height = h_clamped / img_height

    return [x_center, y_center, width, height]


def bbox_yolo_to_coco(
    bbox: List[float],
    img_width: int,
    img_height: int
) -> List[float]:
    """
    Convert YOLO bbox format to COCO format.

    Args:
        bbox: [x_center, y_center, width, height] normalized (YOLO format)
        img_width: Image width in pixels
        img_height: Image height in pixels

    Returns:
        [x, y, width, height] in absolute pixels (COCO format)
    """
    x_center, y_center, w_norm, h_norm = bbox

    # Denormalize
    w = w_norm * img_width
    h = h_norm * img_height

    # Convert to top-left corner
    x = (x_center * img_width) - (w / 2)
    y = (y_center * img_height) - (h / 2)

    return [x, y, w, h]


def bbox_coco_to_sam(bbox: List[float]) -> List[float]:
    """
    Convert COCO bbox format to SAM format.

    Args:
        bbox: [x, y, width, height] in absolute pixels (COCO format)

    Returns:
        [x_min, y_min, x_max, y_max] in absolute pixels (SAM format)
    """
    x, y, w, h = bbox
    return [x, y, x + w, y + h]


def bbox_sam_to_coco(bbox: List[float]) -> List[float]:
    """
    Convert SAM bbox format to COCO format.

    Args:
        bbox: [x_min, y_min, x_max, y_max] in absolute pixels (SAM format)

    Returns:
        [x, y, width, height] in absolute pixels (COCO format)
    """
    x_min, y_min, x_max, y_max = bbox
    return [x_min, y_min, x_max - x_min, y_max - y_min]


def get_image_annotations(
    image_id: int,
    annotations: List[Dict]
) -> List[Dict]:
    """
    Get all annotations for a specific image.

    Args:
        image_id: COCO image ID
        annotations: List of all annotations

    Returns:
        List of annotations for this image
    """
    return [ann for ann in annotations if ann['image_id'] == image_id]


def calculate_iou(box1: List[float], box2: List[float]) -> float:
    """
    Calculate IoU (Intersection over Union) between two bboxes.

    Args:
        box1, box2: Bboxes in format [x_min, y_min, x_max, y_max]

    Returns:
        IoU value between 0 and 1
    """
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2

    # Calculate intersection
    x_inter_min = max(x1_min, x2_min)
    y_inter_min = max(y1_min, y2_min)
    x_inter_max = min(x1_max, x2_max)
    y_inter_max = min(y1_max, y2_max)

    if x_inter_max < x_inter_min or y_inter_max < y_inter_min:
        return 0.0

    inter_area = (x_inter_max - x_inter_min) * (y_inter_max - y_inter_min)

    # Calculate union
    box1_area = (x1_max - x1_min) * (y1_max - y1_min)
    box2_area = (x2_max - x2_min) * (y2_max - y2_min)
    union_area = box1_area + box2_area - inter_area

    return inter_area / union_area if union_area > 0 else 0.0


def calculate_detection_metrics(
    predictions: List[Dict],
    ground_truths: List[Dict],
    iou_threshold: float = 0.5
) -> Dict[str, float]:
    """
    Calculate detection metrics (precision, recall, F1).

    Args:
        predictions: List of predicted bboxes with format:
                    [{'bbox': [x,y,w,h], 'score': float, 'image_id': int}]
        ground_truths: List of ground truth bboxes with same format
        iou_threshold: IoU threshold for positive match

    Returns:
        Dictionary with metrics: {'precision', 'recall', 'f1', 'tp', 'fp', 'fn'}
    """
    # Convert to SAM format for IoU calculation
    pred_boxes = {p['image_id']: [] for p in predictions}
    gt_boxes = {g['image_id']: [] for g in ground_truths}

    for pred in predictions:
        bbox_sam = bbox_coco_to_sam(pred['bbox'])
        pred_boxes[pred['image_id']].append({
            'bbox': bbox_sam,
            'score': pred.get('score', 1.0)
        })

    for gt in ground_truths:
        bbox_sam = bbox_coco_to_sam(gt['bbox'])
        gt_boxes[gt['image_id']].append({'bbox': bbox_sam})

    # Calculate TP, FP, FN
    tp = 0
    fp = 0
    fn = 0

    all_image_ids = set(pred_boxes.keys()) | set(gt_boxes.keys())

    for img_id in all_image_ids:
        preds = pred_boxes.get(img_id, [])
        gts = gt_boxes.get(img_id, [])

        matched_gts = set()

        # Sort predictions by score (highest first)
        preds = sorted(preds, key=lambda x: x['score'], reverse=True)

        for pred in preds:
            best_iou = 0
            best_gt_idx = -1

            for gt_idx, gt in enumerate(gts):
                if gt_idx in matched_gts:
                    continue

                iou = calculate_iou(pred['bbox'], gt['bbox'])
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx

            if best_iou >= iou_threshold:
                tp += 1
                matched_gts.add(best_gt_idx)
            else:
                fp += 1

        # Unmatched ground truths are false negatives
        fn += len(gts) - len(matched_gts)

    # Calculate metrics
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'tp': tp,
        'fp': fp,
        'fn': fn
    }


def visualize_detections(
    image: np.ndarray,
    bboxes: List[List[float]],
    scores: Optional[List[float]] = None,
    labels: Optional[List[str]] = None,
    save_path: Optional[str] = None,
    show: bool = False
) -> None:
    """
    Visualize bounding box detections on an image.

    Args:
        image: Input image (RGB format)
        bboxes: List of bboxes in COCO format [x, y, w, h]
        scores: Optional confidence scores for each bbox
        labels: Optional class labels for each bbox
        save_path: Path to save visualization
        show: Whether to display the plot
    """
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    ax.imshow(image)

    for idx, bbox in enumerate(bboxes):
        x, y, w, h = bbox

        # Draw rectangle
        rect = plt.Rectangle(
            (x, y), w, h,
            fill=False,
            edgecolor='red',
            linewidth=2
        )
        ax.add_patch(rect)

        # Add label with score
        label_text = ""
        if labels and idx < len(labels):
            label_text = labels[idx]
        if scores and idx < len(scores):
            label_text += f" {scores[idx]:.2f}"

        if label_text:
            ax.text(
                x, y - 5,
                label_text,
                color='red',
                fontsize=10,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.7)
            )

    ax.axis('off')
    ax.set_title(f'Detections: {len(bboxes)} boxes')

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')

    if show:
        plt.show()
    else:
        plt.close()


def analyze_bbox_distribution(
    annotations: List[Dict],
    images: List[Dict]
) -> Dict[str, any]:
    """
    Analyze distribution of bbox sizes and counts.

    Args:
        annotations: List of COCO annotations
        images: List of COCO images

    Returns:
        Dictionary with statistics
    """
    bbox_widths = []
    bbox_heights = []
    bbox_areas = []
    annotations_per_image = []

    # Create image ID to dimensions mapping
    img_dims = {img['id']: (img['width'], img['height']) for img in images}

    # Group annotations by image
    img_ann_counts = {}
    for ann in annotations:
        img_id = ann['image_id']
        img_ann_counts[img_id] = img_ann_counts.get(img_id, 0) + 1

        # Get bbox dimensions
        x, y, w, h = ann['bbox']
        img_w, img_h = img_dims[img_id]

        # Normalize to percentage of image
        w_pct = (w / img_w) * 100
        h_pct = (h / img_h) * 100
        area_pct = (w * h) / (img_w * img_h) * 100

        bbox_widths.append(w_pct)
        bbox_heights.append(h_pct)
        bbox_areas.append(area_pct)

    annotations_per_image = list(img_ann_counts.values())

    stats = {
        'total_images': len(images),
        'total_annotations': len(annotations),
        'avg_annotations_per_image': np.mean(annotations_per_image),
        'min_annotations_per_image': np.min(annotations_per_image),
        'max_annotations_per_image': np.max(annotations_per_image),
        'bbox_width_pct': {
            'mean': np.mean(bbox_widths),
            'std': np.std(bbox_widths),
            'min': np.min(bbox_widths),
            'max': np.max(bbox_widths)
        },
        'bbox_height_pct': {
            'mean': np.mean(bbox_heights),
            'std': np.std(bbox_heights),
            'min': np.min(bbox_heights),
            'max': np.max(bbox_heights)
        },
        'bbox_area_pct': {
            'mean': np.mean(bbox_areas),
            'std': np.std(bbox_areas),
            'min': np.min(bbox_areas),
            'max': np.max(bbox_areas)
        }
    }

    return stats


def print_dataset_stats(stats: Dict[str, any]) -> None:
    """
    Pretty print dataset statistics.

    Args:
        stats: Statistics dictionary from analyze_bbox_distribution
    """
    print("\n" + "="*60)
    print("DATASET STATISTICS")
    print("="*60)

    print(f"\nImages: {stats['total_images']}")
    print(f"Annotations: {stats['total_annotations']}")
    print(f"\nAnnotations per image:")
    print(f"  Mean: {stats['avg_annotations_per_image']:.2f}")
    print(f"  Min:  {stats['min_annotations_per_image']}")
    print(f"  Max:  {stats['max_annotations_per_image']}")

    print(f"\nBounding Box Sizes (% of image):")
    print(f"  Width:  {stats['bbox_width_pct']['mean']:.2f}% ± {stats['bbox_width_pct']['std']:.2f}%")
    print(f"          [{stats['bbox_width_pct']['min']:.2f}% - {stats['bbox_width_pct']['max']:.2f}%]")
    print(f"  Height: {stats['bbox_height_pct']['mean']:.2f}% ± {stats['bbox_height_pct']['std']:.2f}%")
    print(f"          [{stats['bbox_height_pct']['min']:.2f}% - {stats['bbox_height_pct']['max']:.2f}%]")
    print(f"  Area:   {stats['bbox_area_pct']['mean']:.2f}% ± {stats['bbox_area_pct']['std']:.2f}%")
    print(f"          [{stats['bbox_area_pct']['min']:.2f}% - {stats['bbox_area_pct']['max']:.2f}%]")

    print("="*60 + "\n")


if __name__ == "__main__":
    # Test the utilities
    print("Testing utility functions...")

    # Test bbox conversions
    coco_bbox = [100, 50, 200, 150]  # x, y, w, h
    img_w, img_h = 640, 480

    yolo_bbox = bbox_coco_to_yolo(coco_bbox, img_w, img_h)
    print(f"\nCOCO bbox: {coco_bbox}")
    print(f"YOLO bbox: {yolo_bbox}")

    sam_bbox = bbox_coco_to_sam(coco_bbox)
    print(f"SAM bbox:  {sam_bbox}")

    # Test IoU
    box1 = [100, 100, 300, 300]
    box2 = [150, 150, 350, 350]
    iou = calculate_iou(box1, box2)
    print(f"\nIoU between {box1} and {box2}: {iou:.3f}")

    print("\nUtilities loaded successfully!")

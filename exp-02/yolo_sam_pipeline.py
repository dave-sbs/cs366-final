"""
YOLO→SAM Pipeline: Detection-Guided Segmentation

This script implements Phase 1.2 of the detection-guided prompting approach:
1. Run YOLO11n detector to find diseased regions (bboxes)
2. Use YOLO bboxes as prompts to SAM for segmentation
3. Compare against AMG baseline from exp-01

Goal: Solve over-segmentation problem by guiding SAM with detection priors

Usage:
    python yolo_sam_pipeline.py --num-images 10
    python yolo_sam_pipeline.py --num-images 25 --split test  # Full test set
"""

import os
import cv2
import numpy as np
from ultralytics import YOLO, SAM
import matplotlib.pyplot as plt
from pathlib import Path
import json
import pickle
import argparse


# Configuration
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "plantsegv3"
YOLO_MODEL_PATH = PROJECT_ROOT / "exp-02" / "runs" / "detect" / "potato_early_blight_v1" / "weights" / "best.pt"
SAM_MODEL = "sam2.1_s.pt"  # Same as exp-01 baseline for fair comparison
OUTPUT_DIR = PROJECT_ROOT / "results" / "exp-02" / "yolo_sam_pipeline"

# YOLO inference parameters (optimized from Phase 1.1)
YOLO_CONF = 0.75
YOLO_IOU = 0.3
YOLO_MAX_DET = 50


def run_yolo_sam_pipeline(
    image_path: Path,
    yolo_model: YOLO,
    sam_model: SAM,
    verbose: bool = False
) -> dict:
    """
    Run YOLO→SAM pipeline on a single image.

    Args:
        image_path: Path to input image
        yolo_model: Loaded YOLO detection model
        sam_model: Loaded SAM segmentation model
        verbose: Print detailed info

    Returns:
        Dictionary with detection and segmentation results
    """
    # Step 1: Run YOLO detection
    yolo_results = yolo_model.predict(
        source=str(image_path),
        conf=YOLO_CONF,
        iou=YOLO_IOU,
        max_det=YOLO_MAX_DET,
        verbose=False
    )[0]

    # Extract YOLO boxes and confidences
    yolo_boxes = []
    yolo_confs = []

    if yolo_results.boxes is not None and len(yolo_results.boxes) > 0:
        boxes_xyxy = yolo_results.boxes.xyxy.cpu().numpy()  # [x1, y1, x2, y2]
        confidences = yolo_results.boxes.conf.cpu().numpy()

        yolo_boxes = boxes_xyxy.tolist()
        yolo_confs = confidences.tolist()

    if verbose:
        print(f"  YOLO detections: {len(yolo_boxes)} boxes")
        if len(yolo_boxes) > 0:
            print(f"    Confidence range: [{min(yolo_confs):.3f}, {max(yolo_confs):.3f}]")

    # Step 2: Prompt SAM with YOLO boxes
    sam_masks_list = []

    if len(yolo_boxes) == 0:
        # No detections - empty result
        if verbose:
            print(f"  SAM prompting: Skipped (no YOLO detections)")
        sam_results = None
    else:
        # Prompt SAM with each box individually
        if verbose:
            print(f"  SAM prompting: {len(yolo_boxes)} boxes")

        # SAM expects bboxes in format [[x1, y1, x2, y2], [x1, y1, x2, y2], ...]
        # We can pass all boxes at once
        sam_results = sam_model(
            source=str(image_path),
            bboxes=yolo_boxes,  # Pass all boxes at once
            verbose=False
        )[0]

        # Extract SAM masks
        if sam_results.masks is not None:
            sam_masks_list = sam_results.masks.data.cpu().numpy()
            if verbose:
                print(f"  SAM masks generated: {len(sam_masks_list)}")
        else:
            if verbose:
                print(f"  SAM masks generated: 0 (failed to segment)")
            sam_results = None

    # Package results
    result_data = {
        'yolo_boxes': yolo_boxes,           # List of [x1, y1, x2, y2]
        'yolo_confidences': yolo_confs,     # List of confidence scores
        'sam_results': sam_results,          # Full SAM results object (for compatibility)
        'sam_masks': sam_masks_list,        # NumPy array of masks
        'num_detections': len(yolo_boxes),
        'num_masks': len(sam_masks_list) if isinstance(sam_masks_list, np.ndarray) else 0
    }

    return result_data


def visualize_pipeline_results(
    image_rgb: np.ndarray,
    gt_mask: np.ndarray,
    result_data: dict,
    image_name: str,
    save_path: Path
):
    """
    Visualize YOLO→SAM pipeline results.

    Args:
        image_rgb: Original image
        gt_mask: Ground truth mask
        result_data: Pipeline results from run_yolo_sam_pipeline()
        image_name: Image filename
        save_path: Path to save visualization
    """
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    # 1. Original image
    axes[0].imshow(image_rgb)
    axes[0].set_title(f'Original\n{image_name}', fontsize=10)
    axes[0].axis('off')

    # 2. Ground truth
    axes[1].imshow(image_rgb)
    axes[1].imshow(gt_mask, alpha=0.5, cmap='jet')
    axes[1].set_title('Ground Truth', fontsize=10)
    axes[1].axis('off')

    # 3. YOLO detections
    axes[2].imshow(image_rgb)
    yolo_boxes = result_data['yolo_boxes']
    yolo_confs = result_data['yolo_confidences']

    for box, conf in zip(yolo_boxes, yolo_confs):
        x1, y1, x2, y2 = box
        # Draw bbox
        rect = plt.Rectangle(
            (x1, y1), x2 - x1, y2 - y1,
            fill=False,
            edgecolor='lime',
            linewidth=2
        )
        axes[2].add_patch(rect)

        # Add confidence label
        axes[2].text(
            x1, y1 - 5,
            f'{conf:.2f}',
            color='lime',
            fontsize=8,
            bbox=dict(boxstyle='round', facecolor='black', alpha=0.6)
        )

    axes[2].set_title(f'YOLO Detections\n{result_data["num_detections"]} boxes', fontsize=10)
    axes[2].axis('off')

    # 4. SAM masks (from YOLO prompts)
    axes[3].imshow(image_rgb)
    sam_masks = result_data['sam_masks']

    if len(sam_masks) > 0:
        # Combine all SAM masks
        combined_mask = np.any(sam_masks, axis=0).astype(np.uint8)
        axes[3].imshow(combined_mask, alpha=0.5, cmap='jet')

        # Optionally overlay YOLO boxes to show guidance
        for box in yolo_boxes:
            x1, y1, x2, y2 = box
            rect = plt.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                fill=False,
                edgecolor='lime',
                linewidth=1,
                linestyle='--',
                alpha=0.5
            )
            axes[3].add_patch(rect)

        axes[3].set_title(f'SAM Masks (YOLO-guided)\n{result_data["num_masks"]} masks', fontsize=10)
    else:
        axes[3].set_title('SAM Masks (YOLO-guided)\nNo masks', fontsize=10)

    axes[3].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def main():
    """Main pipeline execution."""
    parser = argparse.ArgumentParser(
        description="YOLO→SAM Pipeline: Detection-guided segmentation"
    )

    parser.add_argument(
        '--split', type=str, default='test', choices=['train', 'val', 'test'],
        help='Data split to process (default: test)'
    )
    parser.add_argument(
        '--num-images', type=int, default=10,
        help='Number of images to process (default: 10)'
    )
    parser.add_argument(
        '--disease', type=str, default='potato_early_blight',
        help='Disease class to process (default: potato_early_blight)'
    )
    parser.add_argument(
        '--verbose', action='store_true',
        help='Print detailed progress information'
    )

    args = parser.parse_args()

    print("\n" + "="*70)
    print("YOLO→SAM Pipeline: Detection-Guided Segmentation (Phase 1.2)")
    print("="*70)
    print(f"\nConfiguration:")
    print(f"  Split: {args.split}")
    print(f"  Disease class: {args.disease}")
    print(f"  Number of images: {args.num_images}")
    print(f"  YOLO confidence: {YOLO_CONF}")
    print(f"  YOLO NMS IoU: {YOLO_IOU}")
    print(f"  YOLO max detections: {YOLO_MAX_DET}")

    # Create output directories
    output_dir = OUTPUT_DIR / args.disease
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "visualizations").mkdir(exist_ok=True)
    (output_dir / "raw_outputs").mkdir(exist_ok=True)

    # Load models
    print(f"\nLoading models...")
    print(f"  YOLO: {YOLO_MODEL_PATH}")

    if not YOLO_MODEL_PATH.exists():
        print(f"\nERROR: YOLO model not found at {YOLO_MODEL_PATH}")
        print("Run Phase 1.1 first to train the YOLO model")
        return

    yolo_model = YOLO(str(YOLO_MODEL_PATH))
    print(f"  SAM: {SAM_MODEL}")
    sam_model = SAM(SAM_MODEL)

    # Get images
    image_dir = DATA_DIR / "images" / args.split
    annotation_dir = DATA_DIR / "annotations" / args.split

    all_images = sorted([
        f for f in os.listdir(image_dir)
        if f.startswith(args.disease) and f.endswith('.jpg')
    ])[:args.num_images]

    print(f"\nFound {len(all_images)} {args.disease} images in {args.split} split")
    print(f"Processing first {args.num_images} images...")
    print("="*70)

    # Process each image
    all_results = []

    for idx, image_name in enumerate(all_images):
        print(f"\n[{idx+1}/{len(all_images)}] Processing: {image_name}")

        # Load image and ground truth
        image_path = image_dir / image_name
        annotation_path = annotation_dir / image_name.replace('.jpg', '.png')

        image = cv2.imread(str(image_path))
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        gt_mask = cv2.imread(str(annotation_path), cv2.IMREAD_GRAYSCALE)

        # Run YOLO→SAM pipeline
        result_data = run_yolo_sam_pipeline(
            image_path,
            yolo_model,
            sam_model,
            verbose=args.verbose
        )

        # Add metadata
        result_data.update({
            'image_name': image_name,
            'image_shape': image_rgb.shape,
            'gt_mask_shape': gt_mask.shape,
        })

        # Save raw result as pickle
        pickle_path = output_dir / "raw_outputs" / image_name.replace('.jpg', '.pkl')
        with open(pickle_path, 'wb') as f:
            pickle.dump(result_data, f)

        # Create visualization
        viz_path = output_dir / "visualizations" / image_name
        visualize_pipeline_results(
            image_rgb,
            gt_mask,
            result_data,
            image_name,
            viz_path
        )

        all_results.append(result_data)

        if not args.verbose:
            print(f"  YOLO: {result_data['num_detections']} detections → SAM: {result_data['num_masks']} masks")

    # Summary statistics
    print("\n" + "="*70)
    print("PIPELINE SUMMARY")
    print("="*70)

    total_detections = sum(r['num_detections'] for r in all_results)
    total_masks = sum(r['num_masks'] for r in all_results)
    avg_detections = total_detections / len(all_results)
    avg_masks = total_masks / len(all_results)

    print(f"\nProcessed {len(all_results)} images")
    print(f"  Total YOLO detections: {total_detections}")
    print(f"  Total SAM masks: {total_masks}")
    print(f"  Avg detections/image: {avg_detections:.1f}")
    print(f"  Avg masks/image: {avg_masks:.1f}")

    images_with_detections = sum(1 for r in all_results if r['num_detections'] > 0)
    images_with_masks = sum(1 for r in all_results if r['num_masks'] > 0)

    print(f"\nCoverage:")
    print(f"  Images with YOLO detections: {images_with_detections}/{len(all_results)} ({images_with_detections/len(all_results)*100:.1f}%)")
    print(f"  Images with SAM masks: {images_with_masks}/{len(all_results)} ({images_with_masks/len(all_results)*100:.1f}%)")

    print(f"\nResults saved to: {output_dir}")
    print(f"  Raw outputs: {output_dir / 'raw_outputs'}")
    print(f"  Visualizations: {output_dir / 'visualizations'}")

    print("\n" + "="*70)
    print("Next step: Run evaluate_yolo_sam.py to calculate metrics and compare with baseline")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()

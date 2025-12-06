"""
Train YOLO11 object detector for potato_early_blight disease detection.

This script trains a YOLO11n (nano) model to detect diseased regions on potato leaves.
The goal is to provide bounding box prompts to SAM for improved segmentation.

Usage:
    python train_yolo.py [--epochs EPOCHS] [--batch BATCH] [--imgsz IMGSZ]

Requirements:
    - YOLO dataset created by coco_to_yolo.py
    - GPU recommended for training (supports CUDA and Apple Silicon MPS)
"""

import argparse
import os
from pathlib import Path
import yaml
import torch
from ultralytics import YOLO


# Configuration
PROJECT_ROOT = Path(__file__).parent.parent
YOLO_DATA_DIR = PROJECT_ROOT / "exp-02" / "yolo_data"
DATA_YAML = YOLO_DATA_DIR / "data.yaml"
OUTPUT_DIR = PROJECT_ROOT / "exp-02" / "runs" / "detect"


def get_default_device():
    """
    Auto-detect best available device for training.

    Returns:
        str: Device string ('0' for CUDA, 'mps' for Apple Silicon, 'cpu' otherwise)
    """
    if torch.cuda.is_available():
        return '0'  # NVIDIA GPU
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return 'mps'  # Apple Silicon GPU
    else:
        return 'cpu'  # CPU fallback


def verify_dataset():
    """Verify YOLO dataset exists and is properly formatted."""
    print("\n" + "="*60)
    print("Verifying YOLO Dataset")
    print("="*60)

    if not DATA_YAML.exists():
        raise FileNotFoundError(
            f"data.yaml not found at {DATA_YAML}\n"
            "Run coco_to_yolo.py first to create the dataset."
        )

    # Load data.yaml
    with open(DATA_YAML, 'r') as f:
        data_config = yaml.safe_load(f)

    print(f"\nDataset configuration:")
    print(f"  Path: {data_config['path']}")
    print(f"  Classes: {data_config['nc']}")
    print(f"  Names: {data_config['names']}")

    # Check metadata if available
    if 'metadata' in data_config:
        meta = data_config['metadata']
        print(f"\nDataset statistics:")
        print(f"  Train images: {meta.get('train_images', 'N/A')}")
        print(f"  Val images: {meta.get('val_images', 'N/A')}")
        print(f"  Test images: {meta.get('test_images', 'N/A')}")
        print(f"  Train annotations: {meta.get('train_annotations', 'N/A')}")
        print(f"  Val annotations: {meta.get('val_annotations', 'N/A')}")
        print(f"  Test annotations: {meta.get('test_annotations', 'N/A')}")

    # Verify directories exist
    splits_to_check = ['train', 'val']
    for split in splits_to_check:
        img_dir = Path(data_config['path']) / data_config[split]
        label_dir = img_dir.parent / 'labels'

        if not img_dir.exists():
            raise FileNotFoundError(f"{split} images directory not found: {img_dir}")
        if not label_dir.exists():
            raise FileNotFoundError(f"{split} labels directory not found: {label_dir}")

        # Count files
        num_images = len(list(img_dir.glob('*.jpg'))) + len(list(img_dir.glob('*.png')))
        num_labels = len(list(label_dir.glob('*.txt')))

        print(f"\n{split.capitalize()}:")
        print(f"  Images: {num_images}")
        print(f"  Labels: {num_labels}")

        if num_images == 0:
            raise ValueError(f"No images found in {split} split!")
        if num_labels == 0:
            raise ValueError(f"No labels found in {split} split!")
        if num_images != num_labels:
            print(f"  WARNING: Image count ({num_images}) != Label count ({num_labels})")

    print("\n" + "="*60)
    print("Dataset verification PASSED")
    print("="*60 + "\n")

    return data_config


def train_yolo(
    model_size: str = 'yolo11m.pt',
    epochs: int = 100,
    imgsz: int = 640,
    batch: int = 16,
    patience: int = 20,
    device: str = None,
    name: str = 'potato_early_blight_v1'
):
    """
    Train YOLO11 model.

    Args:
        model_size: Pre-trained model to start from (yolo11n.pt, yolo11s.pt, etc.)
        epochs: Maximum number of training epochs
        imgsz: Input image size
        batch: Batch size (adjust based on GPU memory)
        patience: Early stopping patience (epochs without improvement)
        device: Device to train on ('0' for CUDA, 'mps' for Apple Silicon, 'cpu' for CPU, None for auto-detect)
        name: Experiment name
    """
    # Auto-detect device if not specified
    if device is None:
        device = get_default_device()
    print("\n" + "="*60)
    print("Training YOLO11 for Potato Early Blight Detection")
    print("="*60)

    # Load pre-trained model
    print(f"\nLoading pre-trained model: {model_size}")
    model = YOLO(model_size)

    # Print model info
    print(f"Model architecture: {model_size.replace('.pt', '')}")

    # Print device info with detailed description
    if device == 'mps':
        print(f"Training device: Apple Silicon GPU (MPS)")
    elif device == 'cpu':
        print(f"Training device: CPU")
    elif device.isdigit():
        print(f"Training device: CUDA GPU {device}")
    else:
        print(f"Training device: {device}")

    # Training configuration
    print(f"\nTraining configuration:")
    print(f"  Epochs: {epochs}")
    print(f"  Image size: {imgsz}")
    print(f"  Batch size: {batch}")
    print(f"  Early stopping patience: {patience}")
    print(f"  Experiment name: {name}")

    # Start training
    print("\n" + "="*60)
    print("Starting training...")
    print("="*60 + "\n")

    results = model.train(
        data=str(DATA_YAML),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        patience=patience,
        save=True,
        project=str(OUTPUT_DIR),
        name=name,

        # Optimization
        optimizer='AdamW',
        lr0=0.01,           # Initial learning rate
        lrf=0.01,           # Final learning rate (lr0 * lrf)
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,

        # Augmentation
        hsv_h=0.015,        # HSV-Hue augmentation (fraction)
        hsv_s=0.7,          # HSV-Saturation augmentation (fraction)
        hsv_v=0.4,          # HSV-Value augmentation (fraction)
        degrees=0.0,        # Image rotation (+/- degrees)
        translate=0.1,      # Image translation (+/- fraction)
        scale=0.5,          # Image scale (+/- gain)
        shear=0.0,          # Image shear (+/- degrees)
        perspective=0.0,    # Image perspective (+/- fraction)
        flipud=0.0,         # Vertical flip probability
        fliplr=0.5,         # Horizontal flip probability
        mosaic=1.0,         # Mosaic augmentation probability
        mixup=0.0,          # Mixup augmentation probability
        copy_paste=0.0,     # Copy-paste augmentation probability

        # Validation
        val=True,
        plots=True,
        save_period=-1,     # Save checkpoint every N epochs (-1 = only best/last)

        # Hardware
        device=device,
        workers=8,          # Dataloader workers
        exist_ok=True,      # Overwrite existing experiment

        # Other
        verbose=True,
        seed=42,            # Random seed for reproducibility
    )

    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)

    # Print results summary
    output_path = OUTPUT_DIR / name
    print(f"\nResults saved to: {output_path}")
    print(f"\nBest model weights: {output_path / 'weights' / 'best.pt'}")
    print(f"Last model weights: {output_path / 'weights' / 'last.pt'}")
    print(f"Training metrics: {output_path / 'results.csv'}")
    print(f"Confusion matrix: {output_path / 'confusion_matrix.png'}")
    print(f"Training curves: {output_path / 'results.png'}")

    # Print final metrics if available
    if hasattr(results, 'results_dict'):
        metrics = results.results_dict
        print(f"\nFinal validation metrics:")
        print(f"  mAP@0.5: {metrics.get('metrics/mAP50(B)', 'N/A'):.4f}")
        print(f"  mAP@0.5:0.95: {metrics.get('metrics/mAP50-95(B)', 'N/A'):.4f}")
        print(f"  Precision: {metrics.get('metrics/precision(B)', 'N/A'):.4f}")
        print(f"  Recall: {metrics.get('metrics/recall(B)', 'N/A'):.4f}")

    print("\n" + "="*60)
    print("Next step: Run evaluate_yolo.py to evaluate the model")
    print("="*60 + "\n")

    return results


def main():
    """Main training pipeline with command-line arguments."""
    # Auto-detect best available device
    default_device = get_default_device()

    parser = argparse.ArgumentParser(
        description="Train YOLO11 for potato early blight detection"
    )

    parser.add_argument(
        '--model', type=str, default='yolo11s.pt',
        help='Pre-trained model size (yolo11n.pt, yolo11s.pt, yolo11m.pt, etc.)'
    )
    parser.add_argument(
        '--epochs', type=int, default=100,
        help='Number of training epochs (default: 100)'
    )
    parser.add_argument(
        '--batch', type=int, default=16,
        help='Batch size (default: 16, reduce if out of memory)'
    )
    parser.add_argument(
        '--imgsz', type=int, default=640,
        help='Input image size (default: 640)'
    )
    parser.add_argument(
        '--patience', type=int, default=20,
        help='Early stopping patience in epochs (default: 20)'
    )
    parser.add_argument(
        '--device', type=str, default=default_device,
        help=f'Training device: 0 for CUDA GPU, mps for Apple Silicon, cpu for CPU (auto-detected: {default_device})'
    )
    parser.add_argument(
        '--name', type=str, default='potato_early_blight_v1',
        help='Experiment name (default: potato_early_blight_v1)'
    )

    args = parser.parse_args()

    # Verify dataset before training
    verify_dataset()

    # Train model
    train_yolo(
        model_size=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        device=args.device,
        name=args.name
    )


if __name__ == "__main__":
    main()

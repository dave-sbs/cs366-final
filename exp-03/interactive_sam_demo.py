"""
Interactive SAM Segmentation Demo

An interactive matplotlib-based demo for SAM segmentation on potato early blight images.
Users can click points (left=foreground, right=background) or draw bounding boxes,
then trigger SAM segmentation and view results alongside ground truth.

Controls:
    Left-click:  Add foreground point (green)
    Right-click: Add background point (red)
    Click+drag:  Draw bounding box (purple)
    's' key:     Run SAM segmentation
    'r' key:     Reset/clear all prompts
    'q' key:     Quit

Usage:
    python interactive_sam_demo.py
    python interactive_sam_demo.py --image potato_early_blight_42.jpg
    python interactive_sam_demo.py --split val
"""

import argparse
import os
import sys
from pathlib import Path
from typing import List, Tuple, Optional

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.backend_bases import MouseButton

# Add parent directory for imports
sys.path.append(str(Path(__file__).parent.parent / "exp-02"))

from ultralytics import SAM


# =============================================================================
# Configuration
# =============================================================================

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "plantsegv3"
SAM_MODEL_PATH = PROJECT_ROOT / "exp-02" / "sam2.1_s.pt"

# Default image for the demo
DEFAULT_IMAGE = "potato_early_blight_google_0215.jpg"
DEFAULT_SPLIT = "train"


# =============================================================================
# Interactive Demo Class
# =============================================================================

class InteractiveSAMDemo:
    """Interactive SAM segmentation demo with matplotlib."""

    def __init__(
        self,
        image_path: Path,
        annotation_path: Path,
        sam_model: SAM,
        save_path: Path
    ):
        """
        Initialize the interactive demo.

        Args:
            image_path: Path to input image
            annotation_path: Path to ground truth mask
            sam_model: Loaded SAM model
        """
        self.image_path = image_path
        self.annotation_path = annotation_path
        self.sam_model = sam_model
        self.save_path = save_path

        # Load image and ground truth
        self.image = cv2.imread(str(image_path))
        self.image_rgb = cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB)
        self.gt_mask = cv2.imread(str(annotation_path), cv2.IMREAD_GRAYSCALE)

        # Prompt storage
        self.foreground_points: List[Tuple[float, float]] = []
        self.background_points: List[Tuple[float, float]] = []
        self.boxes: List[List[float]] = []  # [[x1, y1, x2, y2], ...]

        # Box drawing state
        self.box_start: Optional[Tuple[float, float]] = None
        self.current_box_rect: Optional[patches.Rectangle] = None
        self.is_drawing_box = False

        # SAM results
        self.sam_masks: Optional[np.ndarray] = None
        self.combined_mask: Optional[np.ndarray] = None

        # Matplotlib objects
        self.fig: Optional[plt.Figure] = None
        self.ax: Optional[plt.Axes] = None
        self.point_artists: List = []
        self.box_artists: List = []

    def calculate_iou(self, pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
        """
        Calculate IoU between predicted mask and ground truth.

        Args:
            pred_mask: Binary predicted mask
            gt_mask: Binary ground truth mask

        Returns:
            IoU value between 0 and 1
        """
        pred_binary = (pred_mask > 0).astype(np.uint8)
        gt_binary = (gt_mask > 0).astype(np.uint8)

        intersection = np.logical_and(pred_binary, gt_binary).sum()
        union = np.logical_or(pred_binary, gt_binary).sum()

        return intersection / union if union > 0 else 0.0

    def run_sam_segmentation(self) -> bool:
        """
        Run SAM segmentation with current prompts.

        Returns:
            True if segmentation was successful, False otherwise
        """
        # Check if we have any prompts
        has_points = len(self.foreground_points) > 0 or len(self.background_points) > 0
        has_boxes = len(self.boxes) > 0

        if not has_points and not has_boxes:
            print("No prompts provided. Add points or boxes first.")
            return False

        print("\nRunning SAM segmentation...")

        # Prepare prompts
        prompt_kwargs = {}

        # Add points if available
        if has_points:
            all_points = self.foreground_points + self.background_points
            point_labels = [1] * len(self.foreground_points) + [0] * len(self.background_points)

            prompt_kwargs['points'] = all_points
            prompt_kwargs['labels'] = point_labels
            print(f"  Points: {len(self.foreground_points)} foreground, {len(self.background_points)} background")

        # Add boxes if available
        if has_boxes:
            prompt_kwargs['bboxes'] = self.boxes
            print(f"  Boxes: {len(self.boxes)}")

        # Run SAM
        try:
            results = self.sam_model(
                source=str(self.image_path),
                **prompt_kwargs,
                verbose=False
            )[0]

            if results.masks is not None:
                self.sam_masks = results.masks.data.cpu().numpy()
                # Combine all masks
                self.combined_mask = np.any(self.sam_masks, axis=0).astype(np.uint8)
                print(f"  Generated {len(self.sam_masks)} mask(s)")

                # Calculate IoU
                iou = self.calculate_iou(self.combined_mask, self.gt_mask)
                print(f"  IoU with ground truth: {iou:.4f}")
                return True
            else:
                print("  No masks generated")
                return False

        except Exception as e:
            print(f"  Error running SAM: {e}")
            return False

    def reset_prompts(self):
        """Clear all prompts and results."""
        self.foreground_points = []
        self.background_points = []
        self.boxes = []
        self.sam_masks = None
        self.combined_mask = None
        self.box_start = None
        self.is_drawing_box = False

        # Clear visual elements
        for artist in self.point_artists + self.box_artists:
            artist.remove()
        self.point_artists = []
        self.box_artists = []

        if self.current_box_rect is not None:
            self.current_box_rect.remove()
            self.current_box_rect = None

        print("Prompts cleared.")
        self.fig.canvas.draw_idle()

    def show_results(self):
        """Display the 3-panel comparison visualization and save the figure."""
        if self.combined_mask is None:
            print("No SAM results to display. Press 's' to run segmentation first.")
            return

        # Calculate IoU
        iou = self.calculate_iou(self.combined_mask, self.gt_mask)

        # Create results figure
        fig_results, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig_results.suptitle(
            f"SAM Segmentation Results - {self.image_path.name}",
            fontsize=14,
            fontweight='bold'
        )

        # Panel 1: Ground Truth
        axes[0].imshow(self.image_rgb)
        axes[0].imshow(self.gt_mask, alpha=0.5, cmap='Greens')
        axes[0].set_title('Ground Truth Mask', fontsize=12, fontweight='bold')
        axes[0].axis('off')

        # Panel 2: User Prompts
        axes[1].imshow(self.image_rgb)

        # Draw boxes
        for box in self.boxes:
            x1, y1, x2, y2 = box
            rect = patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=3,
                edgecolor='purple',
                facecolor='none',
                linestyle='-'
            )
            axes[1].add_patch(rect)

        # Draw foreground points
        if self.foreground_points:
            fg_x = [p[0] for p in self.foreground_points]
            fg_y = [p[1] for p in self.foreground_points]
            axes[1].scatter(fg_x, fg_y, c='lime', s=150, marker='o',
                           edgecolors='white', linewidths=2, zorder=5)

        # Draw background points
        if self.background_points:
            bg_x = [p[0] for p in self.background_points]
            bg_y = [p[1] for p in self.background_points]
            axes[1].scatter(bg_x, bg_y, c='red', s=150, marker='x',
                           linewidths=3, zorder=5)

        prompt_info = []
        if self.foreground_points:
            prompt_info.append(f"{len(self.foreground_points)} FG points")
        if self.background_points:
            prompt_info.append(f"{len(self.background_points)} BG points")
        if self.boxes:
            prompt_info.append(f"{len(self.boxes)} boxes")

        axes[1].set_title(f'User Prompts\n({", ".join(prompt_info)})',
                          fontsize=12, fontweight='bold')
        axes[1].axis('off')

        # Panel 3: SAM Prediction
        axes[2].imshow(self.image_rgb)
        axes[2].imshow(self.combined_mask, alpha=0.5, cmap='Blues')
        axes[2].set_title(f'SAM Prediction\nIoU = {iou:.4f}',
                          fontsize=12, fontweight='bold')
        axes[2].axis('off')

        plt.tight_layout()

        save_dir = self.save_path / self.image_path.parent.name
        save_dir.mkdir(parents=True, exist_ok=True)
        save_file = save_dir / f"{self.image_path.stem}_result.png"
        fig_results.savefig(save_file, dpi=150, bbox_inches='tight')
        print(f"Results saved to: {save_file}")

        plt.show()

    def on_click(self, event):
        """Handle mouse click events."""
        if event.inaxes != self.ax:
            return

        x, y = event.xdata, event.ydata

        if event.button == MouseButton.LEFT:
            if not self.is_drawing_box:
                # Start drawing a box
                self.is_drawing_box = True
                self.box_start = (x, y)

                # Create temporary rectangle
                self.current_box_rect = patches.Rectangle(
                    (x, y), 0, 0,
                    linewidth=2,
                    edgecolor='purple',
                    facecolor='purple', 
                    alpha=0.4,
                    linestyle='--'
                )
                self.ax.add_patch(self.current_box_rect)

        elif event.button == MouseButton.RIGHT:
            # Add background point
            self.background_points.append((x, y))
            scatter = self.ax.scatter(
                x, y, c='red', s=100, marker='x',
                linewidths=2, zorder=5
            )
            self.point_artists.append(scatter)
            print(f"Background point added at ({x:.1f}, {y:.1f})")

        self.fig.canvas.draw_idle()

    def on_motion(self, event):
        """Handle mouse motion for box drawing."""
        if not self.is_drawing_box or event.inaxes != self.ax:
            return

        if self.box_start is None or self.current_box_rect is None:
            return

        x, y = event.xdata, event.ydata
        x0, y0 = self.box_start

        # Update rectangle
        width = x - x0
        height = y - y0

        self.current_box_rect.set_width(width)
        self.current_box_rect.set_height(height)

        self.fig.canvas.draw_idle()

    def on_release(self, event):
        """Handle mouse release for box completion or point addition."""
        if event.inaxes != self.ax:
            return

        x, y = event.xdata, event.ydata

        if event.button == MouseButton.LEFT:
            if self.is_drawing_box and self.box_start is not None:
                x0, y0 = self.box_start

                # Check if it's a click (small movement) or a drag (box)
                threshold = 5  # pixels
                if abs(x - x0) < threshold and abs(y - y0) < threshold:
                    # It's a click - add foreground point
                    self.foreground_points.append((x, y))
                    scatter = self.ax.scatter(
                        x, y, c='lime', s=100, marker='o',
                        edgecolors='white', linewidths=1.5, zorder=5
                    )
                    self.point_artists.append(scatter)
                    print(f"Foreground point added at ({x:.1f}, {y:.1f})")

                    # Remove the temporary box
                    if self.current_box_rect is not None:
                        self.current_box_rect.remove()
                        self.current_box_rect = None
                else:
                    # It's a box
                    x1, y1 = min(x0, x), min(y0, y)
                    x2, y2 = max(x0, x), max(y0, y)
                    self.boxes.append([x1, y1, x2, y2])

                    # Make the rectangle permanent
                    if self.current_box_rect is not None:
                        self.current_box_rect.set_linestyle('-')
                        self.current_box_rect.set_xy((x1, y1))
                        self.current_box_rect.set_width(x2 - x1)
                        self.current_box_rect.set_height(y2 - y1)
                        self.box_artists.append(self.current_box_rect)
                        self.current_box_rect = None

                    print(f"Box added: ({x1:.1f}, {y1:.1f}) to ({x2:.1f}, {y2:.1f})")

                self.is_drawing_box = False
                self.box_start = None

        self.fig.canvas.draw_idle()

    def on_key(self, event):
        """Handle keyboard events."""
        if event.key == 's':
            # Run SAM segmentation
            if self.run_sam_segmentation():
                self.show_results()

        elif event.key == 'r':
            # Reset prompts
            self.reset_prompts()

        elif event.key == 'q':
            # Quit
            print("\nExiting demo...")
            plt.close('all')

    def run(self):
        """Run the interactive demo."""
        # Create figure
        self.fig, self.ax = plt.subplots(1, 1, figsize=(12, 9))
        self.ax.imshow(self.image_rgb)
        self.ax.set_title(
            f"{self.image_path.name}\n"
            "Left-click=FG point | Right-click=BG point | Drag=Box | 's'=Segment | 'r'=Reset | 'q'=Quit",
            fontsize=11
        )
        self.ax.axis('off')

        # Connect event handlers
        self.fig.canvas.mpl_connect('button_press_event', self.on_click)
        self.fig.canvas.mpl_connect('motion_notify_event', self.on_motion)
        self.fig.canvas.mpl_connect('button_release_event', self.on_release)
        self.fig.canvas.mpl_connect('key_press_event', self.on_key)

        plt.tight_layout()
        plt.show()


# =============================================================================
# Main
# =============================================================================

def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Interactive SAM Segmentation Demo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Controls:
    Left-click:       Add foreground point (green)
    Right-click:      Add background point (red)
    Left-click+drag:  Draw bounding box (purple)
    's' key:          Run SAM segmentation
    'r' key:          Reset/clear all prompts
    'q' key:          Quit
        """
    )

    parser.add_argument(
        '--image', type=str, default=DEFAULT_IMAGE,
        help=f'Image filename (default: {DEFAULT_IMAGE})'
    )
    parser.add_argument(
        '--split', type=str, default=DEFAULT_SPLIT,
        choices=['train', 'val', 'test'],
        help=f'Data split to use (default: {DEFAULT_SPLIT})'
    )
    parser.add_argument(
        '--sam-model', type=str, default=str(SAM_MODEL_PATH),
        help=f'Path to SAM model (default: {SAM_MODEL_PATH})'
    )

    args = parser.parse_args()

    # Construct paths
    image_path = DATA_DIR / "images" / args.split / args.image
    annotation_path = DATA_DIR / "annotations" / args.split / args.image.replace('.jpg', '.png')
    save_path = PROJECT_ROOT / "exp-03" / "results" / "interactive_sam_demo"

    # Validate paths
    if not image_path.exists():
        print(f"ERROR: Image not found: {image_path}")
        print(f"\nAvailable potato_early_blight images in {args.split}:")
        image_dir = DATA_DIR / "images" / args.split
        available = sorted([f.name for f in image_dir.glob("potato_early_blight_*.jpg")])[:10]
        for img in available:
            print(f"  {img}")
        if len(available) < 10:
            print("  ...")
        return

    if not annotation_path.exists():
        print(f"ERROR: Annotation not found: {annotation_path}")
        return

    # Load SAM model
    sam_model_path = Path(args.sam_model)
    if not sam_model_path.exists():
        # Try alternative location
        alt_path = PROJECT_ROOT / "exp-01" / "sam2.1_s.pt"
        if alt_path.exists():
            sam_model_path = alt_path
        else:
            print(f"ERROR: SAM model not found at {sam_model_path}")
            print(f"Please download sam2.1_s.pt or specify path with --sam-model")
            return

    print(f"Loading SAM model from: {sam_model_path}")
    sam_model = SAM(str(sam_model_path))

    # Create and run demo
    demo = InteractiveSAMDemo(
        image_path=image_path,
        annotation_path=annotation_path,
        sam_model=sam_model,
        save_path=save_path
    )
    demo.run()


if __name__ == "__main__":
    main()


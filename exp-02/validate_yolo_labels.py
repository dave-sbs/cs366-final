"""
Validate YOLO label files to detect corrupted or invalid bounding boxes.

This script performs comprehensive validation to catch data issues that cause training crashes:
- Coordinate range validation (must be [0, 1])
- Positive dimensions check (width, height > 0)
- NaN/Inf detection
- Format validation
- Sanity checks on bbox boundaries

Usage:
    python validate_yolo_labels.py --split train
    python validate_yolo_labels.py --split val --verbose
    python validate_yolo_labels.py --all
"""

import argparse
import math
from pathlib import Path
from typing import List, Tuple, Dict
from collections import defaultdict


# Configuration
PROJECT_ROOT = Path(__file__).parent.parent
YOLO_DATA_DIR = PROJECT_ROOT / "exp-02" / "yolo_data"

# Tolerance for floating-point errors from file I/O precision
# Labels written with .6f can have rounding errors when read back
EPSILON = 1e-5


class ValidationError:
    """Container for validation errors."""
    def __init__(self, file_path, line_num, error_type, message, values=None):
        self.file_path = file_path
        self.line_num = line_num
        self.error_type = error_type
        self.message = message
        self.values = values

    def __str__(self):
        return f"{self.file_path.name}:{self.line_num} [{self.error_type}] {self.message}"


def validate_label_line(line: str, line_num: int) -> Tuple[bool, str, List[float]]:
    """
    Validate a single line from YOLO label file.

    Args:
        line: Label line to validate
        line_num: Line number for error reporting

    Returns:
        (is_valid, error_message, values)
    """
    parts = line.strip().split()

    # Check format: must have exactly 5 values (class x_center y_center width height)
    if len(parts) != 5:
        return False, f"Invalid format: expected 5 values, got {len(parts)}", None

    try:
        class_id = int(parts[0])
        x_center, y_center, width, height = map(float, parts[1:5])
    except ValueError as e:
        return False, f"Cannot parse values: {e}", None

    values = [class_id, x_center, y_center, width, height]

    # Check for NaN or Inf
    if any(math.isnan(v) or math.isinf(v) for v in [x_center, y_center, width, height]):
        return False, "Contains NaN or Inf values", values

    # Check coordinate range [0, 1]
    if not (0 <= x_center <= 1):
        return False, f"x_center={x_center:.6f} out of range [0, 1]", values

    if not (0 <= y_center <= 1):
        return False, f"y_center={y_center:.6f} out of range [0, 1]", values

    if not (0 <= width <= 1):
        return False, f"width={width:.6f} out of range [0, 1]", values

    if not (0 <= height <= 1):
        return False, f"height={height:.6f} out of range [0, 1]", values

    # Check positive dimensions
    if width <= 0:
        return False, f"width={width:.6f} must be > 0", values

    if height <= 0:
        return False, f"height={height:.6f} must be > 0", values

    # Sanity check: bbox bounds should be in [0, 1]
    # Allow small epsilon for floating-point precision errors from file I/O
    x_min = x_center - width / 2
    x_max = x_center + width / 2
    y_min = y_center - height / 2
    y_max = y_center + height / 2

    if x_min < -EPSILON:
        return False, f"x_min={x_min:.6f} < 0 (bbox extends beyond left edge)", values

    if x_max > 1 + EPSILON:
        return False, f"x_max={x_max:.6f} > 1 (bbox extends beyond right edge)", values

    if y_min < -EPSILON:
        return False, f"y_min={y_min:.6f} < 0 (bbox extends beyond top edge)", values

    if y_max > 1 + EPSILON:
        return False, f"y_max={y_max:.6f} > 1 (bbox extends beyond bottom edge)", values

    return True, None, values


def validate_label_file(label_path: Path, verbose: bool = False) -> List[ValidationError]:
    """
    Validate entire YOLO label file.

    Args:
        label_path: Path to label file
        verbose: Print detailed info

    Returns:
        List of ValidationError objects
    """
    errors = []

    if not label_path.exists():
        errors.append(ValidationError(
            label_path, 0, "FILE_NOT_FOUND",
            "Label file does not exist"
        ))
        return errors

    try:
        with open(label_path, 'r') as f:
            lines = f.readlines()
    except Exception as e:
        errors.append(ValidationError(
            label_path, 0, "READ_ERROR",
            f"Cannot read file: {e}"
        ))
        return errors

    if len(lines) == 0:
        errors.append(ValidationError(
            label_path, 0, "EMPTY_FILE",
            "Label file is empty (no annotations)"
        ))
        return errors

    for line_num, line in enumerate(lines, start=1):
        line = line.strip()
        if not line:  # Skip empty lines
            continue

        is_valid, error_msg, values = validate_label_line(line, line_num)

        if not is_valid:
            errors.append(ValidationError(
                label_path, line_num, "INVALID_BBOX",
                error_msg, values
            ))

    return errors


def collect_statistics(label_dir: Path) -> Dict:
    """
    Collect statistics on all label files.

    Args:
        label_dir: Directory containing label files

    Returns:
        Dictionary with statistics
    """
    all_values = {
        'x_center': [],
        'y_center': [],
        'width': [],
        'height': []
    }
    bbox_counts = []

    label_files = sorted(label_dir.glob('*.txt'))

    for label_path in label_files:
        try:
            with open(label_path, 'r') as f:
                lines = [l.strip() for l in f.readlines() if l.strip()]

            bbox_counts.append(len(lines))

            for line in lines:
                parts = line.split()
                if len(parts) == 5:
                    try:
                        _, x, y, w, h = map(float, parts)
                        all_values['x_center'].append(x)
                        all_values['y_center'].append(y)
                        all_values['width'].append(w)
                        all_values['height'].append(h)
                    except ValueError:
                        continue
        except Exception:
            continue

    stats = {
        'num_files': len(label_files),
        'total_bboxes': sum(bbox_counts),
        'avg_bboxes_per_file': sum(bbox_counts) / len(bbox_counts) if bbox_counts else 0,
        'min_bboxes_per_file': min(bbox_counts) if bbox_counts else 0,
        'max_bboxes_per_file': max(bbox_counts) if bbox_counts else 0,
    }

    for key in ['x_center', 'y_center', 'width', 'height']:
        values = all_values[key]
        if values:
            stats[f'{key}_min'] = min(values)
            stats[f'{key}_max'] = max(values)
            stats[f'{key}_mean'] = sum(values) / len(values)
        else:
            stats[f'{key}_min'] = 0
            stats[f'{key}_max'] = 0
            stats[f'{key}_mean'] = 0

    return stats


def validate_split(split: str, verbose: bool = False) -> Tuple[List[ValidationError], Dict]:
    """
    Validate all label files in a split.

    Args:
        split: Split name ('train', 'val', or 'test')
        verbose: Print detailed info

    Returns:
        (list of errors, statistics dict)
    """
    print(f"\n{'='*60}")
    print(f"Validating {split.upper()} Split")
    print(f"{'='*60}")

    label_dir = YOLO_DATA_DIR / split / 'labels'

    if not label_dir.exists():
        print(f"ERROR: Label directory not found: {label_dir}")
        return [], {}

    label_files = sorted(label_dir.glob('*.txt'))
    print(f"\nFound {len(label_files)} label files")

    # Collect all errors
    all_errors = []
    files_with_errors = 0

    print("\nValidating labels...")
    for label_path in label_files:
        errors = validate_label_file(label_path, verbose)
        if errors:
            all_errors.extend(errors)
            files_with_errors += 1

            if verbose:
                for error in errors:
                    print(f"  {error}")

    # Collect statistics
    stats = collect_statistics(label_dir)

    return all_errors, stats


def print_validation_report(split: str, errors: List[ValidationError], stats: Dict):
    """Print validation report."""
    print(f"\n{'='*60}")
    print(f"VALIDATION REPORT - {split.upper()} Split")
    print(f"{'='*60}")

    # Error summary
    error_types = defaultdict(int)
    for error in errors:
        error_types[error.error_type] += 1

    print(f"\n1. Error Summary:")
    print(f"   Total errors: {len(errors)}")
    print(f"   Files with errors: {len(set(e.file_path for e in errors))}")

    if error_types:
        print(f"\n   Errors by type:")
        for error_type, count in sorted(error_types.items()):
            print(f"     - {error_type}: {count}")

    # Statistics
    print(f"\n2. Dataset Statistics:")
    print(f"   Total label files: {stats.get('num_files', 0)}")
    print(f"   Total bboxes: {stats.get('total_bboxes', 0)}")
    print(f"   Avg bboxes/file: {stats.get('avg_bboxes_per_file', 0):.2f}")
    print(f"   Bbox count range: [{stats.get('min_bboxes_per_file', 0)}, {stats.get('max_bboxes_per_file', 0)}]")

    print(f"\n3. Coordinate Ranges:")
    for coord in ['x_center', 'y_center', 'width', 'height']:
        min_val = stats.get(f'{coord}_min', 0)
        max_val = stats.get(f'{coord}_max', 0)
        mean_val = stats.get(f'{coord}_mean', 0)
        print(f"   {coord:10s}: [{min_val:.6f}, {max_val:.6f}] (mean: {mean_val:.6f})")

    # Specific problematic files
    if errors:
        print(f"\n4. Problematic Files (first 20):")
        file_errors = defaultdict(list)
        for error in errors:
            file_errors[error.file_path].append(error)

        for idx, (file_path, file_error_list) in enumerate(sorted(file_errors.items())[:20], 1):
            print(f"\n   {idx}. {file_path.name} ({len(file_error_list)} errors)")
            for error in file_error_list[:3]:  # Show first 3 errors per file
                print(f"      Line {error.line_num}: {error.message}")
            if len(file_error_list) > 3:
                print(f"      ... and {len(file_error_list) - 3} more errors")

    # Verdict
    print(f"\n5. Verdict:")
    if len(errors) == 0:
        print(f"   ✓ All label files are valid!")
        print(f"   → Data is ready for training")
    else:
        print(f"   ✗ Found {len(errors)} validation errors")
        print(f"   → Fix corrupted label files before training")
        print(f"\n   Recommendations:")
        print(f"   1. Review problematic files listed above")
        print(f"   2. Check coco_to_yolo.py conversion logic")
        print(f"   3. Regenerate YOLO dataset if needed")

    print(f"\n{'='*60}\n")


def save_error_report(errors: List[ValidationError], output_path: Path):
    """Save detailed error report to file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        f.write("="*60 + "\n")
        f.write("YOLO Label Validation Error Report\n")
        f.write("="*60 + "\n\n")

        # Group by file
        file_errors = defaultdict(list)
        for error in errors:
            file_errors[error.file_path].append(error)

        f.write(f"Total errors: {len(errors)}\n")
        f.write(f"Files affected: {len(file_errors)}\n\n")

        f.write("Errors by file:\n")
        f.write("-"*60 + "\n\n")

        for file_path, error_list in sorted(file_errors.items()):
            f.write(f"{file_path.name} ({len(error_list)} errors)\n")
            for error in error_list:
                f.write(f"  Line {error.line_num}: {error.message}\n")
                if error.values:
                    f.write(f"    Values: {error.values}\n")
            f.write("\n")

    print(f"Detailed error report saved to: {output_path}")


def main():
    """Main validation pipeline."""
    parser = argparse.ArgumentParser(
        description="Validate YOLO label files for corrupted data"
    )

    parser.add_argument(
        '--split', type=str, default=None, choices=['train', 'val', 'test'],
        help='Specific split to validate (default: None, use --all)'
    )
    parser.add_argument(
        '--all', action='store_true',
        help='Validate all splits (train, val, test)'
    )
    parser.add_argument(
        '--verbose', action='store_true',
        help='Print detailed error messages'
    )
    parser.add_argument(
        '--save-report', action='store_true',
        help='Save detailed error report to file'
    )

    args = parser.parse_args()

    if not args.split and not args.all:
        print("ERROR: Must specify --split or --all")
        parser.print_help()
        return

    print("\n" + "="*60)
    print("YOLO Label Validation Tool")
    print("="*60)

    # Determine which splits to validate
    splits = ['train', 'val', 'test'] if args.all else [args.split]

    all_results = {}

    for split in splits:
        errors, stats = validate_split(split, args.verbose)
        all_results[split] = (errors, stats)
        print_validation_report(split, errors, stats)

        # Save error report if requested
        if args.save_report and errors:
            report_path = PROJECT_ROOT / "results" / "exp-02" / f"validation_errors_{split}.txt"
            save_error_report(errors, report_path)

    # Overall summary
    total_errors = sum(len(errors) for errors, _ in all_results.values())

    print("\n" + "="*60)
    print("OVERALL SUMMARY")
    print("="*60)
    for split, (errors, stats) in all_results.items():
        status = "✓ PASS" if len(errors) == 0 else f"✗ FAIL ({len(errors)} errors)"
        print(f"{split:6s}: {status}")

    if total_errors == 0:
        print("\n✓ All data is valid! Ready for training.")
    else:
        print(f"\n✗ Total errors across all splits: {total_errors}")
        print("→ Fix corrupted labels before training")

    print("="*60 + "\n")


if __name__ == "__main__":
    main()

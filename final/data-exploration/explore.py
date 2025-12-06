import json
from collections import defaultdict

def extract_plant_name(filename):
    """Extract plant name from filename"""
    plant_name = '_'.join(filename.replace('.jpg', '').split('_')[:-1])
    if 'google' in plant_name:
        plant_name = plant_name.rsplit('_google', 1)[0]
    return plant_name

def analyze_dataset(annotation_file):
    """Comprehensive dataset analysis"""

    # Load the annotation file
    with open(annotation_file, 'r') as f:
        data = json.load(f)

    results = {}

    # Basic dataset info
    results['dataset_info'] = {
        'annotation_file': annotation_file,
        'total_images': len(data['images']),
        'total_annotations': len(data['annotations']),
        'total_categories': len(set(ann['category_id'] for ann in data['annotations']))
    }

    # Image analysis
    image_id_to_filename = {img['id']: img['file_name'] for img in data['images']}
    image_widths = [img.get('width', 0) for img in data['images'] if 'width' in img]
    image_heights = [img.get('height', 0) for img in data['images'] if 'height' in img]

    results['image_info'] = {
        'has_dimensions': len(image_widths) > 0,
        'width_range': (min(image_widths), max(image_widths)) if image_widths else None,
        'height_range': (min(image_heights), max(image_heights)) if image_heights else None,
        'avg_width': sum(image_widths) / len(image_widths) if image_widths else None,
        'avg_height': sum(image_heights) / len(image_heights) if image_heights else None
    }

    # Annotation analysis per image
    annotations_per_image = defaultdict(int)
    for ann in data['annotations']:
        annotations_per_image[ann['image_id']] += 1

    ann_counts = list(annotations_per_image.values())
    results['annotations_per_image'] = {
        'min': min(ann_counts) if ann_counts else 0,
        'max': max(ann_counts) if ann_counts else 0,
        'avg': sum(ann_counts) / len(ann_counts) if ann_counts else 0,
        'images_with_annotations': len(ann_counts)
    }

    # Category analysis
    category_to_image = {}
    category_counts = {}
    for annotation in data['annotations']:
        cat_id = annotation['category_id']
        img_id = annotation['image_id']
        if cat_id not in category_to_image:
            category_to_image[cat_id] = img_id
        category_counts[cat_id] = category_counts.get(cat_id, 0) + 1

    # Get file names for each category
    category_to_filename = {}
    for cat_id, img_id in sorted(category_to_image.items()):
        filename = image_id_to_filename.get(img_id, "Unknown")
        category_to_filename[cat_id] = filename

    results['category_info'] = {
        'unique_categories': len(category_to_filename),
        'category_counts': category_counts,
        'category_to_filename': category_to_filename
    }

    # Plant type analysis
    plant_names = set()
    plant_to_categories = defaultdict(list)
    for cat_id, filename in category_to_filename.items():
        plant_name = extract_plant_name(filename)
        plant_names.add(plant_name)
        plant_to_categories[plant_name].append(cat_id)

    results['plant_info'] = {
        'unique_plants': sorted(plant_names),
        'total_unique_plants': len(plant_names),
        'plant_to_categories': dict(plant_to_categories)
    }

    # Category statistics
    counts = list(category_counts.values())
    results['category_stats'] = {
        'min': min(counts) if counts else 0,
        'max': max(counts) if counts else 0,
        'avg': sum(counts) / len(counts) if counts else 0,
        'sorted_by_count': sorted(category_counts.items(), key=lambda x: x[1], reverse=True)
    }

    # Bounding box analysis (if available)
    bbox_areas = []
    bbox_aspect_ratios = []
    for ann in data['annotations']:
        if 'bbox' in ann and len(ann['bbox']) == 4:
            _, _, w, h = ann['bbox']
            bbox_areas.append(w * h)
            if h > 0:
                bbox_aspect_ratios.append(w / h)

    results['bbox_info'] = {
        'has_bboxes': len(bbox_areas) > 0,
        'total_bboxes': len(bbox_areas),
        'area_range': (min(bbox_areas), max(bbox_areas)) if bbox_areas else None,
        'avg_area': sum(bbox_areas) / len(bbox_areas) if bbox_areas else None,
        'aspect_ratio_range': (min(bbox_aspect_ratios), max(bbox_aspect_ratios)) if bbox_aspect_ratios else None,
        'avg_aspect_ratio': sum(bbox_aspect_ratios) / len(bbox_aspect_ratios) if bbox_aspect_ratios else None
    }

    return results

def print_analysis(results):
    """Print comprehensive analysis results"""

    print("=" * 80)
    print("COMPREHENSIVE DATASET ANALYSIS")
    print("=" * 80)

    # Dataset Overview
    print("\n" + "=" * 80)
    print("1. DATASET OVERVIEW")
    print("=" * 80)
    info = results['dataset_info']
    print(f"Annotation File: {info['annotation_file']}")
    print(f"Total Images: {info['total_images']:,}")
    print(f"Total Annotations: {info['total_annotations']:,}")
    print(f"Total Categories: {info['total_categories']:,}")

    # Image Information
    print("\n" + "=" * 80)
    print("2. IMAGE INFORMATION")
    print("=" * 80)
    img_info = results['image_info']
    if img_info['has_dimensions']:
        print(f"Image Width Range: {img_info['width_range'][0]} - {img_info['width_range'][1]} pixels")
        print(f"Image Height Range: {img_info['height_range'][0]} - {img_info['height_range'][1]} pixels")
        print(f"Average Dimensions: {img_info['avg_width']:.0f} x {img_info['avg_height']:.0f} pixels")
    else:
        print("Image dimensions not available in annotation file")

    # Annotations per Image
    print("\n" + "=" * 80)
    print("3. ANNOTATIONS PER IMAGE")
    print("=" * 80)
    ann_per_img = results['annotations_per_image']
    print(f"Images with Annotations: {ann_per_img['images_with_annotations']:,}")
    print(f"Min Annotations per Image: {ann_per_img['min']}")
    print(f"Max Annotations per Image: {ann_per_img['max']}")
    print(f"Average Annotations per Image: {ann_per_img['avg']:.2f}")

    # Bounding Box Analysis
    print("\n" + "=" * 80)
    print("4. BOUNDING BOX ANALYSIS")
    print("=" * 80)
    bbox_info = results['bbox_info']
    if bbox_info['has_bboxes']:
        print(f"Total Bounding Boxes: {bbox_info['total_bboxes']:,}")
        print(f"Bbox Area Range: {bbox_info['area_range'][0]:.0f} - {bbox_info['area_range'][1]:.0f} pixels²")
        print(f"Average Bbox Area: {bbox_info['avg_area']:.0f} pixels²")
        print(f"Aspect Ratio Range: {bbox_info['aspect_ratio_range'][0]:.2f} - {bbox_info['aspect_ratio_range'][1]:.2f}")
        print(f"Average Aspect Ratio: {bbox_info['avg_aspect_ratio']:.2f}")
    else:
        print("Bounding box information not available")

    # Category Statistics
    print("\n" + "=" * 80)
    print("5. CATEGORY STATISTICS")
    print("=" * 80)
    cat_stats = results['category_stats']
    print(f"Total Categories: {results['category_info']['unique_categories']}")
    print(f"Min Annotations per Category: {cat_stats['min']}")
    print(f"Max Annotations per Category: {cat_stats['max']}")
    print(f"Average Annotations per Category: {cat_stats['avg']:.1f}")

    # Plant Types
    print("\n" + "=" * 80)
    print("6. PLANT TYPE ANALYSIS")
    print("=" * 80)
    plant_info = results['plant_info']
    print(f"Total Unique Plant Types: {plant_info['total_unique_plants']}")
    print(f"\nPlant Types (sorted alphabetically):")
    for i, plant in enumerate(plant_info['unique_plants'], 1):
        cat_count = len(plant_info['plant_to_categories'][plant])
        print(f"  {i:3d}. {plant} ({cat_count} categories)")

    # Top 10 Most Common Categories
    print("\n" + "=" * 80)
    print("7. TOP 10 MOST COMMON CATEGORIES")
    print("=" * 80)
    category_to_filename = results['category_info']['category_to_filename']
    for cat_id, count in cat_stats['sorted_by_count'][:10]:
        filename = category_to_filename[cat_id]
        plant_name = extract_plant_name(filename)
        print(f"Category {cat_id:3d}: {count:6,} annotations | {plant_name}")

    # Top 10 Least Common Categories
    print("\n" + "=" * 80)
    print("8. TOP 10 LEAST COMMON CATEGORIES")
    print("=" * 80)
    for cat_id, count in cat_stats['sorted_by_count'][-10:]:
        filename = category_to_filename[cat_id]
        plant_name = extract_plant_name(filename)
        print(f"Category {cat_id:3d}: {count:6,} annotations | {plant_name}")

    # All Categories (detailed)
    print("\n" + "=" * 80)
    print("9. ALL CATEGORIES (detailed)")
    print("=" * 80)
    for cat_id in sorted(category_to_filename.keys()):
        filename = category_to_filename[cat_id]
        count = results['category_info']['category_counts'][cat_id]
        plant_name = extract_plant_name(filename)
        print(f"Category {cat_id:3d}: {count:6,} annotations | {plant_name}")

if __name__ == "__main__":
    annotation_file = '../data/plantsegv3/annotation_train.json'
    results = analyze_dataset(annotation_file)
    print_analysis(results)


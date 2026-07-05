"""
Step 3 (optional): Draw annotated bounding boxes (cluster id + confidence)
on top of the original images. Useful for producing the demo video —
screen-record scrolling through output/annotated/ alongside output/clusters/.
"""
import argparse
import colorsys
import random
import shutil
from pathlib import Path
from collections import defaultdict

import cv2

from utils import load_json, ensure_dir


def color_for_cluster(cluster_id, seed=42):
    rnd = random.Random(seed + cluster_id)
    h = rnd.random()
    r, g, b = colorsys.hsv_to_rgb(h, 0.65, 0.95)
    return int(b * 255), int(g * 255), int(r * 255)  # BGR for OpenCV


def annotate(results_path, output_dir):
    results = load_json(results_path)

    by_image = defaultdict(list)
    for r in results:
        by_image[r["image_path"]].append(r)

    if Path(output_dir).exists():
        shutil.rmtree(output_dir)
    ensure_dir(output_dir)

    for image_path, faces in by_image.items():
        img = cv2.imread(image_path)
        if img is None:
            continue

        for f in faces:
            x1, y1, x2, y2 = f["bbox"]
            color = color_for_cluster(f["cluster_id"])
            label = f"{f['cluster_name']} | {f['confidence']:.1f}%"

            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(img, (x1, max(0, y1 - th - 10)), (x1 + tw + 6, y1), color, -1)
            cv2.putText(img, label, (x1 + 3, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        out_name = Path(image_path).name
        cv2.imwrite(str(Path(output_dir) / out_name), img)

    print(f"Annotated {len(by_image)} images -> {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Draw cluster/confidence annotations on images.")
    parser.add_argument("--results", default="output/cluster_results.json")
    parser.add_argument("--output", default="output/annotated")
    args = parser.parse_args()
    annotate(args.results, args.output)


if __name__ == "__main__":
    main()

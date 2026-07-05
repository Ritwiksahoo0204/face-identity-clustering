"""
Step 1: Face detection + embedding extraction.

For every image in the input directory:
  - detect every face present (an image may contain more than one person)
  - compute a 512-d ArcFace embedding for each detected face
  - store bbox, detection confidence, embedding, and source image path

Uses InsightFace's `buffalo_l` model pack, which bundles:
  - RetinaFace (detector, handles pose/scale variation well)
  - ArcFace (recognition embedding, trained to be robust to lighting,
    expression and moderate pose changes)

Output: a pickled list of face-records saved to <output>/embeddings.pkl
"""
import argparse
import os
import cv2
import numpy as np
from tqdm import tqdm

from utils import list_images, save_pickle, ensure_dir

try:
    from insightface.app import FaceAnalysis
except ImportError as e:
    raise ImportError(
        "insightface is not installed. Run: pip install -r requirements.txt"
    ) from e


def build_face_analyzer(det_size=640, use_gpu=False):
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_gpu else ["CPUExecutionProvider"]
    app = FaceAnalysis(name="buffalo_l", providers=providers)
    app.prepare(ctx_id=0 if use_gpu else -1, det_size=(det_size, det_size))
    return app


def extract_faces(input_dir, output_path, det_size=640, use_gpu=False, min_face_size=40):
    app = build_face_analyzer(det_size=det_size, use_gpu=use_gpu)
    image_paths = list_images(input_dir)

    if not image_paths:
        raise FileNotFoundError(
            f"No images found under '{input_dir}'. "
            f"Supported extensions: jpg, jpeg, png, bmp, webp."
        )

    print(f"Found {len(image_paths)} images. Running detection + embedding...")

    records = []
    skipped = []
    face_counter = 0

    for path in tqdm(image_paths):
        abs_path = os.path.abspath(path)
        img = cv2.imread(path)
        if img is None:
            skipped.append((path, "unreadable"))
            continue

        faces = app.get(img)
        if not faces:
            skipped.append((path, "no_face_detected"))
            continue

        for face in faces:
            x1, y1, x2, y2 = face.bbox.astype(int)
            w, h = x2 - x1, y2 - y1
            if w < min_face_size or h < min_face_size:
                continue  # too small / likely a false positive

            emb = face.embedding.astype(np.float32)
            emb = emb / (np.linalg.norm(emb) + 1e-10)  # L2 normalize

            records.append({
                "face_id": face_counter,
                "image_path": abs_path,
                "bbox": [int(x1), int(y1), int(x2), int(y2)],
                "det_score": float(face.det_score),
                "embedding": emb,
            })
            face_counter += 1

    ensure_dir_of = output_path.rsplit("/", 1)[0] if "/" in output_path else "."
    ensure_dir(ensure_dir_of)
    save_pickle(records, output_path)

    print(f"Extracted {len(records)} faces from {len(image_paths)} images.")
    print(f"Skipped {len(skipped)} images (no face / unreadable / too small).")
    if skipped:
        print("First few skipped:", skipped[:5])
    print(f"Saved embeddings to: {output_path}")
    return records


def main():
    parser = argparse.ArgumentParser(description="Detect faces and extract embeddings.")
    parser.add_argument("--input", required=True, help="Directory of raw input images")
    parser.add_argument("--output", default="output/embeddings.pkl", help="Path to save embeddings pickle")
    parser.add_argument("--det-size", type=int, default=640, help="Detector input size (larger = more accurate, slower)")
    parser.add_argument("--gpu", action="store_true", help="Use GPU if available")
    parser.add_argument("--min-face-size", type=int, default=40, help="Discard detections smaller than this (pixels)")
    args = parser.parse_args()

    extract_faces(
        input_dir=args.input,
        output_path=args.output,
        det_size=args.det_size,
        use_gpu=args.gpu,
        min_face_size=args.min_face_size,
    )


if __name__ == "__main__":
    main()

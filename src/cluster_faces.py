"""
Step 2: Cluster face embeddings into per-identity groups and assign a
confidence score to every face.

Algorithm
---------
1. DBSCAN over cosine distance of the L2-normalized ArcFace embeddings.
   - DBSCAN is used (instead of k-means) because we do NOT know in advance
     how many unique individuals are in the dataset.
   - `eps` is the max cosine distance for two faces to be considered the
     same identity's neighbourhood. Lower eps = stricter matching.
   - Points DBSCAN calls "noise" (label == -1) are faces that didn't match
     anyone closely enough; each is emitted as its own singleton cluster
     rather than being thrown away, so nothing goes missing from the output.

2. Confidence score per face:
   - For each cluster, compute the centroid (mean of member embeddings,
     re-normalized).
   - A face's confidence = cosine_similarity(face_embedding, centroid),
     rescaled from [-1, 1] to a [0, 100] percentage.
   - Intuition: faces that sit close to the "average face" of their cluster
     get high confidence; borderline faces that DBSCAN merged in more
     loosely get a lower score, flagging them for manual review.
   - Singleton clusters (only one face, e.g. someone who appears only once,
     or an outlier) get a fixed moderate confidence since there's no
     centroid to compare against besides itself.

Output
------
- output/cluster_results.json  : per-face record with cluster id + confidence
- output/clusters/person_XX/   : copies of original images grouped by cluster
- output/cluster_summary.csv   : one row per cluster with size + avg confidence
"""
import argparse
import shutil
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import cosine_similarity

from utils import load_pickle, save_json, ensure_dir


def compute_centroid(embeddings):
    c = np.mean(embeddings, axis=0)
    return c / (np.linalg.norm(c) + 1e-10)


def cluster_embeddings(records, eps=0.4, min_samples=2):
    X = np.stack([r["embedding"] for r in records])

    db = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine")
    raw_labels = db.fit_predict(X)

    # Re-map noise points (-1) to their own unique singleton cluster ids
    # so every face ends up in *some* cluster in the final output.
    next_id = raw_labels.max() + 1 if raw_labels.max() >= 0 else 0
    final_labels = []
    for lbl in raw_labels:
        if lbl == -1:
            final_labels.append(next_id)
            next_id += 1
        else:
            final_labels.append(lbl)
    final_labels = np.array(final_labels)

    # Compute per-cluster centroid
    cluster_to_indices = defaultdict(list)
    for idx, lbl in enumerate(final_labels):
        cluster_to_indices[lbl].append(idx)

    centroids = {}
    for lbl, idxs in cluster_to_indices.items():
        centroids[lbl] = compute_centroid(X[idxs])

    # Confidence per face
    confidences = np.zeros(len(records))
    for lbl, idxs in cluster_to_indices.items():
        if len(idxs) == 1:
            confidences[idxs[0]] = 55.0  # singleton: moderate, flagged for review
            continue
        centroid = centroids[lbl].reshape(1, -1)
        sims = cosine_similarity(X[idxs], centroid).flatten()  # range [-1, 1]
        conf = ((sims + 1) / 2) * 100  # rescale to [0, 100]
        for i, idx in enumerate(idxs):
            confidences[idx] = round(float(conf[i]), 2)

    return final_labels, confidences


def relabel_by_size(labels):
    """Renumber clusters as person_00, person_01... largest cluster first."""
    counts = defaultdict(int)
    for l in labels:
        counts[l] += 1
    ordered = sorted(counts.keys(), key=lambda k: -counts[k])
    remap = {old: new for new, old in enumerate(ordered)}
    return np.array([remap[l] for l in labels])


def export_results(records, labels, confidences, output_dir):
    ensure_dir(output_dir)
    clusters_dir = Path(output_dir) / "clusters"
    if clusters_dir.exists():
        shutil.rmtree(clusters_dir)  # avoid mixing stale results from a previous run
    ensure_dir(str(clusters_dir))

    results = []
    for rec, lbl, conf in zip(records, labels, confidences):
        cluster_name = f"person_{int(lbl):02d}"
        dest_dir = clusters_dir / cluster_name
        ensure_dir(str(dest_dir))

        src_path = Path(rec["image_path"])
        dest_name = f"{src_path.stem}_face{rec['face_id']}_conf{int(conf)}{src_path.suffix}"
        dest_path = dest_dir / dest_name
        try:
            shutil.copy2(src_path, dest_path)
        except Exception as e:
            print(f"Warning: could not copy {src_path}: {e}")

        results.append({
            "cluster_id": int(lbl),
            "cluster_name": cluster_name,
            "face_id": rec["face_id"],
            "image_path": rec["image_path"],
            "bbox": rec["bbox"],
            "detection_score": rec["det_score"],
            "confidence": float(conf),
        })

    save_json(results, str(Path(output_dir) / "cluster_results.json"))

    # summary csv
    df = pd.DataFrame(results)
    summary = df.groupby("cluster_name").agg(
        num_faces=("face_id", "count"),
        avg_confidence=("confidence", "mean"),
        min_confidence=("confidence", "min"),
    ).reset_index().sort_values("num_faces", ascending=False)
    summary.to_csv(str(Path(output_dir) / "cluster_summary.csv"), index=False)

    print(f"\nDiscovered {df['cluster_name'].nunique()} identity clusters "
          f"from {len(df)} faces.")
    print(summary.to_string(index=False))
    print(f"\nGrouped images written to: {clusters_dir}")
    print(f"Full results JSON: {Path(output_dir) / 'cluster_results.json'}")
    print(f"Summary CSV: {Path(output_dir) / 'cluster_summary.csv'}")

    return results, summary


def main():
    parser = argparse.ArgumentParser(description="Cluster face embeddings into identities.")
    parser.add_argument("--embeddings", default="output/embeddings.pkl", help="Path to embeddings pickle from step 1")
    parser.add_argument("--output", default="output", help="Output directory")
    parser.add_argument("--eps", type=float, default=0.4,
                         help="DBSCAN cosine-distance threshold. Lower = stricter identity matching. Typical range 0.3-0.5.")
    parser.add_argument("--min-samples", type=int, default=2,
                         help="Min faces to form a dense cluster core in DBSCAN.")
    args = parser.parse_args()

    records = load_pickle(args.embeddings)
    if not records:
        raise ValueError("No face records found in embeddings file.")

    labels, confidences = cluster_embeddings(records, eps=args.eps, min_samples=args.min_samples)
    labels = relabel_by_size(labels)
    export_results(records, labels, confidences, args.output)


if __name__ == "__main__":
    main()

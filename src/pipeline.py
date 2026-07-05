"""
End-to-end pipeline: detect+embed -> cluster -> annotate.

Usage:
    python src/pipeline.py --input data/input_images --output output --eps 0.4
"""
import argparse
from pathlib import Path

from detect_and_embed import extract_faces
from cluster_faces import cluster_embeddings, relabel_by_size, export_results
from visualize import annotate
from utils import load_pickle


def run(input_dir, output_dir, eps=0.4, min_samples=2, det_size=640, use_gpu=False, skip_annotate=False):
    embeddings_path = str(Path(output_dir) / "embeddings.pkl")

    print("\n=== Step 1/3: Face detection + embedding extraction ===")
    records = extract_faces(
        input_dir=input_dir,
        output_path=embeddings_path,
        det_size=det_size,
        use_gpu=use_gpu,
    )

    print("\n=== Step 2/3: Clustering into identities ===")
    labels, confidences = cluster_embeddings(records, eps=eps, min_samples=min_samples)
    labels = relabel_by_size(labels)
    results, summary = export_results(records, labels, confidences, output_dir)

    if not skip_annotate:
        print("\n=== Step 3/3: Annotating images for review/demo ===")
        annotate(str(Path(output_dir) / "cluster_results.json"), str(Path(output_dir) / "annotated"))

    print("\nPipeline complete.")
    print(f"  - Grouped images:  {output_dir}/clusters/")
    print(f"  - Annotated images:{output_dir}/annotated/")
    print(f"  - Raw results:     {output_dir}/cluster_results.json")
    print(f"  - Summary:         {output_dir}/cluster_summary.csv")


def main():
    parser = argparse.ArgumentParser(description="Run the full face clustering pipeline.")
    parser.add_argument("--input", required=True, help="Directory of raw input images")
    parser.add_argument("--output", default="output", help="Directory to write all outputs")
    parser.add_argument("--eps", type=float, default=0.4, help="DBSCAN cosine distance threshold")
    parser.add_argument("--min-samples", type=int, default=2, help="DBSCAN min_samples")
    parser.add_argument("--det-size", type=int, default=640, help="Face detector input size")
    parser.add_argument("--gpu", action="store_true", help="Use GPU if available")
    parser.add_argument("--skip-annotate", action="store_true", help="Skip drawing annotated images")
    args = parser.parse_args()

    run(
        input_dir=args.input,
        output_dir=args.output,
        eps=args.eps,
        min_samples=args.min_samples,
        det_size=args.det_size,
        use_gpu=args.gpu,
        skip_annotate=args.skip_annotate,
    )


if __name__ == "__main__":
    main()

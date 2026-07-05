# Face Identity Clustering

Clusters unorganized photos by identity using RetinaFace + ArcFace embeddings and
DBSCAN, with per-photo confidence scoring — robust to lighting, angle, and
expression variation.

Built for a computer vision assignment: given a folder of unlabeled photos
of multiple people, automatically group them by individual and report a
confidence score for each match.

---

## How it works

```
Raw images  ──▶  1. Face Detection + Embedding  ──▶  2. Clustering  ──▶  3. Annotated/Grouped Output
(data/input_images)   (RetinaFace + ArcFace)         (DBSCAN, cosine)     (output/)
```

**1. Detection + Embedding** (`src/detect_and_embed.py`)
Every image is passed through [InsightFace](https://github.com/deepinsight/insightface)'s
`buffalo_l` model pack:
- **RetinaFace** detects every face in the image (handles multiple people
  per photo, varying scale/pose).
- **ArcFace** produces a 512-dimensional embedding per face — a numeric
  "fingerprint" trained specifically so that photos of the same person stay
  close together in embedding space even across lighting, angle, and
  expression changes, while different people stay far apart.

**2. Clustering** (`src/cluster_faces.py`)
Embeddings are clustered with **DBSCAN** using cosine distance. DBSCAN is
used instead of k-means because we don't know the number of unique people
in advance — DBSCAN discovers that automatically. `eps` controls how
strict the matching is (see Tuning below).

**3. Confidence scoring**
For every cluster we compute a centroid (average embedding of its
members). Each face's confidence is its cosine similarity to that
centroid, rescaled to 0–100%. Faces that sit near the "average face" of
their cluster score high; borderline members score lower, making it easy
to spot mistakes for manual review. Faces that didn't match anyone
strongly enough become singleton clusters with a fixed moderate score,
rather than being silently dropped.

**4. Output**
- `output/clusters/person_XX/` — copies of the original images, grouped
  into folders by identity, filenames tagged with confidence
- `output/cluster_results.json` — full machine-readable results (per-face
  cluster id, bounding box, confidence)
- `output/cluster_summary.csv` — one row per identity: photo count, avg
  confidence
- `output/annotated/` — original images with bounding boxes + cluster/confidence
  labels drawn on, useful for reviewing and for the demo video

### Sample result

On a test set of 6 photos (3 people, 2 photos each, taken in low, colored
indoor lighting):

| cluster_name | num_faces | avg_confidence |
|---|---|---|
| person_00 | 2 | 95.90% |
| person_01 | 2 | 94.14% |
| person_02 | 2 | 96.41% |

All three individuals were correctly separated with no false merges.

---

## Project structure

```
face_cluster_project/
├── README.md
├── requirements.txt
├── data/
│   └── input_images/        # put your dataset images here
├── src/
│   ├── utils.py              # shared helpers
│   ├── detect_and_embed.py   # step 1: detection + embeddings
│   ├── cluster_faces.py      # step 2: clustering + confidence
│   ├── visualize.py          # step 3: draw annotated boxes
│   ├── pipeline.py           # runs steps 1-3 end to end
│   └── app.py                # Streamlit results viewer (for demo video)
└── output/                   # generated results (gitignored except .gitkeep)
```

---

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

> First run will auto-download the `buffalo_l` model weights (~300MB) from
> InsightFace's model zoo — needs an internet connection once.

## Usage

1. Place all images (any folder structure is fine, it's scanned
   recursively) under `data/input_images/`.

2. Run the full pipeline:

```bash
python src/pipeline.py --input data/input_images --output output --eps 0.46
```

3. Inspect results:
   - Browse `output/clusters/person_00/`, `person_01/`, ... directly, or
   - Launch the interactive viewer:
     ```bash
     streamlit run src/app.py
     ```

### Running steps individually

```bash
python src/detect_and_embed.py --input data/input_images --output output/embeddings.pkl
python src/cluster_faces.py --embeddings output/embeddings.pkl --output output --eps 0.46
python src/visualize.py --results output/cluster_results.json --output output/annotated
```

### Tuning `eps`

`eps` is the cosine-distance threshold DBSCAN uses to decide whether two
faces belong to the same person.
- **Too low** → the same person gets split across multiple clusters.
- **Too high** → different people get merged into one cluster.
- Default is `0.46`, tuned against real test photos taken in dim, colored
  indoor lighting. Adjust as needed:
  - Same person split into 2+ folders → increase (try `0.5`).
  - Two different people merged into one folder → decrease (try `0.4`).

`--min-samples` controls how many faces are needed before DBSCAN treats a
group as a solid cluster core; keep at `2` unless the dataset is large and
noisy, in which case try `3`.

---

## Design notes / limitations

- Each **detected face** is treated as the clustering unit, not each image
  — so a group photo with three people correctly contributes one face to
  three different identity clusters, rather than being an unresolvable
  single unit.
- Extreme profile angles (>75°), heavy occlusion (masks, sunglasses that
  hide most of the eye region), or very low resolution faces will lower
  detection/embedding quality — the `det_score` field in the results
  captures the detector's own confidence, separate from cluster-match
  confidence, if you want to filter these out.
- The confidence score reflects **similarity to cluster center**, not
  ground-truth identity accuracy — since there are no labels, this is the
  correct proxy metric for an unsupervised setting like this.

---

## Tech stack

Python · InsightFace (RetinaFace + ArcFace) · ONNX Runtime · scikit-learn
(DBSCAN) · OpenCV · Streamlit
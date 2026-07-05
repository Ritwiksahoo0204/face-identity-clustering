"""
Small interactive viewer for showcasing pipeline results.
Run after the pipeline has produced output/cluster_results.json:

    streamlit run src/app.py

This is what you'd screen-record for the demo video: show the raw input
folder, run (or point to already-run) results, then browse clusters here.
"""
from pathlib import Path
from collections import defaultdict

import streamlit as st
from PIL import Image

from utils import load_json

st.set_page_config(page_title="Face Identity Clustering", layout="wide")

st.title("🧑‍🤝‍🧑 Face Identity Clustering — Results Viewer")

results_path = st.sidebar.text_input("Results JSON path", "output/cluster_results.json")

if not Path(results_path).exists():
    st.warning(f"No results found at `{results_path}`. Run the pipeline first:\n\n"
               "`python src/pipeline.py --input data/input_images --output output`")
    st.stop()

results = load_json(results_path)

by_cluster = defaultdict(list)
for r in results:
    by_cluster[r["cluster_name"]].append(r)

cluster_names = sorted(by_cluster.keys(), key=lambda c: -len(by_cluster[c]))

st.sidebar.markdown(f"**Total faces:** {len(results)}")
st.sidebar.markdown(f"**Identities found:** {len(cluster_names)}")

min_conf = st.sidebar.slider("Minimum confidence to display", 0, 100, 0)

for cname in cluster_names:
    faces = [f for f in by_cluster[cname] if f["confidence"] >= min_conf]
    if not faces:
        continue
    avg_conf = sum(f["confidence"] for f in faces) / len(faces)
    st.subheader(f"{cname} — {len(faces)} photo(s), avg confidence {avg_conf:.1f}%")

    cols = st.columns(6)
    for i, f in enumerate(faces):
        col = cols[i % 6]
        try:
            img = Image.open(f["image_path"])
            col.image(img, caption=f"{f['confidence']:.1f}% conf", use_column_width=True)
        except Exception:
            col.write(f"(missing) {f['image_path']}")
    st.divider()

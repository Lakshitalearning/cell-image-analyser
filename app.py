import io

import numpy as np
import streamlit as st
from PIL import Image

from analyze import load_model, overlay, segment, stats, to_gray

st.title("Cell Image Analyser")
st.caption("Cell count and confluency from phase-contrast images. Research demo only.")


@st.cache_resource
def get_model():
    import torch
    return load_model(gpu=torch.cuda.is_available())


file = st.file_uploader("Upload a microscope image", type=["png", "jpg", "jpeg", "tif", "tiff"])
diameter = st.number_input("Cell diameter in pixels (0 = estimate)", 0, 500, 0)

if file:
    raw = Image.open(file)
    # keep 16-bit grayscale as it is; convert palette, RGBA etc. to RGB
    if raw.mode not in ("L", "I;16", "I", "F"):
        raw = raw.convert("RGB")
    image = to_gray(np.array(raw))
    with st.spinner("Segmenting..."):
        masks = segment(get_model(), image, diameter or None)
    result = stats(masks)

    left, right = st.columns(2)
    left.metric("Cells", result["cells"])
    right.metric("Confluency", f"{result['confluency']:.1f}%")
    picture = overlay(image, masks)
    st.image(picture, use_container_width=True)

    buffer = io.BytesIO()
    Image.fromarray(picture).save(buffer, format="PNG")
    st.download_button("Download outline image", buffer.getvalue(), "outlines.png", "image/png")

# Cell Image Analyser

Upload a phase-contrast image of a cell culture and get cell outlines, cell count and confluency. Uses the pretrained Cellpose `cyto3` model (no fine-tuning).

![App screenshot](screenshot.png)

## Results

160 LIVECell test images (20 per cell type, random seed 42). Errors are averages per image.

| Cell type | Count error (%) | Confluency error (points) | AP50 |
|---|---|---|---|
| A172 | 20.4 | 4.3 | 0.64 |
| BT474 | 15.7 | 2.4 | 0.67 |
| BV2 | 11.7 | 2.1 | 0.83 |
| Huh7 | 17.7 | 1.2 | 0.67 |
| MCF7 | 16.8 | 4.6 | 0.71 |
| SHSY5Y | 32.3 | 8.7 | 0.52 |
| SKOV3 | 13.7 | 2.1 | 0.78 |
| SkBr3 | 3.5 | 1.5 | 0.92 |
| **All** | **16.5** | **3.4** | **0.72** |

AP50 here is Cellpose's definition, TP / (TP + FP + FN) at IoU 0.5, so it is not comparable to COCO AP.

**What works:** SkBr3 is segmented well (AP50 0.92, count error 3.5%).

**What fails:** SHSY5Y is the weakest (AP50 0.52). Very crowded images are undercounted, for example 589 of 1249 cells in one SHSY5Y image and 811 of 1605 in one BV2 image.

## Run the app

Use Python 3.12. On 3.13, the pinned Cellpose version makes pip build NumPy from source, which is very slow.

    pip install -r requirements.txt
    streamlit run app.py

A GPU is optional but faster.

## Quick test

Run the app and upload the image in `sample/`. It is from LIVECell (CC BY-NC 4.0).

## Reproduce the results

    wget http://livecell-dataset.s3.eu-central-1.amazonaws.com/LIVECell_dataset_2021/images.zip
    wget http://livecell-dataset.s3.eu-central-1.amazonaws.com/LIVECell_dataset_2021/annotations/LIVECell/livecell_coco_test.json
    unzip -q images.zip -d data
    python evaluate.py --images data --annotations livecell_coco_test.json --per-type 20

On Google Colab with Python 3.13, install like this instead (pip will warn about the NumPy version):

    pip install --no-deps cellpose==3.1.1.1
    pip install --prefer-binary natsort fastremap imagecodecs roifile

## Limitations

- Tested on LIVECell cell lines, not on mesenchymal stem cells.
- `cyto3` is trained on several datasets. If LIVECell is among them, these scores overstate performance on new images.
- Confluency is the share of pixels inside a predicted cell, so missed cells lower it.
- Overlapping cells get a single label per pixel.
- A research demo, not validated for lab or clinical decisions.

## Data

LIVECell (Edlund et al., Nature Methods, 2021), licensed CC BY-NC 4.0.
Only one sample image is included here.
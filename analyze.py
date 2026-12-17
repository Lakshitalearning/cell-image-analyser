import numpy as np
from skimage.segmentation import find_boundaries


def load_model(gpu=False):
    from cellpose import models
    return models.Cellpose(gpu=gpu, model_type="cyto3")


def segment(model, image, diameter=None):
    """Return a label mask: 0 is background, 1..N are cells."""
    masks = model.eval(image, diameter=diameter, channels=[0, 0])[0]
    return masks


def to_gray(image):
    return image if image.ndim == 2 else image[..., :3].mean(axis=2)


def stats(masks):
    ids = np.unique(masks)
    return {
        "cells": int((ids > 0).sum()),
        "confluency": float((masks > 0).mean() * 100),
    }


def overlay(image, masks):
    gray = to_gray(image).astype(float)
    gray = (gray - gray.min()) / (np.ptp(gray) or 1) * 255
    rgb = np.stack([gray] * 3, axis=-1).astype(np.uint8)
    rgb[find_boundaries(masks, mode="outer")] = [0, 255, 0]
    return rgb

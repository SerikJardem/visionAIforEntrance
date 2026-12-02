"""Prefetch InsightFace models into INSIGHTFACE_HOME during image build."""
from __future__ import annotations

import os

import numpy as np
from insightface.app import FaceAnalysis

ROOT = os.environ.get("INSIGHTFACE_HOME", "/opt/insightface")
NAME = os.environ.get("INSIGHTFACE_MODEL", "buffalo_l")

fa = FaceAnalysis(name=NAME, root=ROOT, providers=["CPUExecutionProvider"])
fa.prepare(ctx_id=-1, det_size=(640, 640))
_ = fa.get(np.zeros((64, 64, 3), dtype=np.uint8))
print(f"insightface {NAME} cached at {ROOT}")

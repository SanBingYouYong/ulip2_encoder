from fastapi import FastAPI, UploadFile, Form
from fastapi.responses import JSONResponse
from pathlib import Path
import numpy as np
import torch
import uvicorn
import os

from ulip2_encoder import ULIP2Encoder

# ---- Config ----
MODEL_PATH = "ulip_models/ULIP-2-PointBERT-10k-xyzrgb-pc-vit_g-objaverse_shapenet-pretrained.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_POINTS = 10000

# ---- App + Encoder ----
app = FastAPI(title="ULIP2 Encoder Service", version="1.0")
encoder = None

@app.on_event("startup")
def load_encoder():
    global encoder
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(f"Model not found at {MODEL_PATH}")
    encoder = ULIP2Encoder(MODEL_PATH, device=DEVICE, num_points=NUM_POINTS)


# ---- Routes ----

@app.post("/encode/text")
async def encode_text(text: str = Form(...)):
    """Encode a text description into an embedding."""
    embedding = encoder.encode_text(text).tolist()
    return JSONResponse({"embedding": embedding})


@app.post("/encode/obj")
async def encode_obj(file: UploadFile):
    """Encode an uploaded OBJ file into an embedding."""
    tmp_path = f"/tmp/{file.filename}"
    with open(tmp_path, "wb") as f:
        f.write(await file.read())
    embedding = encoder.encode_obj_file(tmp_path).tolist()
    return JSONResponse({"embedding": embedding})


@app.post("/encode/pc")
async def encode_pointcloud(file: UploadFile):
    """Encode an uploaded point cloud file (.ply, .pcd, .npy, .txt)."""
    tmp_path = f"/tmp/{file.filename}"
    with open(tmp_path, "wb") as f:
        f.write(await file.read())
    embedding = encoder.encode_pointcloud_file(tmp_path).tolist()
    return JSONResponse({"embedding": embedding})


@app.post("/compare")
async def compare(file: UploadFile, text: str = Form(...)):
    """Compare a 3D file (OBJ or PC) with text and return cosine similarity."""
    tmp_path = f"/tmp/{file.filename}"
    with open(tmp_path, "wb") as f:
        f.write(await file.read())

    # Choose encoding method
    suffix = Path(file.filename).suffix.lower()
    if suffix == ".obj":
        model_embed = encoder.encode_obj_file(tmp_path)
    else:
        model_embed = encoder.encode_pointcloud_file(tmp_path)

    text_embed = encoder.encode_text(text)
    similarity = encoder.compute_similarity(text_embed, model_embed)

    return JSONResponse({"similarity": similarity})


if __name__ == "__main__":
    uvicorn.run("ulip2_service:app", host="0.0.0.0", port=8003, reload=False)

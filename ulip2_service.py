from fastapi import FastAPI, UploadFile, Form
from fastapi.responses import JSONResponse
from pathlib import Path
import numpy as np
import torch
import uvicorn
import os
import random

from ulip2_encoder import ULIP2Encoder

# Set environment variables for determinism
os.environ['PYTHONHASHSEED'] = '42'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

# Set global random seeds
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

# ---- Config ----
MODEL_PATH = "ulip_models/ULIP-2-PointBERT-10k-xyzrgb-pc-vit_g-objaverse_shapenet-pretrained.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_POINTS = 10000
RANDOM_SEED = 42  # Fixed seed for deterministic behavior

# ---- App + Encoder ----
app = FastAPI(title="ULIP2 Encoder Service", version="1.0")
encoder = None

@app.on_event("startup")
def load_encoder():
    global encoder
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(f"Model not found at {MODEL_PATH}")
    encoder = ULIP2Encoder(MODEL_PATH, device=DEVICE, num_points=NUM_POINTS, random_seed=RANDOM_SEED)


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


@app.post("/compare_obj")
async def compare_obj_files(file1: UploadFile, file2: UploadFile):
    """Compare two OBJ files and return cosine similarity."""
    # Save first file
    tmp_path1 = f"/tmp/{file1.filename}"
    with open(tmp_path1, "wb") as f:
        f.write(await file1.read())
    
    # Save second file
    tmp_path2 = f"/tmp/{file2.filename}"
    with open(tmp_path2, "wb") as f:
        f.write(await file2.read())
    
    # Compare the files using the encoder
    result = encoder.compare_obj_files(tmp_path1, tmp_path2)
    
    # Clean up temporary files
    if os.path.exists(tmp_path1):  # previous test was with the same file so errored out here...
        os.remove(tmp_path1)
    if os.path.exists(tmp_path2):
        os.remove(tmp_path2)
    
    return JSONResponse({
        "similarity": result["similarity"],
        "file1": file1.filename,
        "file2": file2.filename
    })

# this is something done by the agent on its own
@app.post("/compare_3d")
async def compare_3d_files(file1: UploadFile, file2: UploadFile):
    """Compare two 3D files (OBJ, PLY, PCD, etc.) and return cosine similarity."""
    # Save first file
    tmp_path1 = f"/tmp/{file1.filename}"
    with open(tmp_path1, "wb") as f:
        f.write(await file1.read())
    
    # Save second file
    tmp_path2 = f"/tmp/{file2.filename}"
    with open(tmp_path2, "wb") as f:
        f.write(await file2.read())
    
    # Compare the files using the encoder
    result = encoder.compare_3d_files(tmp_path1, tmp_path2)
    
    # Clean up temporary files
    if os.path.exists(tmp_path1):
        os.remove(tmp_path1)
    if os.path.exists(tmp_path2):
        os.remove(tmp_path2)
    
    return JSONResponse({
        "similarity": result["similarity"],
        "file1": file1.filename,
        "file2": file2.filename
    })


if __name__ == "__main__":
    uvicorn.run("ulip2_service:app", host="0.0.0.0", port=8003, reload=False)

#!/bin/bash

# Create target directories if they don't exist
mkdir -p ./weights/ulip_models

echo "Starting model downloads..."

# Download CLIP-ViT-bigG model (10.2G) to ulip_models
echo "Downloading CLIP-ViT-bigG-14 model..."
wget -P ./weights/ulip_models https://huggingface.co/laion/CLIP-ViT-bigG-14-laion2B-39B-b160k/resolve/main/open_clip_pytorch_model.bin

# Download ULIP-2 PointBERT pretrained model (402M) to ulip_models
echo "Downloading ULIP-2 PointBERT pretrained model..."
wget -P ./weights/ulip_models https://huggingface.co/datasets/SFXX/ulip/resolve/main/ULIP-2/pretrained_models/ULIP-2-PointBERT-10k-xyzrgb-pc-vit_g-objaverse_shapenet-pretrained.pt

echo "All downloads completed!"
echo "Downloaded files are located in ./weights/ulip_models and ./weights/initialize_models/"
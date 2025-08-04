
getting started: 
- Clone repo and ULIP as submodule with: `git clone --recurse-submodules <url>`
- Download model weights: `bash ./download_models.sh`

running docker container:
- `docker build -t ulip2_encoder .`
- run container with all gpus, larger memory, and mount model weights: 

```bash
docker run -it --gpus all --shm-size=16G \
  -v $(pwd)/weights/ulip_models:/app/ULIP/ulip_models \
  -v $(pwd)/weights/initialize_models:/app/ULIP/data/initialize_models \
  ulip2_encoder
```

optionally, mount a payload folder to access the files you wish to encode (or you can use `docker cp` to move files in and out of a running container):

```bash
docker run -it --gpus all --shm-size=16G \
  -v $(pwd)/weights/ulip_models:/app/ULIP/ulip_models \
  -v $(pwd)/weights/initialize_models:/app/ULIP/data/initialize_models \
  -v $(pwd)/payload:/app/ULIP/payload \
  ulip2_encoder
```

- encode an `.obj` file: `python ulip2_encoder.py --obj_file payload/somthing.obj`
    - for point clouds, use `--pc_file`, supported formats: `.ply`, `.pcd`, `.npy`, `.txt`; tested: `.npy`.
    - for text, use `--text` followed by a string. 
    - These create an embedding file next to input file with `<filename>_embedding.npy`.
        - specify output embedding location with `--output_dir` or `--output_file`.
        - embeddings are of shape (1, 1280), determined by vit_g ULIP2 uses.
- encode an `.obj` file, a text description, and computes embedding similarity:
    - `python ulip2_encoder.py --obj_file payload/something.obj --text "description" --compare`
- check more usage in `ulip2_encoder.py`
    - default model path is mounted, using `ULIP-2-PointBERT-10k-xyzrgb-pc-vit_g-objaverse_shapenet-pretrained.pt`

optional guides: 
- Apply patches to unmaintained code: `./apply_patches_to_ulip.sh` [done in dockerfile]
    - restore changes in the submodule by `./restore_ulip.sh`

limitations: 
- for uncolored point clouds, to make 3-channel input meet expected 6-channel, dummy RGB values are inserted

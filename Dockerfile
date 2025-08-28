FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel

RUN apt-get update && apt-get install -y \ 
    ffmpeg build-essential git libgl1-mesa-glx libsm6 libxext6 cmake-data pkg-config libhdf5-dev nano && \
    rm -rf /var/lib/apt/lists/*

RUN conda init && \
    conda config --set always_yes true && \
    conda config --add channels defaults

# essentiall source ~/.bashrc
SHELL ["/bin/bash", "-c"]

# copy the ULIP submodule
COPY ULIP /app/ULIP

# Set the working directory inside the container.
WORKDIR /app/ULIP

# note that we are using a modified requirements.txt file due to upgraded dependencies, this overrides the original one in the ULIP submodule
COPY requirements.txt requirements.txt

# NOTE: modify this to your GPU arch, because at build time the docker engine detects no GPU, so had to manually specify
ENV TORCH_CUDA_ARCH_LIST="10.0 12.0"

# we install torch again at the end as some other deps tried to overwrite the version
RUN pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir --no-binary=h5py h5py && \
    pip install --no-cache-dir --upgrade https://github.com/unlimblue/KNN_CUDA/releases/download/0.2/KNN_CUDA-0.2-py3-none-any.whl && \
    pip install --no-cache-dir Ninja multimethod shortuuid && \
    pip install --no-cache-dir torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128

# compile the pointnet2_batch_cuda module
RUN cd models/pointnext/PointNeXt/openpoints/cpp/pointnet2_batch && \
    python setup.py install

# patch code, may change
COPY patch /app/ULIP/patch

# apply patches to the ULIP submodule inside the container
COPY apply_patches_to_ulip.sh .
RUN chmod +x apply_patches_to_ulip.sh && \
    ./apply_patches_to_ulip.sh

# our code
COPY ulip2_encoder.py /app/ULIP/ulip2_encoder.py

# Copy FastAPI service
COPY ulip2_service.py /app/ULIP/ulip2_service.py

# Expose port
EXPOSE 8003

# Run service by default
CMD ["python", "ulip2_service.py"]

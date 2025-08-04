#!/bin/bash
# Overwrite specific files inside ULIP submodule

# Define source (your local files) and destination (inside submodule)
declare -A FILES_TO_OVERWRITE=(
  ["patch/dataset_3d.py"]="data/dataset_3d.py"
  ["patch/ULIP_models.py"]="models/ULIP_models.py"
  ["patch/misc.py"]="models/pointbert/misc.py"
  ["patch/pointnet2_utils.py"]="models/pointnet2/pointnet2_utils.py"
)

# Copy each file
for SRC in "${!FILES_TO_OVERWRITE[@]}"; do
  DEST="${FILES_TO_OVERWRITE[$SRC]}"
  echo "Overwriting $DEST with $SRC"
  cp "$SRC" "$DEST"
done

echo "Done overwriting files in ULIP/"

#!/bin/bash
# Reset the ULIP submodule to its last committed state

echo "Reverting all local changes in ULIP/..."

# Ensure submodule exists
if [ ! -d "ULIP/.git" ] && [ ! -f ".gitmodules" ]; then
  echo "Error: ULIP submodule not found."
  exit 1
fi

# Execute git commands inside the submodule
git -C ULIP restore .
git -C ULIP clean -fd
git -C ULIP reset --hard

echo "ULIP submodule reset to committed state."

#!/bin/bash
# FULL gsplat train for the interactive-srun model (this cluster requests GPUs via srun --gres, not sbatch).
#
# Step 1 (on the login node -- submit only, moves you onto a COMPUTE node with a GPU):
#   sinfo -o "%G" | sort -u                      # find the GPU <type>, e.g. gpu:A100:4 -> A100
#   srun --gres=gpu:A100:1 --cpus-per-task=8 --mem=48G --time=02:00:00 --pty bash
#        # (drop ':A100' if your cluster uses plain gpu:1 with no type)
# Step 2 (now ON the compute node):
#   cd ~/gs_run && bash gs_run.sh ~/gs_bundles/win_6545-6890            # motion window
#   cd ~/gs_run && bash gs_run.sh ~/gs_bundles/win_8825-9175 --video 8825 9175   # motion window + full-drive preview
#   cd ~/gs_run && bash gs_run.sh ~/gs_bundles/static_14936 --freeze_means   # static window (no parallax)
# (extra args after <bundle> pass through to gs.py train; --video PID0 PID1 writes <bundle>/sweep_PID0-PID1.mp4)
set -euo pipefail
# PyTorch reads gsplat CUDA sources with Python's default encoding during JIT compilation.
export PYTHONUTF8=1
BUNDLE="${1:?usage: bash gs_run.sh <bundle_dir> [extra gs_train args]}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"

echo "== node: $(hostname) =="
nvidia-smi || { echo "NO GPU visible -- are you inside the srun allocation (compute node), not the login node?"; exit 1; }
module load cuda 2>/dev/null || module load cuda-12.1 2>/dev/null || echo "(no cuda module; relying on system nvcc)"

# --- isolated env on the compute node, built once and cached in the bundle dir ---
VENV="$BUNDLE/gsenv"
if [ ! -d "$VENV" ]; then
  python3 -m venv "$VENV"; source "$VENV/bin/activate"
  pip install --upgrade pip wheel
  pip install torch --index-url https://download.pytorch.org/whl/cu121   # cu121 -> match 'module avail cuda' (cu124/cu118)
  pip install gsplat numpy scipy opencv-python-headless
else
  source "$VENV/bin/activate"
fi
python -c "import torch,gsplat; print('torch',torch.__version__,'cuda',torch.cuda.is_available(),'gsplat',gsplat.__version__)"

python "$HERE/gs.py" train --bundle "$BUNDLE" --iters 30000 "${@:2}"
echo "== done: $BUNDLE/rendered_depth.npz  (scp back to the Mac, then twin_detect.py --extdepth) =="

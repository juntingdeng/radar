#!/bin/bash
# CLUSTER train for the generalizable camera->BEV reconstruction (bev_cluster.py) on the interactive-srun model
# (this cluster requests GPUs via `srun --gres`, NOT via sbatch partition/account; the login node is scp/submit only).
#
# Step 0 (once, from the Mac -- ship the scripts + the benchmark; the cluster path needs bev.py + voxel_detector.py + recon.py):
#   scp bev.py voxel_detector.py recon.py  <user>@login-gpu.ece.local.cmu.edu:~/bev_run/
#   scp bev_run.sh      <user>@login-gpu.ece.local.cmu.edu:~/bev_run/
#   rsync -a ~/CMU/Research/mobile_data_local/benchmark_v1_train  <user>@login-gpu.ece.local.cmu.edu:~/gs_bundles/
#        # ~11 G (18k frames; loader.py + the *.json calibs travel INSIDE the folder). rsync so you can resume.
#
# Step 1 (on the login node -- moves you onto a COMPUTE node with a GPU):
#   sinfo -o "%G" | sort -u                       # find the GPU <type>, e.g. gpu:A100:4 -> A100
#   srun --gres=gpu:A100:1 --cpus-per-task=8 --mem=48G --time=08:00:00 --pty bash
#        # (drop ':A100' if your cluster uses plain gpu:1 with no type). H100/A100: ~4-6 h/split; T4/L4: ~16-24 h.
#
# Step 2 (now ON the compute node) -- run the 4 generalization splits (see docs/reconstruction.md "Cluster runbook"):
#   cd ~/bev_run
#   bash bev_run.sh within_day   --arch diffusion --epochs 80 --pretrained
#   bash bev_run.sh within_night --arch diffusion --epochs 80 --pretrained
#   bash bev_run.sh cross_d2n    --arch diffusion --epochs 80 --pretrained
#   bash bev_run.sh cross_n2d    --arch diffusion --epochs 80 --pretrained
#   # add --radar to also condition on the radar anchor; --arch regression for the L1 (non-generative) control.
# (extra args after <split> pass through to bev_cluster.py)
set -euo pipefail
SPLIT="${1:?usage: bash bev_run.sh <within_day|within_night|cross_d2n|cross_n2d> [extra bev_cluster args]}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
ROOT="${BEV_ROOT:-$HOME/gs_bundles/benchmark_v1_train}"

echo "== node: $(hostname)  split: $SPLIT  root: $ROOT =="
nvidia-smi || { echo "NO GPU visible -- are you inside the srun allocation (compute node), not the login node?"; exit 1; }
module load cuda 2>/dev/null || module load cuda-12.1 2>/dev/null || echo "(no cuda module; relying on system nvcc)"

# --- isolated env, built once and cached under ~/bev_run ---
VENV="$HERE/bevenv"
if [ ! -d "$VENV" ]; then
  python3 -m venv "$VENV"; source "$VENV/bin/activate"
  pip install --upgrade pip wheel
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121  # cu121 -> match `module avail cuda` (cu124/cu118)
  pip install numpy opencv-python-headless matplotlib
else
  source "$VENV/bin/activate"
fi
python -c "import torch,torchvision; print('torch',torch.__version__,'cuda',torch.cuda.is_available(),'tv',torchvision.__version__)"
mkdir -p "$HERE/eval_artifacts"

python "$HERE/bev.py" cluster --root "$ROOT" --split "$SPLIT" "${@:2}" 2>&1 | tee "$HERE/bev_${SPLIT}.log"
echo "== done: bev_cluster_${SPLIT}_*.pt + eval_artifacts/bev_cluster_${SPLIT}.npz  (scp back to the Mac) =="

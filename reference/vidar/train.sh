#!/usr/bin/env bash
# Train the original ViDAR (third_party/ViDAR, mmdet3d) on a navis camera rig.
#   reference/vidar/train.sh <rig> <base config, relative to third_party/ViDAR> <gpus> [train.py args]
#   reference/vidar/train.sh front3 projects/configs/vidar_pretrain/nusc_1_8_subset/vidar_1_8_nusc_1future.py 8
# Expects third_party/ViDAR/data -> nuScenes and third_party/ViDAR/pretrained/r101_dcn_fcos3d_pretrain.pth.
set -euo pipefail

REF_ROOT=$(cd "$(dirname "$0")" && pwd)
NAVIS_ROOT=$(cd "$REF_ROOT/../.." && pwd)
VIDAR_ROOT=$NAVIS_ROOT/third_party/ViDAR
RIG=$1; BASE=$2; GPUS=$3; shift 3
NAME=$(basename "$BASE" .py)_$RIG
CFG=$REF_ROOT/vidar_ext/configs/generated/$NAME.py

cd "$VIDAR_ROOT"
export PYTHONPATH=$REF_ROOT:$VIDAR_ROOT:${PYTHONPATH:-}
python "$REF_ROOT/vidar_ext/tools/make_rig_config.py" \
    --base "$BASE" --rig "$NAVIS_ROOT/configs/rigs/$RIG.yaml" --out "$CFG"
./tools/dist_train.sh "$CFG" "$GPUS" --work-dir "$NAVIS_ROOT/outputs/vidar/$NAME" "$@"

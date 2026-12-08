#!/bin/bash
# One Slurm task: for every saved step with index % ntasks == this task's id, prep once, then Blender-render each view.
# Usage: frames_task.sh CASE_DIR [SAMPLES] [VIEWS (comma list: side,top,cavity,fly)] [RES_PCT of 1920x1080, default 100] [TAG for frames<TAG>_<view>]
R=$(cd "$(dirname "$0")" && pwd)   # this render/ folder
PYTHON=${PYTHON:-python3}           # needs numpy, pyvista, h5py (MFC silo reader)
BLENDER=${BLENDER:-blender}         # Blender 4.2 LTS (bundles pyopenvdb)
case=$1; samples=${2:-128}; IFS=, read -ra views <<< "${3:-side}"; res=${4:-100}; tag=${5:-}
steps=($(ls $case/silo_hdf5/p0/*.silo | xargs -n1 basename | sed 's/\.silo//' | sort -n))
n=${#steps[@]}
for v in "${views[@]}"; do mkdir -p $case/frames${tag}_$v; done
for ((i=SLURM_PROCID; i<n; i+=SLURM_NTASKS)); do
  s=${steps[$i]}; todo=()
  for v in "${views[@]}"; do [ -s $(printf "%s/frames%s_%s/f_%04d.png" $case "$tag" $v $i) ] || todo+=($v); done
  [ ${#todo[@]} -eq 0 ] && continue
  $PYTHON $R/prep.py $case $s > /dev/null 2>&1 || { echo "prep failed $s"; continue; }
  frac=$(awk -v i=$i -v n=$n 'BEGIN{print (n>1)? i/(n-1) : 0.5}')
  for v in "${todo[@]}"; do
    $BLENDER -b -t 0 -P $R/blend.py -- $case/blend $s $(printf "%s/frames%s_%s/f_%04d.png" $case "$tag" $v $i) $samples $res $v $frac 2>&1 | grep -E "Saved|Error" | sed "s/^/[$v $s] /"
  done
  rm -f $case/blend/f_$(printf %06d $s).npz $case/blend/s_$(printf %06d $s).png
done

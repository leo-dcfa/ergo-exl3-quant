#!/bin/bash
# Layer-1 MoE inputs for every calibration and eval trace token (CPU, layers 0-1 only), for the GPU quant pilot.
W=$HOME/quant/ergo; M=$HOME/models/Ergo-mxfp8-b6194d88; L=$W/logs/night.log; say(){ echo "$(date '+%F %T') $*" >> $L; }
mkdir -p $W/out/pilot
python3 - <<'PY'
import glob, json, os
W = os.path.expanduser("~/quant/ergo/out")
for f in sorted(glob.glob(W + "/full/cal-p??.json") + glob.glob(W + "/full/eval-p??.json")):
    d = json.load(open(f))
    for mt in d["meta"]:
        mt["split"] = "eval"                       # "eval" = keep this token's per-layer arrays
    json.dump(d, open(W + "/pilot/" + os.path.basename(f), "w"))
PY
say "pilot inputs start"
for n in cal-p00 eval-p00 cal-p01 cal-p02 cal-p03 cal-p04 cal-p05 cal-p06 cal-p07 cal-p08 cal-p09 cal-p10 cal-p11 cal-p12 cal-p13 cal-p14 eval-p01 eval-p02 eval-p03; do
  o=$W/out/pilot/$n; [ -f $o/eval/L01_h.npy ] && [ -f $o/stats_L01.npz ] && continue
  docker rm -f ergo-pilot-in >/dev/null 2>&1
  docker run --rm --name ergo-pilot-in --memory 12g --memory-swap 12g --cpus 8 --network none -u "$(id -u):$(id -g)" -e HOME=/tmp -v $M:/m:ro -v $W:/w nvcr.io/nvidia/pytorch:26.07-py3 \
    python3 /w/ergo_capture.py /m --seqfile /w/out/pilot/$n.json --out /w/out/pilot/$n --threads 8 --upto 2 >> $W/logs/pilot-inputs.log 2>&1
  rc=$?; rm -f $o/x_after_L??.npy $o/eval/L00_* $o/eval/L01_x.npy $o/eval/L01_routed.npy
  say "pilot inputs $n rc=$rc"
done
say "pilot inputs finished"

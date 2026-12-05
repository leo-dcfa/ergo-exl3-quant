#!/bin/bash
# score-stage.sh TAG A B : held-out tokens through layers A..B-1 on this node. Every layer already converted here
# (out/conv/layer_NN.json present) runs quantised, the others with the reference weights. Reads out/score/TAG_xAA.npy
# (not needed for A=0), writes out/score/TAG_xBB.npy.
W=$HOME/quant/ergo; M=$HOME/models/Ergo-mxfp8-b6194d88; T=$1; A=$2; B=$3; AA=$(printf %02d $A); BB=$(printf %02d $B)
mkdir -p $W/out/score
QL=$(for f in $W/out/conv/layer_??.json; do [ -f "$f" ] || continue; n=${f##*layer_}; n=${n%.json}; echo $((10#$n)); done | paste -sd, -)
[ "$4" = none ] && QL=""        # 4th argument "none": this range runs with the reference weights only
EV=$(for i in 00 01 02 03; do printf "/w/seqs/eval-p$i.json "; done)
X=""; [ $A -gt 0 ] && X="--x-in /w/out/score/${T}_x$AA.npy"
sync; echo 1 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null
docker rm -f ergo-score >/dev/null 2>&1
docker run --rm --name ergo-score --gpus all --ipc=host --network none --memory 40g --cpus 4 -u "$(id -u):$(id -g)" -e HOME=/tmp -e USER=quant -e LOGNAME=quant \
  -v $M:/m:ro -v $W:/w --entrypoint python3 exl3-quant:8c593e4e /w/ergo_score.py fwd /m --seqs $EV --layers $A:$B $X --out-x /w/out/score/${T}_x$BB.npy \
  --quant /w/out/conv ${QL:+--quant-layers $QL} > $W/logs/score-$T-$AA.log 2>&1 </dev/null
echo "rc=$? quantised=[$QL]"

#!/bin/bash
# node-stage.sh A B [DUMP_LAYERS]
# On this node: (1) reference forward of layers A..B-1 for the calibration and the held-out tokens (writes x_before_L<B>
# for the next node, and the MoE inputs of DUMP_LAYERS), (2) a quick bit-split measurement on DUMP_LAYERS,
# (3) convert layers A..B-1 with plan.json. Rerunning resumes: finished steps are skipped, the conversion continues
# from its last finished layer.
W=$HOME/quant/ergo; M=$HOME/models/Ergo-mxfp8-b6194d88; L=$W/logs/convert.log; mkdir -p $W/logs $W/out
A=$1; B=$2; D=${3:-}; AA=$(printf %02d $A); BB=$(printf %02d $B)
say(){ echo "$(date '+%F %T') [$A:$B] $*" >> $L; }
CAL=$(for i in 00 01 02 03 04 05 06 07 08 09 10 11 12 13 14; do printf "/w/seqs/cal-p$i.json "; done)
EVAL=$(for i in 00 01 02 03; do printf "/w/seqs/eval-p$i.json "; done)
gpu(){ n=$1; shift; docker rm -f $n >/dev/null 2>&1
  docker run --rm --name $n --gpus all --ipc=host --network none --memory 104g --cpus 6 -u "$(id -u):$(id -g)" -e HOME=/tmp \
    -v $M:/m:ro -v $W:/w --entrypoint python3 exl3-quant:8c593e4e "$@" </dev/null; }
for s in cal eval; do
  o=$W/out/fwd-$s; [ -f $o/x_before_L$BB.npy ] && continue
  [ $s = cal ] && Q="$CAL" || Q="$EVAL"; X=""; [ $A -gt 0 ] && X="--x-in /w/out/fwd-$s/x_before_L$AA.npy"
  gpu ergo-fwd /w/ergo_convert.py /m --seqs $Q --out /w/out/fwd-$s --layers $A:$B $X --save-x $B ${D:+--dump $D} >> $W/logs/fwd-$s-$AA.log 2>&1
  say "forward $s rc=$?"
done
[ -f $W/out/fwd-cal/x_before_L$BB.npy ] && [ -f $W/out/fwd-eval/x_before_L$BB.npy ] && touch $W/out/fwd-done-$BB
for l in $(echo $D | tr ',' ' '); do
  LL=$(printf %02d $l); [ -f $W/out/pilot-L$LL.txt ] && continue
  rm -f $W/out/pilot-L$LL.jsonl
  gpu ergo-pilot /w/ergo_quant_pilot.py /m --meta /m --cal /w/out/fwd-cal --held /w/out/fwd-eval --layer $l --experts 8 --bits 2,3,4 \
    --hess routed --tag stock --out /w/out/pilot-L$LL.jsonl > $W/logs/pilot-L$LL.log 2>&1
  rc=$?
  docker run --rm --network none -u "$(id -u):$(id -g)" -e HOME=/tmp -v $W:/w --entrypoint python3 exl3-quant:8c593e4e \
    /w/pilot_summary.py /w/out/pilot-L$LL.jsonl </dev/null 2>/dev/null | grep -v -E "^$|==|NVIDIA|PyTorch|docker|https|insufficient|Use the" > $W/out/pilot-L$LL.txt
  say "pilot layer $l rc=$rc"
done
X=""; [ $A -gt 0 ] && X="--x-in /w/out/fwd-cal/x_before_L$AA.npy"
for try in 1 2 3; do
  gpu ergo-convert /w/ergo_convert.py /m --seqs $CAL --out /w/out/conv --layers $A:$B $X --plan /w/plan.json >> $W/logs/conv-$AA.log 2>&1
  rc=$?; say "convert try $try rc=$rc"; [ $rc = 0 ] && break; sleep 30
done
say "stage finished rc=$rc"

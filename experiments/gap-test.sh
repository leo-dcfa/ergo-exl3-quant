#!/bin/bash
# (1) Layer 32 as converted: error of the hidden state on tokens it was calibrated on vs held-out tokens.
# (2) Layer 41: does a regularised Hessian (all-token blend, or heavier damping) generalise better than each expert's own?
W=$HOME/quant/ergo; M=$HOME/models/Ergo-mxfp8-b6194d88; L=$W/logs/gap-test.log; say(){ echo "$(date '+%F %T') $*" >> $L; }
gpu(){ n=$1; shift; docker run --rm --name $n --gpus all --ipc=host --network none --memory 40g --cpus 4 -u "$(id -u):$(id -g)" -e HOME=/tmp -e USER=quant -e LOGNAME=quant \
  -v $M:/m:ro -v $W:/w --entrypoint python3 exl3-quant:8c593e4e "$@" </dev/null; }
sync; echo 1 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null
EV=$(for i in 00 01 02 03; do printf "/w/seqs/eval-p$i.json "; done)
gpu ergo-diag /w/ergo_diag.py /m --seqs /w/seqs/cal-p00.json /w/seqs/cal-p01.json --x-in /w/out/fwd-cal/x_before_L32.npy --quant /w/out/conv --layer 32 > $W/logs/diag-32-cal.log 2>&1; say "diag cal rc=$?"
gpu ergo-diag /w/ergo_diag.py /m --seqs $EV --x-in /w/out/fwd-eval/x_before_L32.npy --quant /w/out/conv --layer 32 > $W/logs/diag-32-eval.log 2>&1; say "diag eval rc=$?"
P="/w/ergo_quant_pilot.py /m --meta /m --cal /w/out/fwd-cal --held /w/out/fwd-eval --layer 41 --experts 8"
rm -f $W/out/gap-L41-*.jsonl
gpu ergo-pilot $P --bits 2,3 --hess-k 3 --hess routed,blend0.5,blend0.2,shared --tag stock --out /w/out/gap-L41-hess.jsonl > $W/logs/gap-L41-hess.log 2>&1; say "hess variants rc=$?"
for sg in 0.25 1.0 4.0; do
  gpu ergo-pilot $P --bits 3 --hess routed --sigma-reg $sg --tag sigma$sg --out /w/out/gap-L41-sigma$sg.jsonl > $W/logs/gap-L41-sigma$sg.log 2>&1; say "sigma $sg rc=$?"
done
say "gap test finished"

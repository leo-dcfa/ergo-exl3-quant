#!/bin/bash
# Does calibrating a layer on the QUANTISED stream (as the stock converter does) beat calibrating it on the original
# stream (as our parallel conversion did)? Layers 32-35 on node 0, same bits (up 3 / down 2), two variants:
#   par = the four files from the finished conversion;  seq = layer 32 as is, 33-35 requantised one after another,
#   each on calibration tokens that passed through the quantised layers before it.
# Scored on the held-out traces: hidden-state error after layer 35, and whole-model KL with layers 36-63 original.
A=node0; D=node2; L=$HOME/quant/logs/ergo-exp-seq.log; say(){ echo "$(date '+%F %T') $*" >> $L; }
ssh -n -o BatchMode=yes $A 'mkdir -p ~/quant/ergo/out/exp-par ~/quant/ergo/out/exp-seq'
for n in 32 33 34 35; do for e in json safetensors; do
  ssh -n -o BatchMode=yes $D "cat ~/quant/ergo/out/conv/layer_$n.$e" | ssh -o BatchMode=yes $A "cat > ~/quant/ergo/out/exp-par/layer_$n.$e"
done; done
say "copied: $(ssh -n -o BatchMode=yes $A 'du -sh ~/quant/ergo/out/exp-par | cut -f1; ls ~/quant/ergo/out/exp-par | wc -l' | tr '\n' ' ')"
ssh -o BatchMode=yes -o ServerAliveInterval=30 $A 'bash -s' <<'EOS'
W=$HOME/quant/ergo; M=$HOME/models/Ergo-mxfp8-b6194d88; LG=$W/logs/exp-seq.log; : > $LG
CAL=$(for i in 00 01 02 03 04 05 06 07 08 09 10 11 12 13 14; do printf "/w/seqs/cal-p$i.json "; done)
EV=$(for i in 00 01 02 03; do printf "/w/seqs/eval-p$i.json "; done)
gpu(){ sync; echo 1 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null; docker rm -f ergo-exp >/dev/null 2>&1
  docker run --rm --name ergo-exp --gpus all --ipc=host --network none --memory 100g --cpus 6 -u "$(id -u):$(id -g)" -e HOME=/tmp -e USER=quant -e LOGNAME=quant \
    -v $M:/m:ro -v $W:/w --entrypoint python3 exl3-quant:8c593e4e "$@" </dev/null >> $LG 2>&1; echo "$(date +%T) rc=$? $2 $3 $(echo "$@" | grep -o -- "--layers [0-9:]*")" >> $LG; }
score(){ V=$1
  gpu /w/ergo_score.py fwd /m --seqs $EV --layers 32:36 --x-in /w/out/score/x32_ref.npy --out-x /w/out/exp/x36_$V.npy ${2:+--quant /w/out/exp-$V --quant-layers 32,33,34,35}
  [ -z "$2" ] && return
  gpu /w/ergo_score.py fwd /m --seqs $EV --layers 36:64 --x-in /w/out/exp/x36_$V.npy --out-x /w/out/exp/x64_seq4_$V.npy
  gpu /w/ergo_score.py kl /m --seqs $EV --ref /w/out/score/x64_ref.npy --test /w/out/exp/x64_seq4_$V.npy --json /w/out/exp/kl_seq4_$V.json
  gpu -c "
import numpy as np, json
r = np.load('/w/out/exp/x36_ref.npy'); t = np.load('/w/out/exp/x36_$V.npy')
e = np.linalg.norm((t - r).astype(np.float64), axis=1) / np.linalg.norm(r.astype(np.float64), axis=1)
json.dump({'mean': float(e.mean()), 'median': float(np.median(e)), 'p99': float(np.quantile(e, .99))}, open('/w/out/exp/h36_$V.json', 'w'))"
  rm -f $W/out/exp/x64_seq4_$V.npy $W/out/exp/x36_$V.npy; }
score ref
score par q
ln -f $W/out/exp-par/layer_32.json $W/out/exp-par/layer_32.safetensors $W/out/exp-seq/
X=/w/out/exp/x32_cal.npy
for l in 32 33 34; do n=$((l+1))
  gpu /w/ergo_score.py fwd /m --seqs $CAL --layers $l:$n --x-in $X --out-x /w/out/exp/xq${n}_cal.npy --quant /w/out/exp-seq --quant-layers $l
  [ $l -gt 32 ] && rm -f $W/out/exp/xq${l}_cal.npy
  X=/w/out/exp/xq${n}_cal.npy; rm -rf $W/out/exp-seq-work
  gpu /w/ergo_convert.py /m --seqs $CAL --out /w/out/exp-seq-work --layers $n:$((n+1)) --x-in $X --plan /w/plan.json
  mv $W/out/exp-seq-work/layer_$n.json $W/out/exp-seq-work/layer_$n.safetensors $W/out/exp-seq/ && rm -rf $W/out/exp-seq-work
done
rm -f $W/out/exp/xq35_cal.npy
score seq q
rm -f $W/out/exp/x36_ref.npy
EOS
for v in par seq; do say "$v: hidden error after layer 35 $(ssh -n -o BatchMode=yes $A "cat ~/quant/ergo/out/exp/h36_$v.json 2>/dev/null") | KL $(ssh -n -o BatchMode=yes $A "cat ~/quant/ergo/out/exp/kl_seq4_$v.json 2>/dev/null | tr -d '\n' | cut -c1-250")"; done
say "sequential test finished"

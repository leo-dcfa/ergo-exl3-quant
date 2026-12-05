#!/bin/bash
# After node 0 has finished its own 16 layers: requantise layer 32 there at more bits (and heavier damping) and measure the
# whole-model KL with only that layer quantised, to compare with the 0.030 measured for up 3 / down 2. Head node only.
A=node0; D=node2; L=$HOME/quant/logs/ergo-exp-l32.log; say(){ echo "$(date '+%F %T') $*" >> $L; }
until ssh -n -o BatchMode=yes $A 'grep -q "\[0:16\] stage finished" ~/quant/ergo/logs/convert.log'; do sleep 60; done
say "node 0 is free: $(ssh -n -o BatchMode=yes $A 'tail -1 ~/quant/ergo/logs/convert.log')"
ssh -n -o BatchMode=yes $A 'mkdir -p ~/quant/ergo/out/exp'
ssh -n -o BatchMode=yes $D 'cat ~/quant/ergo/out/fwd-cal/x_before_L32.npy' | ssh -o BatchMode=yes $A 'cat > ~/quant/ergo/out/exp/x32_cal.npy'
say "x32 (calibration) on node 0: $(ssh -n -o BatchMode=yes $A 'stat -c %s ~/quant/ergo/out/exp/x32_cal.npy')"
for T in u3d3s1 u4d3s1 u3d3; do
ssh -o BatchMode=yes -o ServerAliveInterval=30 $A 'bash -s' <<EOS
W=\$HOME/quant/ergo; M=\$HOME/models/Ergo-mxfp8-b6194d88
CAL=\$(for i in 00 01 02 03 04 05 06 07 08 09 10 11 12 13 14; do printf "/w/seqs/cal-p\$i.json "; done)
EV=\$(for i in 00 01 02 03; do printf "/w/seqs/eval-p\$i.json "; done)
gpu(){ n=\$1; shift; sync; echo 1 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null; docker rm -f \$n >/dev/null 2>&1
  docker run --rm --name \$n --gpus all --ipc=host --network none --memory 100g --cpus 6 -u "\$(id -u):\$(id -g)" -e HOME=/tmp -e USER=quant -e LOGNAME=quant \
    -v \$M:/m:ro -v \$W:/w --entrypoint python3 exl3-quant:8c593e4e "\$@" </dev/null; }
rm -rf \$W/out/exp-$T
gpu ergo-exp /w/ergo_convert.py /m --seqs \$CAL --out /w/out/exp-$T --layers 32:33 --x-in /w/out/exp/x32_cal.npy --plan /w/plan-exp-$T.json > \$W/logs/exp-$T.log 2>&1
rm -f \$W/out/exp-$T/x_ck_L32.npy
gpu ergo-exp /w/ergo_score.py fwd /m --seqs \$EV --layers 32:64 --x-in /w/out/score/x32_ref.npy --out-x /w/out/exp/x64_$T.npy --quant /w/out/exp-$T --quant-layers 32 >> \$W/logs/exp-$T.log 2>&1
gpu ergo-exp /w/ergo_score.py kl /m --seqs \$EV --ref /w/out/score/x64_ref.npy --test /w/out/exp/x64_$T.npy --json /w/out/exp/kl_$T.json >> \$W/logs/exp-$T.log 2>&1
EOS
say "layer 32 at $T: $(ssh -n -o BatchMode=yes $A "cat ~/quant/ergo/out/exp/kl_$T.json 2>/dev/null | tr -d '\n' | cut -c1-300")"
done
say "experiments finished"

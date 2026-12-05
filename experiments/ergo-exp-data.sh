#!/bin/bash
# Does more calibration data help? Layer 32 again at the same bits (up 3 / down 2) with half and with a quarter of the
# calibration tokens, each scored alone on the held-out traces (full data gave KL 0.0302). Runs on node 0; head node only.
A=node0; L=$HOME/quant/logs/ergo-exp-data.log; say(){ echo "$(date '+%F %T') $*" >> $L; }
for T in half:07 quarter:04; do N=${T#*:}; T=${T%:*}
ssh -o BatchMode=yes -o ServerAliveInterval=30 $A 'bash -s' <<EOS
W=\$HOME/quant/ergo; M=\$HOME/models/Ergo-mxfp8-b6194d88; LG=\$W/logs/exp-data-$T.log; : > \$LG
CAL=\$(for i in \$(seq -f %02g 0 \$((10#$N - 1))); do printf "/w/seqs/cal-p\$i.json "; done)
EV=\$(for i in 00 01 02 03; do printf "/w/seqs/eval-p\$i.json "; done)
gpu(){ sync; echo 1 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null; docker rm -f ergo-exp >/dev/null 2>&1
  docker run --rm --name ergo-exp --gpus all --ipc=host --network none --memory 100g --cpus 6 -u "\$(id -u):\$(id -g)" -e HOME=/tmp -e USER=quant -e LOGNAME=quant \
    -v \$M:/m:ro -v \$W:/w --entrypoint python3 exl3-quant:8c593e4e "\$@" </dev/null >> \$LG 2>&1; }
gpu -c "
import json, sys, numpy as np
n = sum(len(s) for f in sys.argv[1:] for s in json.load(open(f))['seqs'])
x = np.load('/w/out/exp/x32_cal.npy', mmap_mode='r'); np.save('/w/out/exp/x32_cal_$T.npy', np.ascontiguousarray(x[:n])); print('rows', n, 'of', x.shape[0])" \$CAL
rm -rf \$W/out/exp-data-$T
gpu /w/ergo_convert.py /m --seqs \$CAL --out /w/out/exp-data-$T --layers 32:33 --x-in /w/out/exp/x32_cal_$T.npy --plan /w/plan.json
rm -f \$W/out/exp-data-$T/x_ck_L32.npy \$W/out/exp-data-$T/x_before_L33.npy \$W/out/exp/x32_cal_$T.npy
gpu /w/ergo_score.py fwd /m --seqs \$EV --layers 32:64 --x-in /w/out/score/x32_ref.npy --out-x /w/out/exp/x64_data_$T.npy --quant /w/out/exp-data-$T --quant-layers 32
gpu /w/ergo_score.py kl /m --seqs \$EV --ref /w/out/score/x64_ref.npy --test /w/out/exp/x64_data_$T.npy --json /w/out/exp/kl_data_$T.json
rm -f \$W/out/exp/x64_data_$T.npy
EOS
say "layer 32 with $T of the calibration data: $(ssh -n -o BatchMode=yes $A "grep -h '^rows' ~/quant/ergo/logs/exp-data-$T.log; cat ~/quant/ergo/out/exp/kl_data_$T.json 2>/dev/null | tr -d '\n' | cut -c1-260; grep -c 'trying fallback' ~/quant/ergo/logs/exp-data-$T.log" | tr '\n' ' ')"
done
say "data test finished"

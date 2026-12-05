#!/bin/bash
# ergo-score-relay.sh TAG : whole-model score on the held-out traces with every layer converted so far quantised and the
# rest reference. Head node only. Result: ~/quant/logs/ergo-score-TAG.json (also on node 0, out/score/TAG_kl.json).
T=$1; L=$HOME/quant/logs/ergo-score-relay.log; say(){ echo "$(date '+%F %T') [$T] $*" >> $L; }
N=(node0 node1 node2 local); A=(0 16 32 48); B=(16 32 48 64)
on(){ if [ "$1" = local ]; then bash -c "$2" </dev/null; else ssh -n -o BatchMode=yes -o ServerAliveInterval=30 "$1" "$2"; fi; }
pull(){ if [ "$1" = local ]; then cat $HOME/$2; else ssh -n -o BatchMode=yes "$1" "cat \$HOME/$2"; fi; }
push(){ if [ "$1" = local ]; then mkdir -p $(dirname $HOME/$2); cat > $HOME/$2; else ssh -o BatchMode=yes "$1" "mkdir -p \$(dirname \$HOME/$2); cat > \$HOME/$2"; fi; }
for i in 0 1 2 3; do
  n=${N[$i]}; b=$(printf %02d ${B[$i]})
  say "layers ${A[$i]}-$((${B[$i]}-1)) on $n: $(on $n "bash \$HOME/quant/ergo/score-stage.sh $T ${A[$i]} ${B[$i]}" | tail -1)"
  nx=${N[$(( (i+1) % 4 ))]}; f=quant/ergo/out/score/${T}_x$b.npy
  pull $n $f | push $nx $f
  on $n "rm -f \$HOME/$f \$HOME/quant/ergo/out/score/${T}_x$(printf %02d ${A[$i]}).npy"
done
ssh -o BatchMode=yes -o ServerAliveInterval=30 node0 'bash -s' <<EOS
W=\$HOME/quant/ergo; M=\$HOME/models/Ergo-mxfp8-b6194d88
EV=\$(for i in 00 01 02 03; do printf "/w/seqs/eval-p\$i.json "; done)
sync; echo 1 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null
docker run --rm --name ergo-score --gpus all --ipc=host --network none --memory 40g --cpus 4 -u "\$(id -u):\$(id -g)" -e HOME=/tmp -e USER=quant -e LOGNAME=quant \
  -v \$M:/m:ro -v \$W:/w --entrypoint python3 exl3-quant:8c593e4e /w/ergo_score.py kl /m --seqs \$EV --ref /w/out/score/x64_ref.npy --test /w/out/score/${T}_x64.npy \
  --json /w/out/score/${T}_kl.json > \$W/logs/score-$T-kl.log 2>&1 </dev/null
EOS
ssh -n -o BatchMode=yes node0 "cat \$HOME/quant/ergo/out/score/${T}_kl.json" > $HOME/quant/logs/ergo-score-$T.json
say "result: $(tr -d '\n' < $HOME/quant/logs/ergo-score-$T.json | cut -c1-360)"
say "finished"

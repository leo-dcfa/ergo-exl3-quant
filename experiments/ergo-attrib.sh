#!/bin/bash
# ergo-attrib.sh : which quarter of the model costs the most? Four whole-model scores on the held-out traces, each with only
# one node's 16 layers quantised and the other 48 reference. Head node only. Results: ~/quant/logs/ergo-score-onlyK.json
L=$HOME/quant/logs/ergo-score-relay.log
N=(node0 node1 node2 local); A=(0 16 32 48); B=(16 32 48 64)
on(){ if [ "$1" = local ]; then bash -c "$2" </dev/null; else ssh -n -o BatchMode=yes -o ServerAliveInterval=30 "$1" "$2"; fi; }
pull(){ if [ "$1" = local ]; then cat $HOME/$2; else ssh -n -o BatchMode=yes "$1" "cat \$HOME/$2"; fi; }
push(){ if [ "$1" = local ]; then mkdir -p $(dirname $HOME/$2); cat > $HOME/$2; else ssh -o BatchMode=yes "$1" "mkdir -p \$(dirname \$HOME/$2); cat > \$HOME/$2"; fi; }
for k in 3 2 1 0; do
  T=only$k; say(){ echo "$(date '+%F %T') [$T] $*" >> $L; }
  # the reference state entering range k is already on node k (out/fwd-eval)
  [ $k -gt 0 ] && on ${N[$k]} "mkdir -p \$HOME/quant/ergo/out/score && ln -sf ../fwd-eval/x_before_L${A[$k]}.npy \$HOME/quant/ergo/out/score/${T}_x$(printf %02d ${A[$k]}).npy"
  for i in $(seq $k 3); do
    n=${N[$i]}; b=$(printf %02d ${B[$i]}); q=none; [ $i = $k ] && q=all
    say "layers ${A[$i]}-$((${B[$i]}-1)) on $n ($q): $(on $n "bash \$HOME/quant/ergo/score-stage.sh $T ${A[$i]} ${B[$i]} $q" | tail -1 | cut -c1-40)"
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
rm -f \$W/out/score/${T}_x64.npy
EOS
  ssh -n -o BatchMode=yes node0 "cat \$HOME/quant/ergo/out/score/${T}_kl.json" > $HOME/quant/logs/ergo-score-$T.json
  say "result: $(tr -d '\n' < $HOME/quant/logs/ergo-score-$T.json | cut -c1-300)"
done
echo "$(date '+%F %T') [attrib] finished" >> $L

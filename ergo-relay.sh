#!/bin/bash
# Runs on the head node (the only one holding keys to the others). Starts each node's stage in ring order and carries the
# reference state x_before_L<B> (calibration + held-out) from the node that produced it to the next one.
L=$HOME/quant/logs/ergo-relay.log; say(){ echo "$(date '+%F %T') $*" >> $L; }
N=(node0 node1 node2 local); A=(0 16 32 48); B=(16 32 48 64); D=("" "20" "33,41" "57")
on(){ if [ "$1" = local ]; then bash -c "$2"; else ssh -n -o BatchMode=yes -o ServerAliveInterval=30 "$1" "$2"; fi; }
for i in 0 1 2 3; do
  n=${N[$i]}; b=$(printf %02d ${B[$i]})
  on $n "nohup setsid bash \$HOME/quant/ergo/node-stage.sh ${A[$i]} ${B[$i]} ${D[$i]} >/dev/null 2>&1 < /dev/null & disown"
  say "stage ${A[$i]}:${B[$i]} started on $n"
  [ $i = 3 ] && break
  until on $n "test -f \$HOME/quant/ergo/out/fwd-done-$b"; do sleep 20; done
  nx=${N[$((i+1))]}
  if [ $i = 0 ]; then
    until grep -q "fanout finished" $HOME/quant/logs/ergo-fanout.log; do sleep 30; done
    v=$(grep verify $HOME/quant/logs/ergo-fanout.log | tr '\n' ' '); say "weight copies: $v"
    if [ "$(grep -c 'verify checked 16 bad 0' $HOME/quant/logs/ergo-fanout.log)" != 3 ]; then say "STOP: a weight copy did not verify"; exit 1; fi
  fi
  for s in cal eval; do
    f=quant/ergo/out/fwd-$s/x_before_L$b.npy
    if [ "$nx" = local ]; then mkdir -p $HOME/quant/ergo/out/fwd-$s; ssh -n -o BatchMode=yes $n "cat \$HOME/$f" > $HOME/$f.part && mv $HOME/$f.part $HOME/$f
    else ssh -n -o BatchMode=yes $n "cat \$HOME/$f" | ssh -o BatchMode=yes $nx "mkdir -p \$HOME/quant/ergo/out/fwd-$s && cat > \$HOME/$f.part && mv \$HOME/$f.part \$HOME/$f"; fi
    say "x_before_L$b ($s) $n -> $nx rc=${PIPESTATUS[*]} size $(on $nx "stat -c %s \$HOME/$f")"
  done
done
say "relay finished: all four stages started"

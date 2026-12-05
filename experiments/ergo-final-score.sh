#!/bin/bash
# When all four ranges are converted: score the whole quantised model on the held-out traces. Head node only.
L=$HOME/quant/logs/ergo-score-relay.log
fin(){ if [ "$1" = local ]; then grep -c "stage finished rc=0" $HOME/quant/ergo/logs/convert.log; else ssh -n -o BatchMode=yes $1 'grep -c "stage finished rc=0" ~/quant/ergo/logs/convert.log'; fi; }
until [ "$(fin node0)" -ge 1 ] && [ "$(fin node1)" -ge 1 ] && [ "$(fin node2)" -ge 1 ] && [ "$(fin local)" -ge 1 ]; do sleep 120; done
echo "$(date '+%F %T') [final] all four ranges converted" >> $L
bash $HOME/quant/ergo-score-relay.sh final

#!/bin/bash
# pilot-one.sh LAYER : the quick bit-split measurement on one layer whose inputs are already in out/fwd-cal and out/fwd-eval
W=$HOME/quant/ergo; M=$HOME/models/Ergo-mxfp8-b6194d88; l=$1; LL=$(printf %02d $l)
rm -f $W/out/pilot-L$LL.jsonl $W/out/pilot-L$LL.txt
docker run --rm --name ergo-pilot --gpus all --ipc=host --network none --memory 40g --cpus 4 -u "$(id -u):$(id -g)" -e HOME=/tmp -e USER=quant -e LOGNAME=quant \
  -v $M:/m:ro -v $W:/w --entrypoint python3 exl3-quant:8c593e4e /w/ergo_quant_pilot.py /m --meta /m --cal /w/out/fwd-cal --held /w/out/fwd-eval --layer $l --experts 8 --bits 2,3,4 \
  --hess routed --tag stock --out /w/out/pilot-L$LL.jsonl > $W/logs/pilot-L$LL.log 2>&1 </dev/null
rc=$?
docker run --rm --network none -u "$(id -u):$(id -g)" -e HOME=/tmp -e USER=quant -e LOGNAME=quant -v $W:/w --entrypoint python3 exl3-quant:8c593e4e \
  /w/pilot_summary.py /w/out/pilot-L$LL.jsonl </dev/null 2>/dev/null | grep -v -E "^$|==|NVIDIA|PyTorch|docker|https|insufficient|Use the" > $W/out/pilot-L$LL.txt
echo "$(date '+%F %T') pilot-one layer $l rc=$rc" >> $W/logs/convert.log

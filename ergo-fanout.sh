#!/bin/bash
# Give each node the MXFP8 shards of the 16 layers it will convert (node 0, which holds the full download, keeps 0-15). Relayed through this head node,
# because only the head holds keys to the others. Every copied shard is checked against the Hub's sha256.
A=node0; D=models/Ergo-mxfp8-b6194d88; L=$HOME/quant/logs/ergo-fanout.log; say(){ echo "$(date '+%F %T') $*" >> $L; }
small="config.json model.safetensors.index.json LICENSE.md tokenizer.json tokenizer_config.json chat_template.jinja generation_config.json"
scp -q -o BatchMode=yes $A:quant/ergo/mxfp8-manifest.json $HOME/quant/ergo-mxfp8-manifest.json </dev/null
files(){ for i in $(seq $1 $2); do printf "model-%05d-of-00065.safetensors " $i; done; }
check='import json,sys,hashlib,os
m=json.load(open(sys.argv[1])); m=m.get("files",m); bad=0
for f in sys.argv[3:]:
    h=hashlib.sha256()
    with open(os.path.join(sys.argv[2],f),"rb") as fh:
        for b in iter(lambda: fh.read(1<<24), b""): h.update(b)
    e=m[f]; e=e.get("sha256") if isinstance(e,dict) else e
    if h.hexdigest()!=e: bad+=1; print("MISMATCH",f)
print("checked",len(sys.argv)-3,"bad",bad)'
to_node(){ node=$1; a=$2; b=$3
  say "$node: copy shards $a-$b"
  ssh -n -o BatchMode=yes $A "cd $D && tar cf - $small $(files $a $b)" | ssh -o BatchMode=yes $node "mkdir -p ~/$D && tar xf - -C ~/$D"
  say "$node: copy rc=${PIPESTATUS[*]}"
  scp -q -o BatchMode=yes $HOME/quant/ergo-mxfp8-manifest.json $node:quant/ergo-mxfp8-manifest.json </dev/null
  r=$(ssh -n -o BatchMode=yes $node "mkdir -p ~/quant; python3 -c '$check' ~/quant/ergo-mxfp8-manifest.json ~/$D $(files $a $b)" 2>&1 | tail -2 | tr '\n' ' ')
  say "$node: verify $r"; }
mkdir -p $HOME/quant/logs $HOME/$D
to_node node1 18 33 &
to_node node2 34 49 &
( say "head: copy shards 50-65"; for f in $small $(files 50 65); do rsync -a --inplace -e "ssh -o BatchMode=yes" $A:$D/$f $HOME/$D/ </dev/null; done; say "head: copy rc=$?"
  r=$(python3 -c "$check" $HOME/quant/ergo-mxfp8-manifest.json $HOME/$D $(files 50 65) 2>&1 | tail -2 | tr '\n' ' '); say "head: verify $r" ) &
wait; say "fanout finished"

"""Optional frozen-backbone TRAIN outputs for correctness/harmful-risk heads.

No backbone training and no validation/test fitting. Full-sketch predictions
are used only to construct training targets, never as a prefix input feature.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from load_transformer import FRACTIONS, ROOT, load_transformer
from qd.common import load_config
from qd.data import build_cache,load_meta,load_split,prefix_lengths


def target_labels(logits,labels):
    predictions=logits.argmax(-1)
    correctness=predictions==labels[:,None]
    harmful=correctness[:,-1,None]&~correctness
    return correctness,harmful


@torch.inference_mode()
def export_split(model,metadata,split,indices,output,batch_size=256,log_every=20):
    output=Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new empty output directory; partial arrays are not treated as complete")
    output.mkdir(parents=True,exist_ok=True)
    count=len(indices)
    if count<1 or batch_size<1:
        raise ValueError("Need at least one sample and a positive batch size")
    arrays={name:np.lib.format.open_memmap(output/(name+".npy"),mode="w+",dtype=dtype,shape=shape)
            for name,dtype,shape in (
                ("logits",np.float32,(count,10,len(metadata["classes"]))),
                ("labels",np.int64,(count,)),("lengths",np.int64,(count,)),
                ("target_correctness",np.uint8,(count,10)),("target_harmful",np.uint8,(count,10)))}
    np.save(output/"indices.npy",np.asarray(indices,dtype=np.int64))
    np.save(output/"fractions.npy",np.asarray(FRACTIONS,dtype=np.float64))
    device=next(model.parameters()).device
    model.eval().requires_grad_(False)
    for start in range(0,count,batch_size):
        end=min(start+batch_size,count)
        selected=torch.as_tensor(indices[start:end],dtype=torch.long,device=split.points.device)
        points,lengths,labels=split.batch(selected)
        points,lengths,labels=points.to(device),lengths.to(device),labels.to(device)
        all_logits=model(points).float()
        readout=prefix_lengths(lengths,FRACTIONS)-1
        logits=all_logits[torch.arange(end-start,device=device)[:,None],readout]
        correctness,harmful=target_labels(logits,labels)
        arrays["logits"][start:end]=logits.cpu().numpy()
        arrays["labels"][start:end]=labels.cpu().numpy()
        arrays["lengths"][start:end]=lengths.cpu().numpy()
        arrays["target_correctness"][start:end]=correctness.cpu().numpy()
        arrays["target_harmful"][start:end]=harmful.cpu().numpy()
        if ((start//batch_size)+1)%log_every==0 or end==count:
            for array in arrays.values():
                array.flush()
            print(f"train traces {end:,}/{count:,}",flush=True)
    for array in arrays.values():
        array.flush()
    del arrays
    manifest={"completed":True,"split":"train","n":count,"classes":metadata["classes"],
              "scale":metadata["scale"],"checkpoint":metadata["checkpoint"],
              "checkpoint_sha256":hashlib.sha256(Path(metadata["checkpoint"]).read_bytes()).hexdigest(),
              "torch":str(torch.__version__),"device":str(device),"precision":"FP32",
              "extraction_batch_size":batch_size,"backbone_frozen":True,
              "execution":"One causal full forward, gather valid prefixes; training-feature extraction, not a batch-one latency benchmark",
              "targets":{"correctness":"I(prefix_pred == y)","harmful":"I(full_pred == y and prefix_pred != y)"},
              "scope":"Train outputs are in-sample for the backbone. Validate new heads separately; full prediction/targets are not prefix input features."}
    (output/"meta.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    return manifest


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--checkpoint",type=Path,default=ROOT/"models/baseline_best.pt")
    parser.add_argument("--config",type=Path,default=ROOT/"configs/agc_kd_20cls.yaml")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--batch-size",type=int,default=256)
    parser.add_argument("--limit",type=int)
    parser.add_argument("--seed",type=int,default=0)
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    cfg=load_config(str(args.config))
    cache=build_cache(cfg["data"])
    data_meta=load_meta(cache)
    model,metadata=load_transformer(args.checkpoint,args.device)
    if metadata["classes"]!=data_meta["classes"] or abs(metadata["scale"]-data_meta["scale"])>1e-10:
        raise RuntimeError("Class order or normalization differs from the checkpoint")
    split=load_split(cache,"train")
    if args.limit is not None:
        if not 0<args.limit<=len(split):
            raise ValueError("Invalid --limit")
        # Cache is class-grouped: a leading slice would contain just early classes.
        indices=np.sort(np.random.default_rng(args.seed).choice(len(split),args.limit,replace=False))
    else:
        indices=np.arange(len(split))
    result=export_split(model,metadata,split,indices,args.output,args.batch_size)
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    main()

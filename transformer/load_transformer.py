"""Portable inference for the frozen QuickDraw Transformer handoff."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from qd.models.transformer import TransformerClassifier

ROOT=Path(__file__).resolve().parent
FRACTIONS=[i/10 for i in range(1,11)]


def load_transformer(checkpoint=None,device="cpu",freeze=True):
    checkpoint=Path(checkpoint) if checkpoint is not None else ROOT/"models/baseline_best.pt"
    saved=torch.load(checkpoint,map_location="cpu",weights_only=True)
    options=dict(saved["config"]["model"])
    if options.pop("type","transformer")!="transformer":
        raise ValueError("Expected a Transformer checkpoint")
    model=TransformerClassifier(n_classes=len(saved["classes"]),**options).to(device)
    model.load_state_dict(saved["model"],strict=True)
    model.eval()
    if freeze:
        model.requires_grad_(False)
    metadata={"classes":saved["classes"],"scale":float(saved["scale"]),"epoch":saved["epoch"],
              "model_config":saved["config"]["model"],"arm":saved.get("arm"),"checkpoint":str(checkpoint)}
    return model,metadata


def normalize_stroke3(points,scale):
    points=torch.as_tensor(points,dtype=torch.float32).clone()
    if points.ndim!=2 or points.shape[1]!=3 or len(points)==0 or not torch.isfinite(points).all():
        raise ValueError("Expected finite, unpadded stroke-3 [N,3], N>=1")
    if scale<=0:
        raise ValueError("Invalid scale")
    points[:,:2]/=scale
    return points


@torch.no_grad()
def predict_prefixes(model,metadata,stroke3,fractions=FRACTIONS):
    """Exact observation-grid recomputation; model never receives future points."""
    device=next(model.parameters()).device
    points=normalize_stroke3(stroke3,metadata["scale"]).to(device)
    n=len(points)
    if n>metadata["model_config"]["max_len"]:
        raise ValueError("Sketch exceeds the configured range; do not silently truncate")
    f=torch.as_tensor(fractions,dtype=torch.float64)
    if torch.any(f<=0) or torch.any(f>1):
        raise ValueError("Observation fractions must lie in (0,1]")
    observations=torch.ceil(n*f-1e-9).long().clamp(min=1,max=n)
    outputs=[]
    previous=-1
    model.eval()
    for end in observations.tolist():
        if end!=previous:
            logits=model(points[None,:end],last_only=True)[0]
            previous=end
        outputs.append(logits.cpu())
    logits=torch.stack(outputs)
    probabilities=logits.float().softmax(-1)
    confidence,prediction=probabilities.max(-1)
    return {"fractions":f,"observations":observations,"logits":logits,"probabilities":probabilities,
            "confidence":confidence,"predictions":prediction,
            "class_names":[metadata["classes"][index] for index in prediction.tolist()]}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--checkpoint",type=Path,default=ROOT/"models/baseline_best.pt")
    parser.add_argument("--input",type=Path,help="Unpadded raw stroke-3 .npy file [N,3]")
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--smoke-test",action="store_true")
    args=parser.parse_args()
    model,meta=load_transformer(args.checkpoint,args.device)
    if args.smoke_test:
        # Synthetic input checks loading/preprocessing/causality, not accuracy.
        points=torch.zeros(17,3,dtype=torch.int16)
        points[:,0]=torch.arange(17)%5-2
        result=predict_prefixes(model,meta,points)
        assert result["logits"].shape==(10,20)
        assert torch.isfinite(result["logits"]).all()
        assert sum(p.numel() for p in model.parameters())==796436
        print(json.dumps({"status":"PASS","synthetic_input_only":True,"parameters":796436,
                          "epoch":meta["epoch"],"arm":meta["arm"],"frozen":all(not p.requires_grad for p in model.parameters())}))
        return
    if args.input is None:
        parser.error("Provide --input or --smoke-test")
    import numpy as np
    result=predict_prefixes(model,meta,np.load(args.input,allow_pickle=False))
    rows=[{"observation":float(f),"points":int(end),"prediction":name,"confidence":float(c)}
          for f,end,name,c in zip(result["fractions"],result["observations"],result["class_names"],result["confidence"])]
    print(json.dumps(rows,indent=2))


if __name__=="__main__":
    main()

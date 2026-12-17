"""Optional real batch-one costs for frozen B0-B4 policies (default seed 0).

Matrix MAC estimates exclude feature/softmax/sort elementary operations;
wall time includes those operations, score heads, CPU readout and stopping.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from gru_stop.contracts import (FRACTIONS, load_backbone_config, load_config, path,
                                prediction_costs, smoke_config, verify_upstream)
from qd_exp.cache import file_sha256, save_json_atomic


def predict_one(model, head, policy, x, lengths, use_history, mode, device):
    import torch
    from qd.stop_scores import build_features

    thresholds = [float("inf") if v is None else float(v) for v in policy["thresholds"]]
    # K remains ten: one-hot positions and history normalization match training.
    buffer = torch.zeros((1,10,20),device=device,dtype=torch.float32)
    state = model.initial_hidden(device=device) if mode=="stream_chunk" else None
    previous, last_logits, total_ms = 0, None, 0.
    scores = np.full(10,np.nan,dtype=np.float64)
    for t, count in enumerate(lengths):
        count=int(count)
        if device=="cuda":torch.cuda.synchronize()
        started=time.perf_counter()
        if count != previous:
            if mode=="recompute":last_logits=model(x[:,:count],last_only=True)
            else:last_logits,state=model(x[:,previous:count],last_only=True,hidden=state,return_hidden=True)
            previous=count
        probabilities=last_logits.softmax(-1)
        confidence,prediction=probabilities.max(-1)
        if head is None:
            score=confidence.item()
        else:
            buffer[:,t]=last_logits
            features=build_features(buffer,history=use_history)[:,t]
            probability=torch.sigmoid(head(features))[0]
            score=(1.-probability if policy.get("target")=="harmful" else probability).item()
        pred=int(prediction.item())
        stop=score>=thresholds[t] or t==9
        total_ms+=(time.perf_counter()-started)*1000
        scores[t]=score
        if stop:return t,pred,total_ms,scores
    raise RuntimeError("The final observation must terminate")


def run_online(cfg, device="cuda", seed=0, all_seeds=False, limit=None, warmup=100):
    verify_upstream()
    import torch
    from qd_exp.cache import load_checkpoint_model
    from qd_gru.data import load_split
    from qd.stop_scores import ScoreHead

    smoke=bool(cfg.get("smoke_only",False))
    if device!="cuda" and not smoke:
        raise ValueError("Official online measurements require CUDA")
    if limit is not None and limit < 1:raise ValueError("limit must be positive")
    result_dir=path(cfg["out_dir"])/cfg["name"]
    result=json.loads((result_dir/"results.json").read_text())
    if not result.get("completed"):raise ValueError("Complete the B0-B4 study first")
    if cfg["heads"]!=result["config"]["heads"] or cfg["agc"]!=result["config"]["agc"]:
        raise ValueError("Current head/AGC settings differ from the completed frozen study")
    frozen=json.loads((result_dir/"frozen_policies.json").read_text())
    if frozen["fingerprint"]!=result["fingerprint"]:raise ValueError("Policy/result identity mismatch")
    checkpoint=path(cfg["adapter"]["checkpoint"])
    if file_sha256(checkpoint)!=result["backbone_checkpoint_sha256"]:
        raise ValueError("Online checkpoint differs from the frozen study")
    backbone=load_backbone_config(cfg)
    model,_,cache,_=load_checkpoint_model(checkpoint,backbone,device)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    selected=["B0"]
    for cond in ("B1","B2","B3","B4"):
        seeds=cfg["heads"]["seeds"] if all_seeds else [seed]
        if any(s not in cfg["heads"]["seeds"] for s in seeds):raise ValueError("Requested seed was not trained")
        selected.extend(f"{cond}_seed{s}" for s in seeds)
    diagnostic=smoke or limit is not None or device!="cuda"
    run_tag="all_seeds" if all_seeds else f"seed{seed}"
    output=result_dir/(f"online_diagnostic_{run_tag}_n{limit or 'all'}" if diagnostic else "online")
    if not diagnostic:output=output/run_tag
    output.mkdir(parents=True,exist_ok=True)
    source=load_split(cache,"test")
    # Input tensors and state allocation are prepared outside timed intervals.
    report={"protocol":{"device":device,"device_name":torch.cuda.get_device_name() if device=="cuda" else "CPU",
                        "precision":"FP32","batch_size":1,"tf32":False,"smoke_or_subset":diagnostic,
                        "head_seeds":cfg["heads"]["seeds"] if all_seeds else [seed],
                        "features_and_head_in_latency":True,"score_calls":"all visited nominal observation points",
                        "flops":"GRU and score-head matrix MACs, 1 MAC=1 FLOP; excludes feature/softmax/sort/elementwise operations",
                        "latency_excludes":"loading, normalization, input preparation, initial state allocation, warmup",
                        "fingerprint":result["fingerprint"]},"conditions":{}}
    report["completed"]=False
    save_json_atomic(output/"online_measurements.json",report)
    def evaluate(rows, offline, head, pol, history, mode):
        ids=offline["indices"][rows]
        data=source.points[torch.as_tensor(ids,dtype=torch.long)].to(device)
        lengths=np.asarray(offline["n_obs"])[rows]
        out_stop=np.empty(len(rows),dtype=np.int64);out_pred=np.empty_like(out_stop)
        elapsed=np.empty(len(rows));all_scores=np.full((len(rows),10),np.nan)
        for i in range(len(rows)):
            n=int(offline["lengths"][rows[i]])
            x=data[i:i+1,:n].float();x[...,:2]/=source.scale
            stop,pred,ms,scores=predict_one(model,head,pol,x,lengths[i],history,mode,device)
            out_stop[i],out_pred[i],elapsed[i],all_scores[i]=stop,pred,ms,scores
        return out_stop,out_pred,elapsed,all_scores
    with torch.inference_mode(),torch.autocast(device_type=torch.device(device).type,enabled=False):
        for key in selected:
            item=frozen["policies"][key]
            policy=dict(item["policy"])
            if policy.get("fingerprint")!=result["fingerprint"]:raise ValueError("Stale AGC policy")
            head=None;history=False;n_features=0;score_hidden=int(cfg["heads"]["hidden"])
            if key!="B0":
                head_path=path(item["checkpoint_path"])
                expected=item.get("head_sha256") or policy.get("head_sha256")
                if expected and file_sha256(head_path)!=expected:raise ValueError("Score head bytes changed after AGC fitting")
                stored=torch.load(head_path,map_location=device,weights_only=True)
                if stored["fingerprint"]!=result["fingerprint"]:raise ValueError("Stale score-head identity")
                n_features=int(stored["n_features"]);history=bool(stored["history"])
                score_hidden=int(stored["hidden"])
                head=ScoreHead(n_features,int(stored["hidden"])).to(device)
                head.load_state_dict(stored["state_dict"]);head.eval()
                policy["target"]=stored["target"]
            with np.load(result_dir/"records"/f"{key}.npz",allow_pickle=False) as f:
                offline={k:np.array(f[k]) for k in ("indices","stop_index","pred","labels","n_obs","lengths","full_pred")}
            n=min(limit,len(offline["indices"])) if limit else len(offline["indices"])
            rows=np.arange(n)
            measurements={}
            for mode in ("recompute","stream_chunk"):
                warm_rows=np.unique(np.linspace(0,n-1,min(warmup,n),dtype=np.int64))
                evaluate(warm_rows,offline,head,policy,history,mode)
                stops,preds,ms,scores=evaluate(rows,offline,head,policy,history,mode)
                costs=prediction_costs(stops,offline["n_obs"][rows],n_features,score_hidden)
                model_cost=costs["recompute_model_macs" if mode=="recompute" else "stream_model_macs"]
                total_cost=model_cost+costs["score_head_macs"]
                agreement=(stops==offline["stop_index"][rows])&(preds==offline["pred"][rows])
                summary={"n_sketches":n,"stopping_accuracy":float((preds==offline["labels"][rows]).mean()),
                         "mean_earliness":float(FRACTIONS[stops].mean()),
                         "harmful_gap":float(((offline["full_pred"][rows]==offline["labels"][rows])&(preds!=offline["labels"][rows])).mean()),
                         "cumulative_flops_mean":float(total_cost.mean()),"model_macs_mean":float(model_cost.mean()),
                         "score_head_macs_mean":float(costs["score_head_macs"].mean()),
                         "cumulative_latency_ms":{"mean":float(ms.mean()),"median":float(np.median(ms)),"p95":float(np.quantile(ms,.95))},
                         "offline_decision_agreement":float(agreement.mean()),"offline_disagreements":int((~agreement).sum())}
                np.savez_compressed(output/f"{key}_{mode}_records.npz",indices=offline["indices"][rows],labels=offline["labels"][rows],
                                    stop_index=stops,pred=preds,cumulative_latency_ms=ms,cumulative_flops=total_cost,scores=scores)
                measurements[mode]=summary
                print(f"ONLINE {key}/{mode}: {n} sketches, {summary['cumulative_latency_ms']['mean']:.3f} ms, agreement {summary['offline_decision_agreement']:.6f}",flush=True)
            report["conditions"][key]=measurements
            save_json_atomic(output/"online_measurements.json",report)
    report["completed"]=True
    save_json_atomic(output/"online_measurements.json",report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=("baseline","ranking"),default="baseline")
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--all-seeds",action="store_true")
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--limit",type=int)
    p.add_argument("--warmup",type=int,default=100)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    cfg=load_config(f"configs/stop_score_gru_{args.model}.yaml")
    if args.smoke:cfg=smoke_config(cfg)
    import fcntl
    lockfile=path(load_backbone_config(cfg)["train"]["out_dir"])/".gru_experiments.lock"
    lockfile.parent.mkdir(parents=True,exist_ok=True)
    with lockfile.open("a") as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:raise RuntimeError("Another GRU experiment is running") from exc
        run_online(cfg,args.device,args.seed,args.all_seeds,args.limit,args.warmup)


if __name__ == "__main__":
    main()

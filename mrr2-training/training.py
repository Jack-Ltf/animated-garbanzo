"""Training, checkpointing, and held-out evaluation for the three architectures."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from models import make_model


NAMES = ("WTC-MobResNet", "ResNet", "ShuffleNet")
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Config:
    seed: int = 42
    batch_size: int = 512
    epochs: int = 120
    lr: float = 0.001
    weight_decay: float = 0.01
    num_workers: int = 0
    device: str = "cuda"
    warmup_passes: int = 20
    timed_passes: int = 200


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def environment(cfg):
    import matplotlib
    import netCDF4
    import scipy
    return dict(device=cfg.device, device_name=torch.cuda.get_device_name() if cfg.device == "cuda" else platform.processor(),
                torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                cudnn_version=torch.backends.cudnn.version(), python_version=platform.python_version(),
                numpy_version=np.__version__, scipy_version=scipy.__version__,
                netCDF4_version=netCDF4.__version__, matplotlib_version=matplotlib.__version__,
                threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                num_workers=cfg.num_workers, precision="FP32", training_conv_tf32=cfg.device=="cuda",
                latency_tf32=False, layout="channels_last", platform=platform.platform(),
                executable=sys.executable)


def seed_all(cfg):
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if cfg.device == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = cfg.device == "cuda"
    torch.backends.cuda.matmul.allow_tf32 = False


def scores(tp, fp, tn, fn):
    def ratio(a, b):
        return a / b if b else None
    return dict(tp=tp, fp=fp, tn=tn, fn=fn, acc=ratio(tp+tn,tp+fp+tn+fn),
                pod=ratio(tp,tp+fn), far=ratio(fp,tp+fp), csi=ratio(tp,tp+fp+fn))


def predicted_positive(logits):
    return logits.sigmoid() > 0.5


def on_device(data, cfg):
    result = {}
    for name in SPLITS:
        x, y = data[name]
        x = torch.as_tensor(x, dtype=torch.float32)
        y = torch.as_tensor(y, dtype=torch.float32).reshape(-1)
        if x.shape != (len(y), 8, 11, 5) or not len(y):
            raise ValueError(f"{name} has an empty or malformed window array: {x.shape}")
        if not ((y==0)|(y==1)).all() or not torch.isfinite(x).all():
            raise ValueError(f"{name} has invalid preprocessed inputs or labels")
        result[name] = (x.to(cfg.device, memory_format=torch.channels_last), y.to(cfg.device))
    return result


def batches(n, size, generator):
    # Load a vector of shuffled indices at a time. One worker process (the caller).
    order = torch.randperm(n, generator=generator)
    if n < 2:
        raise ValueError("Training batch normalization requires at least two windows")
    # Redistribute the final singleton between the last two batches for BatchNorm1d.
    starts = list(range(0, n, size))
    if len(starts)>1 and n-starts[-1]==1:
        starts[-1] -= 1
    spans = [order[a:b] for a,b in zip(starts, starts[1:]+[n])]
    return DataLoader(spans, batch_size=None, generator=generator, num_workers=0)


@torch.inference_mode()
def evaluate(model, split, size):
    model.eval()
    x, y = split
    totals = torch.zeros(5, dtype=torch.float64, device=x.device)
    for start in range(0, len(x), size):
        target = y[start:start+size]
        logits = model(x[start:start+size])
        loss_sum = nn.functional.binary_cross_entropy_with_logits(logits,target,reduction="sum")
        pos, actual = predicted_positive(logits), target.bool()
        totals += torch.stack([loss_sum.double(), (pos & actual).sum(), (pos & ~actual).sum(),
                               (~pos & ~actual).sum(), (~pos & actual).sum()])
    loss, *counts = totals.tolist()
    if not np.isfinite(loss):
        raise FloatingPointError("Nonfinite BCE on fixed evaluation split")
    return dict(bce=loss/len(x), **scores(*map(int,counts)))


def save_pth(path, payload):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def save_history(folder, rows):
    tmp = folder/"history.csv.tmp"
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]))
        out.writeheader()
        for row in rows:
            out.writerow({k: "NA" if v is None else v for k,v in row.items()})
    tmp.replace(folder/"history.csv")


def load_local(path):
    # Only resume checkpoints generated inside the user's selected run directory.
    return torch.load(path, map_location="cpu", weights_only=False)


def train_model(name, data, folder, cfg, model_factory=make_model):
    seed_all(cfg)
    folder.mkdir(exist_ok=True)
    generator = torch.Generator().manual_seed(cfg.seed)
    model = model_factory(name).to(cfg.device, memory_format=torch.channels_last)
    adam = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(adam, T_max=cfg.epochs, eta_min=0)
    criterion = nn.BCEWithLogitsLoss()
    history, best = [], None
    last = folder/"last.pth"
    if last.exists():
        stored = load_local(last)
        model.load_state_dict(stored["model"])
        adam.load_state_dict(stored["optimizer"])
        cosine.load_state_dict(stored["scheduler"])
        generator.set_state(stored["sampler_rng"])
        torch.set_rng_state(stored["torch_rng"])
        if cfg.device == "cuda":
            torch.cuda.set_rng_state(stored["cuda_rng"])
        random.setstate(stored["python_rng"])
        np.random.set_state(stored["numpy_rng"])
        history, best = stored["history"], stored["best"]
        save_history(folder, history)
        if best is not None:
            save_pth(folder/"best.pth", best)
        del stored

    x, y = data["train"]
    for epoch in range(len(history)+1, cfg.epochs+1):
        start = time.perf_counter()
        model.train()
        lr = adam.param_groups[0]["lr"]
        for indices in batches(len(x), cfg.batch_size, generator):
            indices = indices.to(cfg.device)
            adam.zero_grad(set_to_none=True)
            logits = model(x[indices].contiguous(memory_format=torch.channels_last))
            criterion(logits, y[indices]).backward()
            adam.step()
        row = dict(epoch=epoch, lr=lr)
        for split in ("train", "val"):
            metric = evaluate(model, data[split], cfg.batch_size)
            row.update({split+"_"+k:v for k,v in metric.items()})
        history.append(row)
        csi = row["val_csi"]
        improved = csi is not None and (best is None or csi > best["val_csi"])
        if improved:
            best = dict(epoch=epoch, val_csi=csi, name=name, model={
                k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
        cosine.step()
        save_pth(last, dict(epoch=epoch,name=name,model=model.state_dict(),optimizer=adam.state_dict(),
                            scheduler=cosine.state_dict(),sampler_rng=generator.get_state(),
                            python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                            torch_rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state() if cfg.device=="cuda" else None,
                            history=history,best=best))
        if improved:
            save_pth(folder/"best.pth", best)
        save_history(folder, history)
        print(f"{name} epoch {epoch}/{cfg.epochs}  val_CSI={csi}  "
              f"best_epoch={best['epoch'] if best else 'NA'}  {time.perf_counter()-start:.1f}s", flush=True)
    if best is None:
        raise ValueError(f"{name}: validation CSI undefined at every epoch; no eligible checkpoint")


@torch.inference_mode()
def latency(model, cfg):
    model.eval()
    old = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    try:
        fixed = torch.randn(cfg.batch_size,8,11,5,device=cfg.device,dtype=torch.float32).contiguous(
            memory_format=torch.channels_last)
        for _ in range(cfg.warmup_passes):
            model(fixed)
        if cfg.device=="cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(cfg.timed_passes):
            model(fixed)
        if cfg.device=="cuda":
            torch.cuda.synchronize()
        return (time.perf_counter()-start)*1000/cfg.timed_passes
    finally:
        torch.backends.cudnn.allow_tf32 = old


def evaluate_best(name, test, folder, cfg, model_factory=make_model):
    if (folder/"test.json").exists():
        return
    seed_all(cfg)
    best = load_local(folder/"best.pth")
    model = model_factory(name).to(cfg.device, memory_format=torch.channels_last)
    model.load_state_dict(best["model"])
    metrics = evaluate(model, test, cfg.batch_size)
    write_json(folder/"test.json", dict(**metrics,best_epoch=best["epoch"],
               best_val_csi=best["val_csi"], parameters=sum(p.numel() for p in model.parameters()),
               latency_ms=latency(model,cfg), batch_size=cfg.batch_size,
               warmup=cfg.warmup_passes, repeats=cfg.timed_passes))


def train_all(data, run, cfg):
    prepared = on_device(data, cfg)
    for name in NAMES:
        train_model(name,prepared,run/name,cfg)
    for name in NAMES:
        evaluate_best(name,prepared["test"],run/name,cfg)


def data_fingerprint(data):
    h = hashlib.sha256()
    for split in SPLITS:
        for array in data[split]:
            a = np.asarray(array)
            h.update(str((a.shape,a.dtype)).encode())
            for block in range(0,len(a),2048):
                h.update(np.ascontiguousarray(a[block:block+2048]).tobytes())
    return h.hexdigest()

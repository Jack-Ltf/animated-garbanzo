"""Train matched single-component ablations on the completed MRR-2 split."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from main import PROJECT, hardware, run_lock
from models import MobileNetBlock, ResNetConvBlock, ShuffleNetUnit, make_model
from training import (Config, NAMES, SPLITS, data_fingerprint, environment, evaluate_best,
                      latency, load_local, on_device, seed_all, train_model, write_json)


VARIANTS = {
    "wtc-no-refinement": ("WTC-MobResNet", "No residual refinement"),
    "wtc-no-shortcut": ("WTC-MobResNet", "No shortcut connections"),
    "wtc-standard-conv": ("WTC-MobResNet", "Standard 3x3 convolution"),
    "resnet-no-shortcut": ("ResNet", "No shortcut connections"),
    "shufflenet-no-shuffle": ("ShuffleNet", "No channel shuffle"),
    "shufflenet-dense-pointwise": ("ShuffleNet", "Dense 1x1 convolution"),
    "shufflenet-no-shortcut": ("ShuffleNet", "No shortcut connections"),
}
SHUFFLE_VARIANTS = tuple(k for k,(model,_) in VARIANTS.items() if model=="ShuffleNet")


def make_variant(name):
    parent, _ = VARIANTS[name]
    # Initialize the full architecture first so unchanged layers use the paired seed.
    model = make_model(parent)
    if name == "wtc-no-refinement":
        model.resnet = nn.Identity()
    elif name == "wtc-no-shortcut":
        for block in model.resnet:
            block.use_shortcut = False
    elif name == "wtc-standard-conv":
        for block in model.mobile:
            if isinstance(block, MobileNetBlock):
                conv = block.dw[0]
                block.dw[0] = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size,
                                        stride=conv.stride, padding=conv.padding, bias=False)
    elif name == "resnet-no-shortcut":
        for block in model.modules():
            if isinstance(block, ResNetConvBlock):
                block.use_shortcut = False
                block.downsample = None
    elif name == "shufflenet-no-shuffle":
        for unit in model.modules():
            if isinstance(unit, ShuffleNetUnit):
                unit.use_shuffle = False
    elif name == "shufflenet-dense-pointwise":
        for unit in model.modules():
            if isinstance(unit, ShuffleNetUnit) and unit.branch1[0].groups > 1:
                conv = unit.branch1[0]
                unit.branch1[0] = nn.Conv2d(conv.in_channels,conv.out_channels,1,bias=False)
    elif name == "shufflenet-no-shortcut":
        for unit in model.modules():
            if isinstance(unit, ShuffleNetUnit):
                unit.use_shortcut = False
                unit.shortcut = None
    return model


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def matched_controls(source, run, cfg, names=NAMES):
    for name in names:
        folder = source/name
        destination = run/"controls"/name
        destination.mkdir(parents=True,exist_ok=True)
        record = destination/"test.json"
        if record.exists():
            continue
        prior = read(folder/"test.json")
        best = load_local(folder/"best.pth")
        if prior["best_epoch"]!=best["epoch"] or prior["best_val_csi"]!=best["val_csi"]:
            raise ValueError(f"Inconsistent baseline checkpoint for {name}")
        seed_all(cfg)
        model = make_model(name).to(cfg.device, memory_format=torch.channels_last)
        model.load_state_dict(best["model"])
        prior["original_latency_ms"] = prior["latency_ms"]
        prior["latency_ms"] = latency(model,cfg)
        write_json(record,prior)


def execute(source, run, first=()):
    if source==run or not (source/"completed.json").exists():
        raise ValueError("Choose a completed full-model run and a separate output directory")
    settings = read(source/"config.json")
    cfg = Config(**{k:settings[k] for k in asdict(Config())})
    if cfg.device!="cuda":
        raise ValueError("This matched experiment requires the CUDA baseline")
    hardware(cfg.device)
    meta = environment(cfg)
    original_meta = read(source/"environment.json")
    for key in ("device_name","torch_version","cuda_version","cudnn_version","threads","layout"):
        if meta[key]!=original_meta[key]:
            raise ValueError(f"CUDA baseline and current environment differ in {key}")
    fingerprint = read(source/"sample_fingerprint.json")
    config = dict(**asdict(cfg),source_run=str(source),samples=fingerprint,variants=VARIANTS)
    data = {split:tuple(np.load(source/"prepared"/f"{split}_{key}.npy",mmap_mode="c")
                       for key in ("X","y")) for split in SPLITS}
    if data_fingerprint(data)!=fingerprint["sha256"]:
        raise ValueError("Cached arrays differ from the baseline run")
    with run_lock(run):
        saved = run/"config.json"
        serialized = json.loads(json.dumps(config))
        if saved.exists():
            previous = read(saved)
            prior_variants = previous.pop("variants")
            if (previous!={k:v for k,v in serialized.items() if k!="variants"}
                    or any(serialized["variants"].get(k)!=v for k,v in prior_variants.items())):
                raise ValueError(f"Existing ablation configuration differs: {saved}")
        write_json(saved,serialized)
        write_json(run/"environment.json",meta)
        device_data = on_device(data,cfg)
        for variant in first:
            train_model(variant,device_data,run/variant,cfg,model_factory=make_variant)
            parent = VARIANTS[variant][0]
            matched_controls(source,run,cfg,(parent,))
            evaluate_best(variant,device_data["test"],run/variant,cfg,model_factory=make_variant)
        if all((run/name/"test.json").is_file() for name in SHUFFLE_VARIANTS):
            from ablation_report import export_shuffle
            export_shuffle(run)
        for name in (variant for variant in VARIANTS if variant not in first):
            train_model(name,device_data,run/name,cfg,model_factory=make_variant)
        matched_controls(source,run,cfg)
        for name in VARIANTS:
            evaluate_best(name,device_data["test"],run/name,cfg,model_factory=make_variant)
        from ablation_report import export_report
        export_report(run)
        write_json(run/"completed.json",dict(variants=len(VARIANTS),epochs=cfg.epochs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run",type=Path,default=PROJECT/"runs"/"gpu_seed42")
    parser.add_argument("--run-dir",type=Path,default=PROJECT/"runs"/"ablation_seed42")
    parser.add_argument("--report-only",action="store_true")
    parser.add_argument("--first",choices=VARIANTS,nargs="+",default=(),help="train and evaluate these variants first")
    args = parser.parse_args()
    if args.report_only:
        from ablation_report import export_report
        export_report(args.run_dir)
    else:
        execute(args.source_run.resolve(),args.run_dir.resolve(),args.first)


if __name__=="__main__":
    main()

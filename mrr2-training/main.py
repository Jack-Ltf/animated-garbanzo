"""Reproduce the three MRR-2 classifiers from MK12 NetCDF observations."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import unittest


PROJECT = Path(__file__).resolve().parent


def new_run(prefix):
    return PROJECT/"runs"/(prefix+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))


@contextmanager
def run_lock(run):
    run.mkdir(parents=True,exist_ok=True)
    with (run/".training.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name=="nt":
            import msvcrt
            try:
                msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            except OSError as ex:
                raise RuntimeError(f"Another process has locked {run}") from ex
        else:
            import fcntl
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def hardware(device):
    import torch
    if device=="cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required. Install a CUDA build of PyTorch and check nvidia-smi.")
        torch.ones(1,device="cuda").add_(1)
        torch.cuda.synchronize()
        print(f"CUDA: {torch.cuda.get_device_name()} | PyTorch {torch.__version__}",flush=True)
    torch.set_num_threads(4 if device=="cpu" else 1)


def formal(args, run):
    import torch
    from data_pipeline import prepare
    from training import Config, data_fingerprint, environment, train_all, write_json
    from report import report
    hardware(args.device)
    cfg = Config(device=args.device, weight_decay=args.weight_decay)
    config_file = run/"config.json"
    config = dict(**asdict(cfg),data_root=str(args.data_root.resolve()),run_kind="formal")
    with run_lock(run):
        if config_file.exists():
            if not args.resume:
                raise FileExistsError(f"{run} already has a training configuration. Use --resume.")
            if json.loads(config_file.read_text(encoding="utf-8"))!=config:
                raise ValueError("Resume must use the exact saved configuration")
        else:
            if args.resume:
                raise FileNotFoundError(f"No resumable configuration in {run}")
            write_json(config_file,config)
        meta = environment(cfg)
        env_file = run/"environment.json"
        if env_file.exists():
            old = json.loads(env_file.read_text(encoding="utf-8"))
            for k in ("device_name","torch_version","cuda_version","cudnn_version","threads"):
                if meta[k]!=old[k]:
                    raise ValueError(f"Resume hardware/software mismatch in {k}")
        else:
            write_json(env_file,meta)
        try:
            data = prepare(args.data_root,run,seed=cfg.seed)
            fingerprint = run/"sample_fingerprint.json"
            digest = {"sha256":data_fingerprint(data)}
            if fingerprint.exists() and json.loads(fingerprint.read_text(encoding="utf-8"))!=digest:
                raise ValueError("Preprocessed sample arrays have changed since the run started")
            write_json(fingerprint,digest)
            print(f"Run: {run}",flush=True)
            train_all(data,run,cfg)
        except torch.OutOfMemoryError as ex:
            raise RuntimeError(
                f"{cfg.device} ran out of memory at batch size {cfg.batch_size}. "
                "Free device memory and resume with the saved configuration."
            ) from ex
        report(run)
        write_json(run/"completed.json",{"models":3,"epochs_per_model":cfg.epochs,"test":"internal"})
        print(f"Completed: {run}",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--check-data",action="store_true")
    options.add_argument("--smoke-test",action="store_true")
    options.add_argument("--train-all",action="store_true")
    options.add_argument("--report-only",action="store_true")
    parser.add_argument(
        "--data-root", type=Path,
        help="MK12 NetCDF root directory (required for --check-data and --train-all)",
    )
    parser.add_argument("--run-dir",type=Path)
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    parser.add_argument("--weight-decay",type=float,default=.01)
    parser.add_argument("--resume",action="store_true")
    args = parser.parse_args()
    if (args.check_data or args.train_all) and args.data_root is None:
        parser.error("--data-root is required for --check-data and --train-all")
    if (args.resume and not (args.train_all and args.run_dir)) or (args.report_only and not args.run_dir):
        parser.error("--resume requires --train-all and --run-dir; --report-only requires --run-dir")
    if args.check_data:
        from data_pipeline import check_data
        run = args.run_dir or new_run("audit_")
        print(run,flush=True)
        check_data(args.data_root,run)
    elif args.smoke_test:
        hardware(args.device)
        os.environ["MRR2_SMOKE_DEVICE"] = args.device
        suite = unittest.defaultTestLoader.discover(str(PROJECT/"tests"))
        if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
            sys.exit(1)
    elif args.train_all:
        formal(args,(args.run_dir or new_run("mrr2_")).resolve())
    else:
        from report import report
        report(args.run_dir)


if __name__ == "__main__":
    main()

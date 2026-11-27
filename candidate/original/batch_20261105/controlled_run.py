"""Controlled ETTh1 training and evaluation runner."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import hashlib
import importlib
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0,str(ROOT.parents[1]))
from common import runtime,save_state,sha
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from data_provider.data_loader import Dataset_ETT_hour

EXPECTED = "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066"


def dump(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # Custom selective-scan kernels are outside PyTorch's determinism guarantee.
    torch.use_deterministic_algorithms(True)


def forward(model, batch, horizon, device):
    x, y, xm, ym = [item.float().to(device) for item in batch]
    dec = torch.cat([y[:, :48], torch.zeros_like(y[:, -horizon:])], dim=1)
    pred = model(x, xm, dec, ym)
    target = y[:, -horizon:, :]
    assert pred.shape == target.shape == (len(x), horizon, 7)
    assert torch.isfinite(pred).all() and torch.isfinite(target).all()
    return pred, target


def evaluate(model, loader, horizon, device, save=None):
    model.eval()
    squared = absolute = 0.0
    count = windows = 0
    predictions = []
    target_digest = hashlib.sha256() if save is not None else None
    with torch.no_grad():
        for batch in loader:
            pred, target = forward(model, batch, horizon, device)
            a = pred.cpu().numpy()
            b = target.cpu().numpy()
            err = a.astype(np.float64) - b.astype(np.float64)
            squared += float(np.square(err).sum())
            absolute += float(np.abs(err).sum())
            count += err.size
            windows += len(a)
            if save is not None:
                target_digest.update(b.tobytes(order="C"))
                predictions.append(a)
    assert windows == len(loader.dataset)
    if save is not None:
        np.savez_compressed(save, pred=np.concatenate(predictions))
    return {"mse": squared / count, "mae": absolute / count,
            "windows": windows, "elements": count, "scale": "training-standardized",
            **({"target_sha256": target_digest.hexdigest()} if target_digest is not None else {})}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["iTransformer", "S_Mamba"], required=True)
    parser.add_argument("--horizon", type=int, choices=[96, 336], required=True)
    parser.add_argument("--seed", type=int, choices=[2023, 2024, 2025], required=True)
    parser.add_argument("--mode", choices=["smoke", "train", "efficiency"], required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    runtime(args.seed)
    assert args.mode=="train"
    assert args.run_id and all(c.isalnum() or c in "_-" for c in args.run_id)
    assert torch.cuda.is_available(), "GPU required; no silent CPU fallback"
    assert os.environ.get("PYTHONHASHSEED") == str(args.seed)
    for name, digest in json.loads((ROOT / "source_manifest.json").read_text()).items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    from runtime_identity import capture_environment
    from common import ROOT as candidate_root, sha as file_sha
    seed_all(args.seed)
    environment = capture_environment(torch)
    run = args.out / args.run_id
    run.mkdir(parents=True, exist_ok=False)
    for folder in ["checkpoints", "logs", "results"]:
        (run / folder).mkdir()
    # Configurations follow the pinned official ETTh1 scripts, with common budgets.
    width = 512 if args.model == "iTransformer" and args.horizon == 336 else 256
    lr = 0.0001 if args.model == "iTransformer" else (0.00007 if args.horizon == 96 else 0.00005)
    cfg = SimpleNamespace(seq_len=96, pred_len=args.horizon, output_attention=False,
                          use_norm=True, d_model=width, d_ff=width, e_layers=2,
                          n_heads=8, d_state=2, embed="timeF", freq="h",
                          dropout=0.1, activation="gelu", factor=1,
                          class_strategy="projection")
    module = importlib.import_module("model." + args.model)
    model = module.Model(cfg).float().cuda()
    from model_identity import loaded_identity
    from training_receipt import validate_config
    model_name = args.model.replace('_', '-')
    receipt_row = dict(model=model_name, horizon=args.horizon, seed=args.seed, run_id=args.run_id, stage="Table12")
    dump(run / "config.json", {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                              "loaded_sources": loaded_identity(model_name), "environment": environment, "data_sha256": file_sha(args.data),
                              "runtime_manifest_sha256": file_sha(candidate_root / "runtime_files.json"),
                              "model": vars(cfg), "learning_rate": lr,
                              "batch_size": 32, "epochs_max": 1 if args.mode == "smoke" else 10,
                              "patience": 3, "optimizer": "Adam", "weight_decay": 0,
                              "torch": torch.__version__, "cuda": torch.version.cuda,
                              "gpu": torch.cuda.get_device_name(0), "precision": "fp32_tf32_disabled",
                              "source_manifest": json.loads((ROOT / "source_manifest.json").read_text())})
    validate_config(json.loads((run / "config.json").read_bytes()), receipt_row)
    assert args.data and args.data.is_file()
    assert hashlib.sha256(args.data.read_bytes()).hexdigest() == EXPECTED
    raw = pd.read_csv(args.data)
    assert list(raw.columns) == ["date", "HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
    assert len(raw) >= 14400 and np.isfinite(raw.iloc[:, 1:].to_numpy()).all()
    train_mean = raw.iloc[:8640, 1:].mean().to_numpy()
    datasets = {}
    for split in ["train", "val"]:
        datasets[split] = Dataset_ETT_hour(str(args.data.parent), flag=split, size=[96, 48, args.horizon],
                                          features="M", data_path=args.data.name, timeenc=1, freq="h")
        np.testing.assert_allclose(datasets[split].scaler.mean_, train_mean)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(datasets["train"], batch_size=32, shuffle=True, drop_last=False,
                              num_workers=0, generator=generator)
    val_loader = DataLoader(datasets["val"], batch_size=32, shuffle=False, drop_last=False, num_workers=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best, stale = float("inf"), 0
    active_parameters = None
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, 2 if args.mode == "smoke" else 11):
        model.train()
        started = time.perf_counter()
        total_loss, windows = 0.0, 0
        for step, batch in enumerate(train_loader):
            if args.mode == "smoke" and step >= 20:
                break
            optimizer.zero_grad(set_to_none=True)
            pred, target = forward(model, batch, args.horizon, "cuda")
            loss = torch.mean((pred - target) ** 2)
            assert torch.isfinite(loss)
            loss.backward()
            if step == 0:
                used = [(name, p) for name, p in model.named_parameters() if p.grad is not None]
                assert used and all(torch.isfinite(p.grad).all() for _, p in used)
                active_parameters = sum(p.numel() for _, p in used)
                if epoch == 1:
                    dump(run / "gradient_audit.json", {
                        "parameters_total": sum(p.numel() for p in model.parameters()),
                        "parameters_with_grad_first_batch": active_parameters,
                        "without_grad_first_batch": [n for n, p in model.named_parameters() if p.grad is None]})
            optimizer.step()
            total_loss += loss.item() * len(batch[0])
            windows += len(batch[0])
        val = evaluate(model, val_loader, args.horizon, "cuda")
        improved = val["mse"] < best
        if improved:
            best, stale = val["mse"], 0
            best_epoch = epoch
            save_state(model.state_dict(), run / "checkpoints/best.safetensors")
        else:
            stale += 1
        record = {"epoch": epoch, "train_mse": total_loss / windows, "train_windows": windows,
                  "validation": val, "improved": improved, "lr": optimizer.param_groups[0]["lr"],
                  "seconds": time.perf_counter() - started, "test_evaluated": False}
        if improved:
            record["saved_weight_sha256"] = file_sha(run / "checkpoints/best.safetensors")
        with (run / "logs/epochs.jsonl").open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        print(json.dumps(record), flush=True)
        if stale >= 3:
            break
        # Same update timing as official type1: after epoch1 retain initial LR.
        for group in optimizer.param_groups:
            group["lr"] = lr * (0.5 ** (epoch - 1))
    train_val_peak = torch.cuda.max_memory_allocated()
    dump(run/"completion.json",dict(status="complete",test_evaluated=False,run_id=args.run_id,actual_epochs=epoch,stop_reason="patience" if stale>=3 else "epoch_cap",config_sha256=sha(run/"config.json"),epochs_log_sha256=sha(run/"logs/epochs.jsonl"),best=dict(best_epoch=best_epoch,observed_through=epoch,size=(run/"checkpoints/best.safetensors").stat().st_size,sha256=sha(run/"checkpoints/best.safetensors"),validation_mse=best)))

if __name__=="__main__":main()

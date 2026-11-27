from pathlib import Path
import shutil
from common import sha as digest, runtime,check
HERE=Path(__file__).resolve().parent
def preflight(args,model,root):
    runtime(args.seed)
    check(args.run_id==f"C02A_{model}_H336_s{args.seed}", "run identity")
    return args.out/args.run_id
def seal_endpoint(run, label, epoch, best_epoch, best_mse):
    source = run / "checkpoints/best.safetensors"
    target = run / "checkpoints" / (label + ".safetensors")
    with source.open("rb") as src, target.open("xb") as dst:
        shutil.copyfileobj(src, dst)
    identity = digest(target)
    if identity != digest(source):
        raise IOError("Checkpoint copy mismatch")
    return dict(budget=label, observed_through=epoch, best_epoch=best_epoch,
                validation_mse=best_mse, file=target.relative_to(run).as_posix(),
                sha256=identity, size=target.stat().st_size)


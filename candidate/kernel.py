import random
import numpy as np
import torch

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


def timing(model, args):
    measurements = []
    for batch_size in [1, 32]:
        x = torch.zeros(batch_size, 96, 7, device="cuda")
        xm = torch.zeros(batch_size, 96, 4, device="cuda")
        dec = torch.zeros(batch_size, 48 + args.horizon, 7, device="cuda")
        ym = torch.zeros(batch_size, 48 + args.horizon, 4, device="cuda")
        with torch.no_grad():
            for _ in range(50):
                model(x, xm, dec, ym)
            torch.cuda.synchronize()
            base_alloc = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            repetitions = []
            for _ in range(3):
                timings = []
                for _ in range(200):
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    output = model(x, xm, dec, ym)
                    end.record()
                    end.synchronize()
                    timings.append(start.elapsed_time(end))
                    del output
                repetitions.append({"raw_ms": timings, "median_ms": float(np.median(timings)),
                                    "p95_ms": float(np.percentile(timings, 95))})
            measurements.append({"batch": batch_size, "repetitions": repetitions,
                                 "baseline_allocated": base_alloc,
                                 "peak_allocated": torch.cuda.max_memory_allocated(),
                                 "peak_reserved": torch.cuda.max_memory_reserved(),
                                 "scope": "GPU-resident FP32 forward; excludes loading, H2D, metrics"})
        del x, xm, dec, ym
    return measurements

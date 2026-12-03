import json
import time
from pathlib import Path

import numpy as np
import torch

from src.har import load_split
from src.models import train_fixed
from src.run_clean import inputs, transform


def measure(model, x, device, repeats=500):
    model.eval()
    sample = torch.as_tensor(x[:1], dtype=torch.float32, device=device)
    with torch.no_grad():
        for _ in range(50):
            model(sample)
        if device == "cuda":
            torch.cuda.synchronize()
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            model(sample)
            if device == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
    return {"p50_seconds": float(np.quantile(times, .5)), "p95_seconds": float(np.quantile(times, .95))}


if __name__ == "__main__":
    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, test = load_split("train"), load_split("test")
    out = Path("reports/results")
    rows = []
    for seed in range(42, 52):
        clean = json.loads((out / f"clean_seed_{seed}.json").read_text())
        for rep in ("R1", "R2", "R3"):
            row = next(r for r in clean["rows"] if r["representation"] == rep)
            a, b = transform(inputs(train, rep), inputs(test, rep), rep)
            model = train_fixed(a, train["y"], seed=seed, widths=(256, 128, 64), lr=row["learning_rate"], weight_decay=row["weight_decay"], epochs=row["epochs"], device=device)
            rows.append({"seed": seed, "representation": rep, "parameters": sum(p.numel() for p in model.parameters()), "device": device, **measure(model, b, device)})
    (out / "latency.json").write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=2))

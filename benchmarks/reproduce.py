"""Recompute the README comparisons from saved scores using only Python 3."""

import csv
import math
from pathlib import Path
from statistics import mean

SCORES = Path(__file__).resolve().parent / "scores"


def read(name, expected):
    """Require a complete table with one paired row per case."""
    with (SCORES / f"{name}.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        columns = {key: [] for key in reader.fieldnames if key != "case"}
        seen = set()
        for row in reader:
            case = row["case"]
            if not case or case in seen:
                raise ValueError(f"{name} has an empty or duplicate case ID")
            seen.add(case)
            for key, values in columns.items():
                value = float(row[key])
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid error for {case} in {key}")
                values.append(value)
    if len(seen) != expected:
        raise ValueError(f"{name} needs {expected} cases, found {len(seen)}")
    return columns


def wins(a, b):
    return sum(x < y for x, y in zip(a, b))


def rooms():
    test = read("rooms_test", 192)
    grid, unet = test["grid"], test["unet"]
    print("Rooms | held-out temperature MAE")
    for model, values in test.items():
        print(f"  {model:12} {mean(values):.3f} °C")
    print(f"  {1 - mean(grid) / mean(unet):.0%} lower than UNet, lower in {wins(grid, unet)}/192 rooms")
    val = read("rooms_validation", 24)
    print("Rooms | validation MAE across runs (training rooms, minutes)")
    for prefix in ("unet_96_60", "grid_24_60", "grid_96_15", "grid_24_15"):
        runs = [mean(v) for key, v in val.items() if key.startswith(prefix + "_run")]
        print(f"  {prefix:12} {min(runs):.3f}–{max(runs):.3f} °C ({len(runs)} runs)")


def wakes():
    test = read("wakes_test", 37)
    print("Wakes | held-out normalized RMSE (grid vs Transolver)")
    for start, end in [(2, 9), (10, 50), (51, 99)]:
        pairs = []
        for model in ("grid", "transolver"):
            runs = [mean(test[f"{model}_{i}_{start}_{end}"]) for i in (1, 2)]
            pairs.append(", ".join(f"{v:.3f}" for v in runs))
        print(f"  steps {start}–{end}  {pairs[0]} vs {pairs[1]}")
    val = read("predictor_validation", 10)
    print("Frozen encoder | validation at steps 51–99")
    for i in (1, 2):
        field, latent = val[f"field_{i}"], val[f"latent_{i}"]
        projected = mean(val[f"reencoded_{i}"])
        recovery = (mean(field) - projected) / (mean(field) - mean(latent))
        print(
            f"  run {i}  {mean(field):.3f} → {mean(latent):.3f} with latent loss "
            f"({wins(latent, field)}/10 lower), {recovery:.0%} of gap recovered by re-encoding"
        )


def surfaces():
    print("Surfaces | relative L2 (grid vs baseline)")
    for name, count, baseline in [
        ("aircraft_test", 108, "transolver"),
        ("cars_test", 50, "transolver"),
        ("wings_validation", 2931, "transolver"),
        ("wings_test", 2871, "aerojepa"),
    ]:
        data = read(name, count)
        grid, other = [
            mean(mean(v) for k, v in data.items() if k.startswith(model)) for model in ("grid", baseline)
        ]
        print(f"  {name:18} {grid:.4f} vs {other:.4f} ({baseline})")
        if name == "cars_test":
            print(f"  Lower on {wins(data['grid'], data[baseline])}/{count} cars")


if __name__ == "__main__":
    rooms()
    wakes()
    surfaces()

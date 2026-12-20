"""Cache the 96 training and 24 validation rooms from the published training split."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

VARS = ["U", "T", "p", "wallDistance", "vtkValidPointMask"]


def read_vtu(path):
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy

    r = vtk.vtkXMLUnstructuredGridReader()
    r.SetFileName(path)
    r.Update()
    g = r.GetOutput()
    pd = g.GetPointData()
    cols = []
    for v in VARS:
        a = vtk_to_numpy(pd.GetArray(v))
        cols.append(
            a.reshape(a.shape[0], -1).astype(np.float64).astype(np.float32)
        )  # recipe: float64 buffer -> float32
    return np.concatenate(cols, 1), vtk_to_numpy(g.GetPoints().GetData())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw", type=Path, help="Existing directory of training VTUs instead of Hugging Face"
    )
    args = parser.parse_args()
    cache = Path(os.environ.get("DC_CACHE", "/dev/shm/dc"))
    split = json.loads(Path(__file__).with_name("split.json").read_text())
    for subset in ("train", "val"):
        directory = cache / subset
        directory.mkdir(parents=True, exist_ok=True)
        for index, name in enumerate(split[subset], 1):
            dest = directory / Path(name).with_suffix(".npy")
            if dest.exists():
                continue
            if args.raw:
                source = args.raw / name
                if not source.is_file():
                    raise FileNotFoundError(source)
            else:
                from huggingface_hub import hf_hub_download

                source = hf_hub_download(
                    repo_id="nvidia/PhysicsNeMo-Datacenter-CFD",
                    repo_type="dataset",
                    filename=f"datasets/train/{name}",
                )
            fields, _ = read_vtu(str(source))
            if fields.shape != (960 * 96 * 80, 7):
                raise ValueError(f"Unexpected shape for {name}: {fields.shape}")
            tmp = dest.with_suffix(".tmp.npy")
            np.save(tmp, fields)
            tmp.replace(dest)
            print(f"{subset} {index}/{len(split[subset])}  {name}", flush=True)


if __name__ == "__main__":
    main()

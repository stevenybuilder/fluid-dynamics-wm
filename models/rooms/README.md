# Server-room training

The [latent-grid model](train.py) and [PhysicsNeMo UNet](unet.py) share a [split](split.json), input channels, validation points and [metric definitions](dc_common.py). The grid model decodes 262,144 sampled points per room per update. The UNet predicts the full volume.

## 1. Prepare the environment

Run these commands from the repository root on a Linux CUDA host with a compatible PyTorch installation. The one-hour experiments used a single RTX 4090. Training time is fixed, so the number of updates depends on hardware. Allow about 25 GB for the converted arrays plus room for the original VTUs, checkpoints and the Python environment. The grid trainer also pins the training cache in host memory at half precision.

```bash
git clone https://github.com/NVIDIA/physicsnemo.git ../physicsnemo
git -C ../physicsnemo checkout f894513090064ca1181f074c5e7a4ce454de4a14
python3 -m pip install -e ../physicsnemo
python3 -m pip install numpy vtk huggingface_hub omegaconf
export DC_RECIPE="$PWD/../physicsnemo/examples/cfd/datacenter"
export DC_CACHE="$PWD/cache/rooms"
```

## 2. Prepare the training and validation rooms

```bash
python3 models/rooms/prepare.py
```

The [converter](prepare.py) fetches only the 96 training and 24 validation VTUs from the training partition of [PhysicsNeMo-Datacenter-CFD](https://huggingface.co/datasets/nvidia/PhysicsNeMo-Datacenter-CFD). To use files already on the training host, add `--raw /path/to/datasets/train`. Each cached array contains velocity, temperature, pressure, wall distance and a validity mask.

## 3. Train and compare

Run each model in sequence. Use fresh output paths for independent repeats. An existing run directory can resume from its checkpoint.

```bash
python3 models/rooms/train.py --arm latgrid --out runs/grid \
  --batch 2 --queries 262144 --stride 8 --d 32 --seed 0 --budget-min 60 --no-dump
OUT=runs/unet BATCH=1 BF16=1 COMPILE=1 BUDGET_MIN=60 SEED=0 python3 models/rooms/unet.py
```

Read `latest["s/MAE_T"]` in each run’s `metrics.json` for validation temperature MAE in °C. Both trainers use the same 262,144 fixed valid points per validation room. The `--no-dump` flag skips dense field exports. The 192-room test comparison in the [main README](../../README.md) uses saved scores from a separate evaluation.

## Encoder ablation

[compare_encoders.py](compare_encoders.py) crosses the convolutional and Transolver encoders with grid and mesh-point storage. [ptlat_tables.py](ptlat_tables.py) creates lookup tables for the mesh variants. The encoders differ in input coverage and parameter count, which limits what this comparison can establish.

<h1 align="center">A Latent-Grid Framework for Fast CFD Surrogates</h1>

<p align="center">
  <strong>Steven Yang</strong> · Columbia University<br>
  <a href="https://stevenybuilder.github.io/latent-grid-cfd/">Project page</a> ·
  <a href="#reproduce-the-results">Reproduce the results</a> ·
  <a href="models/">Models</a> ·
  <a href="benchmarks/">Benchmarks</a> ·
  <a href="gpu/">CUDA and Warp</a>
</p>

We encode a simulation’s inputs once into a **small 3D grid** and predict the flow at any query point. On 192 held-out server rooms, this cut mean absolute temperature error by **46%** compared with NVIDIA PhysicsNeMo’s UNet. Both models trained for one hour on the same 96 simulations.

![Air temperature in a server room. From top to bottom, the simulation, latent grid, UNet and Transolver. The grid resolves the repeating hot spots along the center aisle.](docs/assets/rooms_temp.png)

*Air temperature in one validation room, viewed from above. Each row shows the same slice, 1.05 m above the floor.*

## One framework, three models

A 3D convolutional encoder compresses the input. At each query point, a decoder interpolates the surrounding grid cells and combines those features with the point’s coordinates. We train separate weights for each task using **NVIDIA PhysicsNeMo**.

| Flow | What the model learns | Code |
| --- | --- | --- |
| Server rooms | Predict temperature, pressure and velocity from room geometry. Training samples points instead of decoding the whole volume at each update. | [Room model](models/rooms/train.py) |
| Turbulent wakes | Advance the grid in time from one observed frame. Only this model uses a JEPA loss to predict the latent representation of future flow. | [Forecaster](models/wakes/pnm/forecaster.py) |
| Aerodynamic surfaces | Resolve pressure and friction using nearby surface points and attention to anchors across the shape. | [Surface model](models/surfaces/latsurf.py) |

## Reproduce the results

With Git and Python 3.10 or later, clone the repository and run the comparison.

```bash
git clone https://github.com/stevenybuilder/fluid-dynamics-wm.git
cd fluid-dynamics-wm
python3 benchmarks/reproduce.py
```

The script recomputes the tables from [saved per-case errors](benchmarks/scores/) using only the Python standard library. The first comparison should report **0.229 °C vs 0.421 °C**, with lower error in **191 of 192 rooms**.

For a fresh training run, follow the [room training guide](models/rooms/). It covers data preparation, the one-hour training commands and validation. [Wake](models/wakes/) and [surface](models/surfaces/) training require additional data and recipe files.

## Server rooms

On **PhysicsNeMo-Datacenter-CFD**, the [held-out comparison](benchmarks/scores/rooms_test.csv) used one run per model, the same room geometry and position features, and no sensor readings.

| Mean absolute temperature error | Latent grid | PhysicsNeMo UNet | Tuned Transolver | AeroJEPA |
| --- | ---: | ---: | ---: | ---: |
| 192 held-out rooms | **0.229 °C** | 0.421 °C | 0.700 °C | 0.959 °C |

**How much training can we remove?** In separate experiments on 24 validation rooms, the grid beat every one-hour UNet run with a quarter of the simulations or a quarter of the training time.

| Model | Training rooms | Time | Runs | Temperature MAE |
| --- | ---: | ---: | ---: | ---: |
| PhysicsNeMo UNet | 96 | 60 min | 5 | 0.322–0.838 °C |
| Latent grid | 24 | 60 min | 3 | 0.237–0.251 °C |
| Latent grid | 96 | 15 min | 3 | 0.233–0.246 °C |
| Latent grid | 24 | 15 min | 3 | 0.304–0.642 °C |

Combining both reductions gave inconsistent results. The savings also did not hold consistently for relative temperature error.

**Does the grid itself matter?** Pooling the latent into one vector per room roughly tripled validation error. Storing features at separate mesh points preserved much more accuracy. In the [encoder and storage experiment](models/rooms/compare_encoders.py), changing the encoder had the larger effect. Input density and model size also differed between encoders.

## Turbulent wakes

![Cross-stream velocity behind a cylinder at step 60. The simulation, latent grid and Transolver show progressively less fine detail.](docs/assets/wake_poster.jpg)

*One held-out TurtLES wake at step 60. Both models lose fine turbulence. The grid retains more of the large-scale pattern.* [Watch the rollout](docs/assets/wake.mp4)

**Transolver starts ahead. The grid has lower error over steps 10–99.** Each cell gives the two runs trained on 22 wakes and evaluated on 37 held-out wakes. Lower normalized root mean squared error is better.

| Forecast steps | Latent grid | Transolver |
| --- | ---: | ---: |
| 2–9 | 0.359, 0.358 | **0.272, 0.273** |
| 10–50 | **0.458, 0.458** | 0.489, 0.489 |
| 51–99 | **0.576, 0.579** | 0.603, 0.628 |

We chose the windows after the first run and fixed them before the second. Beyond step 99 the runs disagreed.

**Where does the JEPA loss help?** We froze the encoder and decoder and retrained only the predictor. Matching the predicted grid to the encoded future frame lowered late error on all ten validation wakes in both runs. One-step accuracy barely changed. Re-encoding the forecast every ten steps recovered **77% and 82%** of the gap for the predictors trained without the loss. The [paired results](benchmarks/scores/predictor_validation.csv) suggest that small errors accumulate in the latent state.

## Surface flow

The surface model led on aircraft, tied on cars under our paired win rule, and trailed Transolver on wings. Scores are relative L2 errors averaged over the surface quantities. Lower is better.

| Dataset | Evaluation | Runs per model | Latent grid | Transolver |
| --- | --- | ---: | ---: | ---: |
| [HiLiftAeroML subset](models/surfaces/aircraft.py) | 11 held-out shapes | 2 | **0.0869** | 0.0928 |
| [DrivAerML](models/surfaces/cars.py) | 50 held-out cars | 1 | 0.0664 | 0.0685 |
| [SuperWing](models/surfaces/wings.py) | 2,931 validation cases | 1 | 0.0867 | **0.0678** |

Aircraft scores average both runs. On cars, the grid had lower error on 35 of 50 cars, short of the 39 required for a win. We show validation wings because the held-out Transolver lacked position features. Against AeroJEPA on 424 held-out wing shapes, the grid scored **0.0914 vs 0.1097** in one run each.

All baselines were trained here. The [evaluation protocol](benchmarks/) explains the training budgets, splits and metrics. Some published schedules run longer.

## GPU implementation

The [CUDA C++ kernels](gpu/csrc/) implement nearest-neighbor search and local attention. A separate [NVIDIA Warp check](gpu/warp_residual.py) measures how closely the predicted velocity field conserves mass.

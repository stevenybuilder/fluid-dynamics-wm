# Model guide

Each task has its own weights. All three models encode a 3D volume once and interpolate the resulting grid at query locations. The decoder and training objective depend on what the query asks for.

| Task | Input | Latent representation | Output |
| --- | --- | --- | --- |
| [Server rooms](rooms/) | Wall distance and position features | 120 × 12 × 10 cells, 32 features each | Temperature, pressure, velocity |
| [3D wakes](wakes/) | An observed flow field, geometry and Reynolds number | 24 × 16 × 8 cells, 5 features each | Future pressure, density, velocity |
| [Surfaces](surfaces/) | Samples of a surface and its flow conditions | 16 features per cell, with local geometry and attention | Surface pressure and friction |

Start with [room training](rooms/train.py) to see the encoder and query decoder together. For the time-dependent extension, follow the residual predictor in [the forecaster](wakes/pnm/forecaster.py). For the surface extension, see the local geometry features and anchor attention in [LatSurf](surfaces/latsurf.py).

Training requires external datasets and a CUDA environment. To check the reported numbers without training, use the [benchmark script](../benchmarks/).

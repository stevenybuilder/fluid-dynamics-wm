# Surface flow

[LatSurf](latsurf.py) combines three inputs at a query point. Interpolated grid features describe the surrounding flow, nearby points supply local geometry, and attention to surface anchors provides context from the rest of the shape. Each benchmark trains its own weights.

| Benchmark | Entry point | Inputs and settings |
| --- | --- | --- |
| DrivAerML | [cars.py](cars.py) | Set `DRIVAER_DATA` to the prepared data and `AERO_ROOT` to PhysicsNeMo’s `examples/cfd/external_aerodynamics`. The final configuration uses `--run latsurf_final`. |
| SuperWing | [wings.py](wings.py) | Set `SUPERWING_DATA` to the dataset and `PNM_RECIPE` to the AeroJEPA recipe directory. Use `--run ls4_final`. |
| HiLiftAeroML subset | [aircraft.py](aircraft.py) | [Prepare the subset](prepare_aircraft.py) on a GPU host. The model receives angle of attack and Mach number at each query. The subset omits surface normals. |

These trainers depend on the external data layouts and PhysicsNeMo recipes. The [GPU kernels](../../gpu/) accelerate the neighborhood lookup. Use the [benchmark protocol](../../benchmarks/) for the scoring rules and the distinction between validation and held-out wing results.

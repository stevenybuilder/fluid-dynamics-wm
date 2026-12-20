# Turbulent wake forecasting

The [forecaster](pnm/forecaster.py) encodes one TurtLES frame. A residual predictor advances the grid, and a point decoder maps the forecast back to pressure, density and velocity. The [Transolver baseline](pnm/transolver.py) advances the flow directly on sampled nodes using two observed frames.

## Training inputs

The original runs used [these dependencies](requirements.txt) and the PhysicsNeMo AeroJEPA recipe. Set `PNM_RECIPE` to the absolute path of `examples/cfd/external_aerodynamics/aerojepa` in the PhysicsNeMo checkout. The [reader](pnm/turtles.py) describes the block layout, coordinates and case metadata.

The training commands below require an existing staged TurtLES dataset, a trusted reference checkpoint containing the original data configuration and normalization, and a JSON file with the ordered training IDs under `cases`. Set `REF` and `CASES` to the two absolute file paths. These artifacts are external to this repository. The [saved score tables](../../benchmarks/) require none of them.

From this directory, on a prepared CUDA host, use the same 22 cases for both models.

```bash
python3 -m pnm.forecaster train --ref "$REF" --cases "$CASES" --out runs/grid \
  --grid 96,64,32 --stride 4 --c 5 --steps 8000 --objective jepa
python3 -m pnm.transolver train --ref "$REF" --cases "$CASES" --out runs/transolver \
  --layers 10 --hidden 320 --slices 64 --loss relative_l2_mse --steps 9250
```

## What the predictor experiment measures

The JEPA objective matches the predicted grid to the encoded future frame. In the ablation, we froze the encoder and decoder and trained a new predictor. The forecaster supports this with `--init-from` and `--freeze-encdec 1`. Compare the field objective (`--objective recon`) with latent prediction (`--objective jepa --w-sig 0`) to isolate the prediction term.

[Validation results](../../benchmarks/scores/predictor_validation.csv) give the late error for each wake. [Field scoring](pnm/evaluate.py) normalizes the errors by the spread of the true field.

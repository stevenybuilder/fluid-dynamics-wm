# Benchmark protocol

Run `python3 benchmarks/reproduce.py` from the repository root. Each [CSV](scores/) pairs models by case. The script checks case counts, duplicate IDs and invalid errors before aggregating scores. It uses saved evaluations, so it never opens a dataset or scores a checkpoint.

## How to read the tables

| File | Cases | What each value measures |
| --- | ---: | --- |
| [Room test](scores/rooms_test.csv) | 192 | Temperature MAE in °C on a fixed sample of valid points in each room. One hour per model on 96 training rooms. |
| [Room validation](scores/rooms_validation.csv) | 24 | Same metric. Column names give model, training rooms, minutes and run number. Ranges use the lowest and highest run means. |
| [Wake test](scores/wakes_test.csv) | 37 | Per-wake normalized RMSE. Column names give model, run and inclusive forecast window. |
| [Predictor validation](scores/predictor_validation.csv) | 10 | Steps 51–99 with a frozen encoder and decoder, two predictor runs per condition. |
| [Aircraft test](scores/aircraft_test.csv) | 108 | Relative L2 averaged over pressure and skin friction for 11 held-out shapes. Mean over cases, then two runs. |
| [Car test](scores/cars_test.csv) | 50 | Mean of the area-weighted relative L2 errors for pressure and wall shear stress. |
| [Wing validation](scores/wings_validation.csv) | 2,931 | Mean relative L2 over three surface coefficients, with position features available to Transolver. |
| [Wing test](scores/wings_test.csv) | 2,871 | Same metric on 424 unseen shapes, comparing the latent grid with AeroJEPA. |

We trained each baseline on the same cases as its counterpart. Surface runs used 2.5 hours on cars and wings and three hours on aircraft. The held-out AeroJEPA wing baseline trained for 20 passes. We scored the surface test splits in 32-bit precision.

For paired comparisons we required lower error on at least 78% of cases and a 95% paired bootstrap interval excluding zero. Repeated conditions on the same geometry are grouped by shape for the paired analysis. The script reproduces the descriptive means and counts. It does not refit confidence intervals.

## Wake forecasts

For each field at each scored frame we divide the error norm by the norm of the true field after subtracting its spatial mean. We average over pressure, density and three velocity components, then over frames within each window and finally over wakes. See the [field scorer](../models/wakes/pnm/evaluate.py).

The held-out runs used 22 training wakes. The grid used 8,000 updates from one observed frame. Transolver used 9,250 updates and two observed frames. We evaluated 37 of 40 official test wakes. Only ten had data for steps 100–199.

In the predictor experiment, `field` uses only field supervision and `latent` adds latent prediction. Both use the same frozen encoder trained without the latent loss. The `reencoded` column uses the field-only predictor and sends its decoded forecast back through the encoder every ten steps. The recovered fraction is (field error − re-encoded error) / (field error − latent error), using mean errors within each run.

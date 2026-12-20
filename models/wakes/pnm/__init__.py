"""Time-evolving AeroJEPA built from PhysicsNeMo's AeroJEPA modules (pinned commit f894513)."""

import os
import sys

import torch.fx.experimental.symbolic_shapes as _ss

# PhysicsNeMo f894513 declares torch>=2.13; the box has torch 2.7.1. The only import that breaks is
# physicsnemo/utils/_chunked_sdpa.py (FLARE attention, unused by AeroJEPA), which needs this helper.
if not hasattr(_ss, "has_static_value"):
    _ss.has_static_value = lambda a: isinstance(a, (bool, int, float))  # eager-mode equivalent

RECIPE_DIR = os.environ.get(
    "PNM_RECIPE", "/content/pnm/src_physicsnemo/examples/cfd/external_aerodynamics/aerojepa"
)
if RECIPE_DIR not in sys.path:
    sys.path.append(RECIPE_DIR)  # the recipe's src.losses (SIGReg, latent loss, relative L2 + MSE)

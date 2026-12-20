# GPU implementation

| Operation | Implementation | Check |
| --- | --- | --- |
| Exact nearest neighbors | [CUDA search](csrc/knn.cu) and [PyTorch wrapper](knn_ops.py) | [Compare against a float64 reference](test_knn.py) |
| Grid search and local attention | [Grid search](csrc/grid_knn.cu), [attention](csrc/local_attn.cu) and [query wrapper](query_ops.py) | [Query tests](test_query.py) |
| Mass conservation | [NVIDIA Warp residual](warp_residual.py) | Compare finite differences with NumPy and PyTorch on valid fluid cells. |

The Warp diagnostic computes the divergence of the predicted velocity field. It uses centered differences inside the fluid and one-sided differences near walls. It is separate from the model training objective.

The kernel tests require CUDA, a C++ toolchain, PyTorch, PhysicsNeMo, Warp and pytest. From the repository root on a configured GPU host, run `python3 -m pytest gpu/test_knn.py gpu/test_query.py -q`.

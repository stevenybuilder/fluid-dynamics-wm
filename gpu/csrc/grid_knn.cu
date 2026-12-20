// CUDA launch of grid_query (grid_knn.h): one thread per query, best-K list in registers (K is a template constant).
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include "grid_knn.h"

template <int K>
__global__ void grid_knn_kernel(GridView g, const float* __restrict__ qry, int n_qry,
                                int64_t* __restrict__ out_idx, float* __restrict__ out_d2, int* __restrict__ rings) {
  const int q = blockIdx.x * blockDim.x + threadIdx.x;
  if (q >= n_qry) return;
  float bd[K];
  int bi[K];
  const int r = grid_query<K>(g, qry[3 * q], qry[3 * q + 1], qry[3 * q + 2], bd, bi);
  const int64_t o = (int64_t)q * K;
#pragma unroll
  for (int s = 0; s < K; ++s) { out_idx[o + s] = bi[s]; out_d2[o + s] = bd[s]; }
  if (rings) rings[q] = r;
}

std::vector<torch::Tensor> grid_knn_cuda(torch::Tensor pts, torch::Tensor order, torch::Tensor start, torch::Tensor qry,
                                         double lox, double loy, double loz, double h, double slack,
                                         int64_t gx, int64_t gy, int64_t gz, int64_t K, bool want_rings) {
  TORCH_CHECK(pts.is_cuda() && order.is_cuda() && start.is_cuda() && qry.is_cuda(), "CUDA tensors expected");
  TORCH_CHECK(pts.scalar_type() == torch::kFloat && qry.scalar_type() == torch::kFloat, "float32 expected");
  TORCH_CHECK(order.scalar_type() == torch::kInt && start.scalar_type() == torch::kInt, "int32 order/start expected");
  TORCH_CHECK(start.numel() == gx * gy * gz + 1, "start must have ncell + 1 entries");
  pts = pts.contiguous(); qry = qry.contiguous();
  const int n_qry = qry.size(0);
  auto idx = torch::empty({n_qry, K}, qry.options().dtype(torch::kLong));
  auto d2 = torch::empty({n_qry, K}, qry.options());
  auto rings = torch::empty({want_rings ? n_qry : 0}, qry.options().dtype(torch::kInt));
  if (n_qry == 0) return {idx, d2, rings};
  GridView g{pts.data_ptr<float>(), order.data_ptr<int>(), start.data_ptr<int>(), (float)lox, (float)loy, (float)loz,
             (float)h, (float)slack, (int)gx, (int)gy, (int)gz};
  const int threads = 128, blocks = (n_qry + threads - 1) / threads;
  auto stream = at::cuda::getCurrentCUDAStream();
  int* rp = want_rings ? rings.data_ptr<int>() : nullptr;
#define GLAUNCH(KK) grid_knn_kernel<KK><<<blocks, threads, 0, stream>>>(g, qry.data_ptr<float>(), n_qry, \
      idx.data_ptr<int64_t>(), d2.data_ptr<float>(), rp)
  switch (K) {
    case 8: GLAUNCH(8); break;
    case 16: GLAUNCH(16); break;
    case 32: GLAUNCH(32); break;
    case 64: GLAUNCH(64); break;
    default: TORCH_CHECK(false, "K must be 8, 16, 32 or 64");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {idx, d2, rings};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("grid_knn", &grid_knn_cuda); }

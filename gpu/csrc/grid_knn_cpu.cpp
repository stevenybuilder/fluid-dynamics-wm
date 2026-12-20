// CPU launch of the same grid_query (grid_knn.h) used by the CUDA kernel: the CPU fallback, and the way the
// search logic is tested on a machine without a free GPU. Parallel over queries with torch's thread pool.
#include <torch/extension.h>
#include <ATen/Parallel.h>
#include "grid_knn.h"

template <int K>
static void run(const GridView& g, const float* qry, int64_t n, int64_t* oi, float* od, int* rings) {
  at::parallel_for(0, n, 256, [&](int64_t a, int64_t b) {
    float bd[K];
    int bi[K];
    for (int64_t q = a; q < b; ++q) {
      const int r = grid_query<K>(g, qry[3 * q], qry[3 * q + 1], qry[3 * q + 2], bd, bi);
      for (int s = 0; s < K; ++s) { oi[q * K + s] = bi[s]; od[q * K + s] = bd[s]; }
      if (rings) rings[q] = r;
    }
  });
}

std::vector<torch::Tensor> grid_knn_cpu(torch::Tensor pts, torch::Tensor order, torch::Tensor start, torch::Tensor qry,
                                        double lox, double loy, double loz, double h, double slack,
                                        int64_t gx, int64_t gy, int64_t gz, int64_t K, bool want_rings) {
  TORCH_CHECK(!pts.is_cuda() && !qry.is_cuda(), "CPU tensors expected");
  TORCH_CHECK(pts.scalar_type() == torch::kFloat && qry.scalar_type() == torch::kFloat, "float32 expected");
  TORCH_CHECK(order.scalar_type() == torch::kInt && start.scalar_type() == torch::kInt, "int32 order/start expected");
  TORCH_CHECK(start.numel() == gx * gy * gz + 1, "start must have ncell + 1 entries");
  pts = pts.contiguous(); qry = qry.contiguous(); order = order.contiguous(); start = start.contiguous();
  const int64_t n = qry.size(0);
  auto idx = torch::empty({n, K}, qry.options().dtype(torch::kLong));
  auto d2 = torch::empty({n, K}, qry.options());
  auto rings = torch::empty({want_rings ? n : 0}, qry.options().dtype(torch::kInt));
  GridView g{pts.data_ptr<float>(), order.data_ptr<int>(), start.data_ptr<int>(), (float)lox, (float)loy, (float)loz,
             (float)h, (float)slack, (int)gx, (int)gy, (int)gz};
  int* rp = want_rings ? rings.data_ptr<int>() : nullptr;
  switch (K) {
    case 8: run<8>(g, qry.data_ptr<float>(), n, idx.data_ptr<int64_t>(), d2.data_ptr<float>(), rp); break;
    case 16: run<16>(g, qry.data_ptr<float>(), n, idx.data_ptr<int64_t>(), d2.data_ptr<float>(), rp); break;
    case 32: run<32>(g, qry.data_ptr<float>(), n, idx.data_ptr<int64_t>(), d2.data_ptr<float>(), rp); break;
    case 64: run<64>(g, qry.data_ptr<float>(), n, idx.data_ptr<int64_t>(), d2.data_ptr<float>(), rp); break;
    default: TORCH_CHECK(false, "K must be 8, 16, 32 or 64");
  }
  return {idx, d2, rings};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("grid_knn", &grid_knn_cpu); }

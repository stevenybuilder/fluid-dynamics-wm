// Brute-force k-nearest neighbours in 3-D, fused: distances are never written to memory.
// For each query, return the K closest points (indices and Euclidean distances, ascending).
//
// Work split:  one thread  = one query (keeps its best-K list in registers)
//              one block   = 128 queries; the block loads points into shared memory one tile at a time
//              blockIdx.y  = which slice of the point list this block scans ("split"). With few queries
//                            (the decoder calls kNN in chunks of 4,096) one block row would leave most of
//                            the GPU's 128 SMs idle, so the point list is cut into S slices and each slice
//                            gives its own best-K. The S partial lists are merged afterwards (knn_ops.py).
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

constexpr int THREADS = 128;   // threads per block = queries per block = points per shared-memory tile

template <int K>
__global__ void knn_kernel(const float* __restrict__ pts, int n_pts,      // (n_pts, 3) row-major
                           const float* __restrict__ qry, int n_qry,      // (n_qry, 3)
                           int pts_per_split,                             // points scanned by one block row
                           int64_t* __restrict__ out_idx,                 // (S, n_qry, K)
                           float* __restrict__ out_d2) {                  // (S, n_qry, K) squared distances
  __shared__ float tile[THREADS * 3];                // a tile of points, visible to all threads of the block
  const int q = blockIdx.x * THREADS + threadIdx.x;  // the query this thread owns
  const bool active = q < n_qry;                     // the last block may have spare threads
  float qx = 0.f, qy = 0.f, qz = 0.f;
  if (active) { qx = qry[3 * q]; qy = qry[3 * q + 1]; qz = qry[3 * q + 2]; }

  float best_d[K];                                   // sorted ascending; with fixed K and unrolled loops
  int   best_i[K];                                   // the compiler keeps both arrays in registers
#pragma unroll
  for (int s = 0; s < K; ++s) { best_d[s] = INFINITY; best_i[s] = -1; }

  const int lo = blockIdx.y * pts_per_split;                  // this block row's slice of the points
  const int hi = min(n_pts, lo + pts_per_split);
  for (int base = lo; base < hi; base += THREADS) {
    const int p = base + threadIdx.x;                         // every thread copies one point to shared memory
    if (p < hi) {
      tile[3 * threadIdx.x]     = pts[3 * p];
      tile[3 * threadIdx.x + 1] = pts[3 * p + 1];
      tile[3 * threadIdx.x + 2] = pts[3 * p + 2];
    }
    __syncthreads();                                          // tile complete before anyone reads it
    const int m = min(THREADS, hi - base);
    if (active) {
      for (int j = 0; j < m; ++j) {                           // all threads read the same point: a broadcast
        const float dx = tile[3 * j] - qx, dy = tile[3 * j + 1] - qy, dz = tile[3 * j + 2] - qz;
        float d = dx * dx + dy * dy + dz * dz;
        if (d < best_d[K - 1]) {                              // rare once the list is warm: most points stop here
          int i = base + j;
#pragma unroll
          for (int s = 0; s < K; ++s) {                       // insert by swapping down the sorted list:
            if (d < best_d[s]) {                              // the displaced entry carries on to the next slot,
              const float td = best_d[s]; best_d[s] = d; d = td;   // the old worst falls off the end
              const int ti = best_i[s]; best_i[s] = i; i = ti;
            }
          }
        }
      }
    }
    __syncthreads();                                          // everyone done with the tile before it is reused
  }
  if (active) {
    const int64_t o = ((int64_t)blockIdx.y * n_qry + q) * K;
#pragma unroll
    for (int s = 0; s < K; ++s) { out_idx[o + s] = best_i[s]; out_d2[o + s] = best_d[s]; }
  }
}

// Launch for one compiled K (8, 16, 32 or 64); returns partial lists (S, n_qry, K).
std::vector<torch::Tensor> knn_partial(torch::Tensor pts, torch::Tensor qry, int64_t K, int64_t splits) {
  TORCH_CHECK(pts.is_cuda() && qry.is_cuda(), "CUDA tensors expected");
  TORCH_CHECK(pts.scalar_type() == torch::kFloat && qry.scalar_type() == torch::kFloat, "float32 expected");
  TORCH_CHECK(pts.dim() == 2 && pts.size(1) == 3 && qry.dim() == 2 && qry.size(1) == 3, "(N, 3) expected");
  pts = pts.contiguous(); qry = qry.contiguous();
  const int n_pts = pts.size(0), n_qry = qry.size(0);
  const int per = (int)((n_pts + splits - 1) / splits);
  auto idx = torch::empty({splits, n_qry, K}, qry.options().dtype(torch::kLong));
  auto d2 = torch::empty({splits, n_qry, K}, qry.options());
  if (n_qry == 0) return {idx, d2};
  dim3 grid((n_qry + THREADS - 1) / THREADS, splits);
  auto stream = at::cuda::getCurrentCUDAStream();             // run on PyTorch's stream (keeps ordering)
#define LAUNCH(KK) knn_kernel<KK><<<grid, THREADS, 0, stream>>>(pts.data_ptr<float>(), n_pts, \
      qry.data_ptr<float>(), n_qry, per, idx.data_ptr<int64_t>(), d2.data_ptr<float>())
  switch (K) {
    case 8: LAUNCH(8); break;
    case 16: LAUNCH(16); break;
    case 32: LAUNCH(32); break;
    case 64: LAUNCH(64); break;
    default: TORCH_CHECK(false, "K must be 8, 16, 32 or 64");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {idx, d2};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("knn_partial", &knn_partial); }

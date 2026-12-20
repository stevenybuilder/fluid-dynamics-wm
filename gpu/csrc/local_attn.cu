// Inference kernels for PhysicsNeMo's local vector cross-attention (LocalTokenCrossAttentionBlock._attend).
// PhysicsNeMo's attention is not dot-product: per (query, neighbour) it runs two MLPs (pos_proj on the relative
// position, attn_proj on q - k + rel_bias). Those stay cuBLAS GEMMs; these two kernels replace everything around
// them, so the gathered K and V rows, the (q - k + rel_bias) temporaries and the (n, H, k, hd) product are never
// written to memory:
//   attn_in_kernel:  attn_in[n, j, :] = q[n, :] - kt[idx[n, j], :] + rb[n, j, :]                (gather K, fused)
//   attn_out_kernel: out[n, h*hd:(h+1)*hd] = sum_j softmax_j(logits[n, j, h]) * (vt[idx[n, j], h] + rb[n, j, h])
// kt, vt are k_proj / v_proj of the token set, computed once per token set (not per query chunk).
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

__global__ void attn_in_kernel(const float4* __restrict__ q, const float4* __restrict__ kt, const int64_t* __restrict__ idx,
                               const float4* __restrict__ rb, float4* __restrict__ out, int64_t rows, int kk, int D4) {
  const int64_t t = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;   // one thread per float4 of one (n, j) row
  if (t >= rows * D4) return;
  const int c = (int)(t % D4);
  const int64_t row = t / D4, n = row / kk;
  const float4 a = q[n * D4 + c], b = kt[idx[row] * D4 + c], r = rb[t];
  out[t] = make_float4(a.x - b.x + r.x, a.y - b.y + r.y, a.z - b.z + r.z, a.w - b.w + r.w);
}

constexpr int WARPS = 4;   // queries per block: one warp per query

__global__ void attn_out_kernel(const float* __restrict__ logits, const float4* __restrict__ vt,
                                const int64_t* __restrict__ idx, const float4* __restrict__ rb, float4* __restrict__ out,
                                int n, int kk, int H, int D4, int hd4) {
  extern __shared__ float w_all[];                       // per warp: softmax weights (kk, H)
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int q = blockIdx.x * WARPS + warp;
  if (q >= n) return;                                    // whole warp leaves together (q is uniform per warp)
  float* w = w_all + warp * kk * H;
  const float* lg = logits + (int64_t)q * kk * H;
  for (int h = lane; h < H; h += 32) {                   // softmax over the kk neighbours, one lane per head
    float m = -INFINITY;
    for (int j = 0; j < kk; ++j) m = fmaxf(m, lg[j * H + h]);
    float s = 0.f;
    for (int j = 0; j < kk; ++j) { const float e = expf(lg[j * H + h] - m); w[j * H + h] = e; s += e; }
    const float inv = 1.f / s;
    for (int j = 0; j < kk; ++j) w[j * H + h] *= inv;
  }
  __syncwarp();
  const int64_t base = (int64_t)q * kk;
  for (int c = lane; c < D4; c += 32) {                  // each lane owns 4 channels; lanes read rows coalesced
    const int h = c / hd4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int j = 0; j < kk; ++j) {
      const float wj = w[j * H + h];
      const float4 v = vt[idx[base + j] * D4 + c], r = rb[(base + j) * D4 + c];
      acc.x += wj * (v.x + r.x); acc.y += wj * (v.y + r.y); acc.z += wj * (v.z + r.z); acc.w += wj * (v.w + r.w);
    }
    out[(int64_t)q * D4 + c] = acc;
  }
}

static void check(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous(), name, " must be a contiguous CUDA tensor");
}

torch::Tensor attn_in(torch::Tensor q, torch::Tensor kt, torch::Tensor idx, torch::Tensor rb) {
  check(q, "q"); check(kt, "kt"); check(idx, "idx"); check(rb, "rb");
  TORCH_CHECK(q.scalar_type() == torch::kFloat && kt.scalar_type() == torch::kFloat && rb.scalar_type() == torch::kFloat, "float32 expected");
  TORCH_CHECK(idx.scalar_type() == torch::kLong, "int64 idx expected");
  const int64_t n = q.size(0), D = q.size(1), kk = idx.size(1);
  TORCH_CHECK(D % 4 == 0, "feature width must be a multiple of 4");
  auto out = torch::empty({n, kk, D}, q.options());
  const int64_t total = n * kk * (D / 4);
  if (total == 0) return out;
  const int threads = 256;
  attn_in_kernel<<<(unsigned)((total + threads - 1) / threads), threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      (const float4*)q.data_ptr<float>(), (const float4*)kt.data_ptr<float>(), idx.data_ptr<int64_t>(),
      (const float4*)rb.data_ptr<float>(), (float4*)out.data_ptr<float>(), n * kk, (int)kk, (int)(D / 4));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor attn_out(torch::Tensor logits, torch::Tensor vt, torch::Tensor idx, torch::Tensor rb) {
  check(logits, "logits"); check(vt, "vt"); check(idx, "idx"); check(rb, "rb");
  TORCH_CHECK(logits.scalar_type() == torch::kFloat && vt.scalar_type() == torch::kFloat && rb.scalar_type() == torch::kFloat, "float32 expected");
  const int64_t n = rb.size(0), kk = rb.size(1), D = rb.size(2), H = logits.size(2);
  TORCH_CHECK(D % H == 0 && (D / H) % 4 == 0, "head width must be a multiple of 4");
  auto out = torch::empty({n, D}, rb.options());
  if (n == 0) return out;
  const size_t shmem = (size_t)WARPS * kk * H * sizeof(float);
  attn_out_kernel<<<(unsigned)((n + WARPS - 1) / WARPS), WARPS * 32, shmem, at::cuda::getCurrentCUDAStream()>>>(
      logits.data_ptr<float>(), (const float4*)vt.data_ptr<float>(), idx.data_ptr<int64_t>(),
      (const float4*)rb.data_ptr<float>(), (float4*)out.data_ptr<float>(), (int)n, (int)kk, (int)H, (int)(D / 4),
      (int)(D / H / 4));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("attn_in", &attn_in);
  m.def("attn_out", &attn_out);
}

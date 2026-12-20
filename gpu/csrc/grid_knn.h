// Exact k-nearest-neighbour query on a uniform grid (cell list), shared by the CUDA kernel (grid_knn.cu) and the
// CPU loop (grid_knn_cpu.cpp): the same function runs on both, so CPU tests check the code the GPU runs.
//
// The points (token centres) are sorted by grid cell once per token set (query_ops.build_grid). A query starts in
// its own cell and visits cells ring by ring (ring r = cells at Chebyshev distance exactly r). After ring r, every
// unvisited cell lies beyond one face of the (2r+1)^3 block already searched, so no unvisited point can be closer
// than the query's distance to the nearest such face. Once the K-th best distance is within that bound, the
// answer is final: the same neighbours as brute force (ties aside). Cost per query depends on the local number of
// points per cell, not on the total number of points.
#pragma once
#include <cstdint>
#include <cmath>

#ifdef __CUDACC__
#define GQ_HD __host__ __device__ __forceinline__
#else
#define GQ_HD inline
#endif

struct GridView {
  const float* pts;    // (n, 3) points sorted by cell id
  const int* order;    // (n,) sorted position -> original point index
  const int* start;    // (ncell + 1,) sorted positions of cell c are start[c] .. start[c+1]-1
  float lox, loy, loz, h, slack;   // grid origin, cell size, rounding slack on the stopping bound
  int gx, gy, gz;                  // cells per axis (cell id = (z * gy + y) * gx + x)
};

GQ_HD int gq_cell(float q, float lo, float inv_h, int g) {
  float f = (q - lo) * inv_h;
  f = fminf(fmaxf(f, -1.0f), (float)g);         // far-away queries: clamp before the int cast
  int c = (int)floorf(f);
  return c < 0 ? 0 : (c > g - 1 ? g - 1 : c);
}

template <int K>
GQ_HD void gq_scan_cell(const GridView& g, int c, float qx, float qy, float qz, float* bd, int* bi) {
  const int a = g.start[c], b = g.start[c + 1];
  for (int p = a; p < b; ++p) {
    const float dx = g.pts[3 * p] - qx, dy = g.pts[3 * p + 1] - qy, dz = g.pts[3 * p + 2] - qz;
    float d = dx * dx + dy * dy + dz * dz;
    if (d < bd[K - 1]) {                         // insert by swapping down the sorted list (as csrc/knn.cu)
      int i = g.order[p];
#pragma unroll
      for (int s = 0; s < K; ++s) {
        if (d < bd[s]) {
          const float td = bd[s]; bd[s] = d; d = td;
          const int ti = bi[s]; bi[s] = i; i = ti;
        }
      }
    }
  }
}

// Returns the number of rings searched (for diagnostics). bd: squared distances ascending, bi: original indices.
template <int K>
GQ_HD int grid_query(const GridView& g, float qx, float qy, float qz, float* bd, int* bi) {
#pragma unroll
  for (int s = 0; s < K; ++s) { bd[s] = INFINITY; bi[s] = -1; }
  const float inv_h = 1.0f / g.h;
  const int cx = gq_cell(qx, g.lox, inv_h, g.gx), cy = gq_cell(qy, g.loy, inv_h, g.gy), cz = gq_cell(qz, g.loz, inv_h, g.gz);
  for (int r = 0;; ++r) {
    const int x0 = cx - r < 0 ? 0 : cx - r, x1 = cx + r > g.gx - 1 ? g.gx - 1 : cx + r;
    const int y0 = cy - r < 0 ? 0 : cy - r, y1 = cy + r > g.gy - 1 ? g.gy - 1 : cy + r;
    const int z0 = cz - r < 0 ? 0 : cz - r, z1 = cz + r > g.gz - 1 ? g.gz - 1 : cz + r;
    for (int z = z0; z <= z1; ++z) {
      const bool zs = (z == cz - r) || (z == cz + r);
      for (int y = y0; y <= y1; ++y) {
        const int row = (z * g.gy + y) * g.gx;
        if (zs || y == cy - r || y == cy + r) {  // a whole row of the shell
          for (int x = x0; x <= x1; ++x) gq_scan_cell<K>(g, row + x, qx, qy, qz, bd, bi);
        } else {                                 // interior row: only its two ends are on the shell
          if (cx - r >= 0) gq_scan_cell<K>(g, row + cx - r, qx, qy, qz, bd, bi);
          if (r > 0 && cx + r <= g.gx - 1) gq_scan_cell<K>(g, row + cx + r, qx, qy, qz, bd, bi);
        }
      }
    }
    // Lower bound on the distance to any unvisited cell: the nearest block face with cells beyond it.
    float bound = INFINITY;
    bool more = false;
    if (cx - r > 0)        { more = true; bound = fminf(bound, qx - (g.lox + (cx - r) * g.h)); }
    if (cx + r < g.gx - 1) { more = true; bound = fminf(bound, (g.lox + (cx + r + 1) * g.h) - qx); }
    if (cy - r > 0)        { more = true; bound = fminf(bound, qy - (g.loy + (cy - r) * g.h)); }
    if (cy + r < g.gy - 1) { more = true; bound = fminf(bound, (g.loy + (cy + r + 1) * g.h) - qy); }
    if (cz - r > 0)        { more = true; bound = fminf(bound, qz - (g.loz + (cz - r) * g.h)); }
    if (cz + r < g.gz - 1) { more = true; bound = fminf(bound, (g.loz + (cz + r + 1) * g.h) - qz); }
    if (!more) return r + 1;                     // the block covers the whole grid: every point was seen
    bound = fmaxf(bound - g.slack, 0.0f);
    if (bd[K - 1] <= bound * bound) return r + 1;
  }
}

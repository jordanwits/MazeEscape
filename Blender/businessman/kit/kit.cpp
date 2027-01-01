// Native helpers for building clothed characters: cloth physics, collision fields, BVH queries, UV rasterising.
// Built by build_kit.bat into kit.dll and called from Python through ctypes (see kit.py).
//
// Cloth: small-step XPBD on triangle meshes. Each triangle keeps its rest shape in flat pattern space, with
// separate warp / weft / shear stiffness, so garments are cut from real 2D pattern pieces and hang like them.
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstring>
#include <cstdio>
#include <cstdint>
#include <omp.h>
#define API extern "C" __declspec(dllexport)

struct V3 { double x, y, z; };
static inline V3 operator+(V3 a, V3 b) { return { a.x + b.x, a.y + b.y, a.z + b.z }; }
static inline V3 operator-(V3 a, V3 b) { return { a.x - b.x, a.y - b.y, a.z - b.z }; }
static inline V3 operator*(V3 a, double s) { return { a.x * s, a.y * s, a.z * s }; }
static inline V3 operator*(double s, V3 a) { return { a.x * s, a.y * s, a.z * s }; }
static inline V3& operator+=(V3& a, V3 b) { a.x += b.x; a.y += b.y; a.z += b.z; return a; }
static inline V3& operator-=(V3& a, V3 b) { a.x -= b.x; a.y -= b.y; a.z -= b.z; return a; }
static inline double dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline V3 cross(V3 a, V3 b) { return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x }; }
static inline double len2(V3 a) { return dot(a, a); }
static inline double len(V3 a) { return std::sqrt(dot(a, a)); }
static inline V3 norm(V3 a) { double l = len(a); return l > 1e-30 ? a * (1.0 / l) : V3{ 0, 0, 0 }; }

// ------------------------------------------------------------------------------------------------ closest point
static double closest_tri(V3 p, V3 a, V3 b, V3 c, V3& cp, double* w)
{
    V3 ab = b - a, ac = c - a, ap = p - a;
    double d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0 && d2 <= 0) { cp = a; w[0] = 1; w[1] = w[2] = 0; return len2(p - cp); }
    V3 bp = p - b; double d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0 && d4 <= d3) { cp = b; w[1] = 1; w[0] = w[2] = 0; return len2(p - cp); }
    double vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) { double v = d1 / (d1 - d3); cp = a + ab * v; w[0] = 1 - v; w[1] = v; w[2] = 0; return len2(p - cp); }
    V3 cpv = p - c; double d5 = dot(ab, cpv), d6 = dot(ac, cpv);
    if (d6 >= 0 && d5 <= d6) { cp = c; w[2] = 1; w[0] = w[1] = 0; return len2(p - cp); }
    double vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) { double v = d2 / (d2 - d6); cp = a + ac * v; w[0] = 1 - v; w[1] = 0; w[2] = v; return len2(p - cp); }
    double va = d3 * d6 - d5 * d4;
    if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) { double v = (d4 - d3) / ((d4 - d3) + (d5 - d6)); cp = b + (c - b) * v; w[0] = 0; w[1] = 1 - v; w[2] = v; return len2(p - cp); }
    double dn = 1.0 / (va + vb + vc), v = vb * dn, t = vc * dn;
    cp = a + ab * v + ac * t; w[0] = 1 - v - t; w[1] = v; w[2] = t; return len2(p - cp);
}

// ------------------------------------------------------------------------------------------------ signed distance
// Unsigned distance is exact inside `band`. Outside / inside is decided by flooding in from the box edge through
// space further than `rc` from any surface, so gaps narrower than 2*rc (a hem over jeans, a neck hole) read as solid.
API void sdf_build(int nv, const double* X, int nt, const int* T, const double* N, const double* org, double h,
                   const int* dim, double band, double rc, float* out)
{
    const V3* x = (const V3*)X; const V3* n = (const V3*)N;
    const int nx = dim[0], ny = dim[1], nz = dim[2];
    const size_t size = (size_t)nx * ny * nz;
    std::vector<float> d2(size, (float)(band * band));
    std::vector<signed char> sg(size, 1);
    const int slab = 8, ns = (nz + slab - 1) / slab;
#pragma omp parallel for schedule(dynamic)
    for (int s = 0; s < ns; s++) {
        int k0 = s * slab, k1 = std::min(nz, k0 + slab) - 1;
        for (int t = 0; t < nt; t++) {
            V3 a = x[T[3 * t]], b = x[T[3 * t + 1]], c = x[T[3 * t + 2]];
            double lo[3] = { std::min(a.x, std::min(b.x, c.x)), std::min(a.y, std::min(b.y, c.y)), std::min(a.z, std::min(b.z, c.z)) };
            double hi[3] = { std::max(a.x, std::max(b.x, c.x)), std::max(a.y, std::max(b.y, c.y)), std::max(a.z, std::max(b.z, c.z)) };
            int i0[3], i1[3]; const int lim[3] = { nx, ny, nz };
            for (int q = 0; q < 3; q++) {
                i0[q] = std::max(0, (int)std::ceil((lo[q] - band - org[q]) / h));
                i1[q] = std::min(lim[q] - 1, (int)std::floor((hi[q] + band - org[q]) / h));
            }
            i0[2] = std::max(i0[2], k0); i1[2] = std::min(i1[2], k1);
            for (int k = i0[2]; k <= i1[2]; k++) for (int j = i0[1]; j <= i1[1]; j++) for (int i = i0[0]; i <= i1[0]; i++) {
                V3 p = { org[0] + i * h, org[1] + j * h, org[2] + k * h }, cp; double w[3];
                double d = closest_tri(p, a, b, c, cp, w);
                size_t id = ((size_t)k * ny + j) * nx + i;
                if (d < d2[id]) {
                    d2[id] = (float)d;
                    V3 m = n[T[3 * t]] * w[0] + n[T[3 * t + 1]] * w[1] + n[T[3 * t + 2]] * w[2];
                    sg[id] = dot(p - cp, m) < 0 ? -1 : 1;
                }
            }
        }
    }
    std::vector<unsigned char> seen(size, 0); std::vector<size_t> st;
    const float rc2 = (float)(rc * rc);
    auto push = [&](int i, int j, int k) {
        size_t id = ((size_t)k * ny + j) * nx + i;
        if (!seen[id] && d2[id] > rc2) { seen[id] = 1; st.push_back(id); }
    };
    for (int k = 0; k < nz; k++) for (int j = 0; j < ny; j++) for (int i = 0; i < nx; i++)
        if (i == 0 || j == 0 || k == 0 || i == nx - 1 || j == ny - 1 || k == nz - 1) {
            // the box may slice through the body: only start from cells known to be outside, and never from a far cell on the top or bottom face
            size_t id = ((size_t)k * ny + j) * nx + i; const bool side = i == 0 || j == 0 || i == nx - 1 || j == ny - 1;
            if (d2[id] < band * band * 0.999 ? sg[id] > 0 : side) push(i, j, k);
        }
    while (!st.empty()) {
        size_t id = st.back(); st.pop_back();
        int i = (int)(id % nx), j = (int)((id / nx) % ny), k = (int)(id / ((size_t)nx * ny));
        if (i > 0) push(i - 1, j, k); if (i < nx - 1) push(i + 1, j, k);
        if (j > 0) push(i, j - 1, k); if (j < ny - 1) push(i, j + 1, k);
        if (k > 0) push(i, j, k - 1); if (k < nz - 1) push(i, j, k + 1);
    }
    // Outside = flooded cells, plus the thin shell of cells next to them on the right side of the surface. Everything else is solid, which includes
    // the air trapped between a body and the clothes on it. Solid cells measure to the outermost surface, so a trapped point is pushed all the way out.
    const float far2 = (float)(band * band * 0.999); std::vector<unsigned char> reach(seen); const int K = (int)std::ceil(rc / h) + 1;
    {
        std::vector<size_t> cur, nxt; for (size_t id = 0; id < size; id++) if (seen[id] && d2[id] < 4 * rc2) cur.push_back(id);
        for (int s = 0; s < K; s++) {
            nxt.clear();
            for (size_t id : cur) {
                int i = (int)(id % nx), j = (int)((id / nx) % ny), k = (int)(id / ((size_t)nx * ny));
                for (int dk = -1; dk <= 1; dk++) for (int dj = -1; dj <= 1; dj++) for (int di = -1; di <= 1; di++) {
                    int a = i + di, b = j + dj, c = k + dk; if (a < 0 || b < 0 || c < 0 || a >= nx || b >= ny || c >= nz) continue;
                    size_t q = ((size_t)c * ny + b) * nx + a; if (reach[q] || d2[q] > rc2 || sg[q] < 0) continue; reach[q] = 1; nxt.push_back(q);
                }
            }
            cur.swap(nxt);
        }
    }
    auto sweep = [&](std::vector<float>& e, unsigned char fixed_when, bool far_only) {
        const float w1 = (float)h, w2 = (float)(h * 1.41421356), w3 = (float)(h * 1.7320508);
        for (int pass = 0; pass < 2; pass++) {
            const int dir = pass == 0 ? 1 : -1; int off[13][3], c = 0; float wt[13];
            for (int dk = -1; dk <= 1; dk++) for (int dj = -1; dj <= 1; dj++) for (int di = -1; di <= 1; di++) {
                if (dk > 0 || (dk == 0 && (dj > 0 || (dj == 0 && di >= 0)))) continue;
                off[c][0] = di * dir; off[c][1] = dj * dir; off[c][2] = dk * dir; int m = std::abs(di) + std::abs(dj) + std::abs(dk); wt[c++] = m == 1 ? w1 : (m == 2 ? w2 : w3);
            }
            for (int kk = 0; kk < nz; kk++) { int k = dir > 0 ? kk : nz - 1 - kk;
                for (int jj = 0; jj < ny; jj++) { int j = dir > 0 ? jj : ny - 1 - jj;
                    for (int ii = 0; ii < nx; ii++) { int i = dir > 0 ? ii : nx - 1 - ii; size_t id = ((size_t)k * ny + j) * nx + i; if (far_only ? d2[id] < far2 : reach[id] == fixed_when) continue; float b = e[id];
                        for (int q = 0; q < 13; q++) { int a = i + off[q][0], bb = j + off[q][1], cc = k + off[q][2]; if (a < 0 || bb < 0 || cc < 0 || a >= nx || bb >= ny || cc >= nz) continue; b = std::min(b, e[((size_t)cc * ny + bb) * nx + a] + wt[q]); }
                        e[id] = b; } } }
        }
    };
    std::vector<float> in(size), ot(size);
#pragma omp parallel for
    for (long long id = 0; id < (long long)size; id++) { float d = std::sqrt(d2[id]); in[id] = reach[id] ? -d : 1e6f; ot[id] = d2[id] >= far2 ? 1e6f : d; }
    sweep(in, 1, false); sweep(ot, 0, true);
#pragma omp parallel for
    for (long long id = 0; id < (long long)size; id++) {
        float d = std::sqrt(d2[id]);
        if (reach[id]) out[id] = d2[id] >= far2 && ot[id] < 1e5f ? ot[id] : d;
        else out[id] = in[id] < 1e5f && (d2[id] >= far2 || in[id] > d + 1.5f * (float)h) ? -std::max(in[id], d) : -d;
    }
}

struct SDF { const float* d; double org[3]; double h; int n[3]; };
static inline double sdf_at(const SDF& s, V3 p, V3& g)
{
    double fx = (p.x - s.org[0]) / s.h, fy = (p.y - s.org[1]) / s.h, fz = (p.z - s.org[2]) / s.h;
    int i = (int)std::floor(fx), j = (int)std::floor(fy), k = (int)std::floor(fz);
    if (i < 0 || j < 0 || k < 0 || i >= s.n[0] - 1 || j >= s.n[1] - 1 || k >= s.n[2] - 1) { g = { 0, 0, 1 }; return 1.0; }
    fx -= i; fy -= j; fz -= k;
    size_t id = ((size_t)k * s.n[1] + j) * s.n[0] + i, dy = s.n[0], dz = (size_t)s.n[0] * s.n[1];
    double c000 = s.d[id], c100 = s.d[id + 1], c010 = s.d[id + dy], c110 = s.d[id + dy + 1];
    double c001 = s.d[id + dz], c101 = s.d[id + dz + 1], c011 = s.d[id + dz + dy], c111 = s.d[id + dz + dy + 1];
    double c00 = c000 + (c100 - c000) * fx, c10 = c010 + (c110 - c010) * fx, c01 = c001 + (c101 - c001) * fx, c11 = c011 + (c111 - c011) * fx;
    double c0 = c00 + (c10 - c00) * fy, c1 = c01 + (c11 - c01) * fy;
    double gx = ((c100 - c000) * (1 - fy) + (c110 - c010) * fy) * (1 - fz) + ((c101 - c001) * (1 - fy) + (c111 - c011) * fy) * fz;
    double gy = (c10 - c00) * (1 - fz) + (c11 - c01) * fz;
    g = { gx, gy, c1 - c0 };
    return c0 + (c1 - c0) * fz;
}
API void sdf_sample(const float* d, const double* org, double h, const int* dim, int nq, const double* Q, double* out, double* grad)
{
    SDF s; s.d = d; s.h = h; for (int q = 0; q < 3; q++) { s.org[q] = org[q]; s.n[q] = dim[q]; }
#pragma omp parallel for
    for (int i = 0; i < nq; i++) {
        V3 g; V3 p = ((const V3*)Q)[i]; out[i] = sdf_at(s, p, g);
        if (grad) ((V3*)grad)[i] = norm(g);
    }
}

// ------------------------------------------------------------------------------------------------ cloth
struct Colors { std::vector<int> order, start; };
static Colors colour(int nc, const int* idx, int k, int nv)
{
    std::vector<int> col(nc, 0); std::vector<uint64_t> used(nv, 0); int mc = 0;
    for (int c = 0; c < nc; c++) {
        uint64_t m = 0; for (int q = 0; q < k; q++) m |= used[idx[c * k + q]];
        int b = 0; while (b < 63 && ((m >> b) & 1)) b++;
        col[c] = b; mc = std::max(mc, b);
        for (int q = 0; q < k; q++) used[idx[c * k + q]] |= (1ull << b);
    }
    Colors C; C.start.assign(mc + 2, 0);
    for (int c = 0; c < nc; c++) C.start[col[c] + 1]++;
    for (int b = 0; b <= mc; b++) C.start[b + 1] += C.start[b];
    C.order.resize(nc); std::vector<int> at(C.start.begin(), C.start.end());
    for (int c = 0; c < nc; c++) C.order[at[col[c]]++] = c;
    return C;
}

struct ClothParams {            // mirrored field for field in kit.py
    double dt;                  // frame length, s
    double gravity;             // m/s^2, downwards
    double damping;             // velocity damping, 1/s
    double thickness;           // gap kept to the collider, m
    double friction;            // against the collider
    double self_dist;           // gap kept between cloth layers, m (0 = off)
    double self_friction;
    double max_push;            // collider push-out per substep, m
    double max_speed;           // m/s
    double plastic;             // share of the bend beyond `yield_angle` that becomes a permanent crease, per second
    double yield_angle;         // rad
    int frames, substeps, stretch_iters, self_every, threads, bend_clamp_unused;
};

API int cloth_run(const ClothParams* P, int nv, double* X, double* V, const double* W,
                  int nt, const int* T, const double* Dminv, const double* triK /*nt*5: area, ku, kv, ks, su, (sv follows)*/, const double* triSv,
                  int nb, const int* B, double* bendRest, const double* bendK,
                  int np, const int* PR, const double* pairRest, const double* pairK,
                  int npin, const int* pin, const double* pinA, const double* pinB, const double* pinK,
                  const float* sdf, const double* sorg, double sh, const int* sdim, const double* colMask,
                  const int* layerOf, double* stats)
{
    omp_set_num_threads(std::max(1, P->threads));
    V3* x = (V3*)X; V3* v = (V3*)V;
    std::vector<V3> p(nv);
    Colors ct = colour(nt, T, 3, nv), cb = colour(nb, B, 4, nv), cp = colour(np, PR, 2, nv);
    SDF S; S.d = sdf; S.h = sh; if (sdf) for (int q = 0; q < 3; q++) { S.org[q] = sorg[q]; S.n[q] = sdim[q]; }
    const double dt = P->dt / P->substeps, idt2 = 1.0 / (dt * dt);

    // Two rings of neighbours never repel each other: they are the same bit of cloth.
    std::vector<std::vector<int>> ring;
    if (P->self_dist > 0) {
        std::vector<std::vector<int>> r1(nv);
        for (int t = 0; t < nt; t++) for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) if (a != b) r1[T[3 * t + a]].push_back(T[3 * t + b]);
        for (int c = 0; c < np; c++) { r1[PR[2 * c]].push_back(PR[2 * c + 1]); r1[PR[2 * c + 1]].push_back(PR[2 * c]); }
        for (auto& r : r1) { std::sort(r.begin(), r.end()); r.erase(std::unique(r.begin(), r.end()), r.end()); }
        ring.resize(nv);
#pragma omp parallel for schedule(dynamic, 256)
        for (int i = 0; i < nv; i++) {
            auto& r = ring[i];
            for (int a : r1[i]) { r.push_back(a); for (int b : r1[a]) r.push_back(b); }
            std::sort(r.begin(), r.end()); r.erase(std::unique(r.begin(), r.end()), r.end());
        }
    }
    std::vector<int> pairs; Colors cs; int since = 1 << 30;
    std::vector<int> cellStart, cellItem, cellOf(nv);
    const int HS = 1 << 17;
    double maxSpeedSeen = 0;

    for (int f = 0; f < P->frames; f++) {
        const double fa = P->frames > 1 ? (double)f / (P->frames - 1) : 1.0;
        for (int s = 0; s < P->substeps; s++) {
            const double damp = std::exp(-P->damping * dt), vmax = P->max_speed;
#pragma omp parallel for schedule(static)
            for (int i = 0; i < nv; i++) {
                p[i] = x[i];
                if (W[i] <= 0) { v[i] = { 0, 0, 0 }; continue; }
                v[i].z -= P->gravity * dt; v[i] = v[i] * damp;
                double l = len(v[i]); if (l > vmax) v[i] = v[i] * (vmax / l);
                x[i] += v[i] * dt;
            }
            // --- warp, weft and shear, per triangle, measured against the flat pattern
            for (int it = 0; it < P->stretch_iters; it++) {
                for (size_t c = 0; c + 1 < ct.start.size(); c++) {
#pragma omp parallel for schedule(static)
                    for (int o = ct.start[c]; o < ct.start[c + 1]; o++) {
                        const int t = ct.order[o]; const int i0 = T[3 * t], i1 = T[3 * t + 1], i2 = T[3 * t + 2];
                        const double w0 = W[i0], w1 = W[i1], w2 = W[i2]; if (w0 + w1 + w2 <= 0) continue;
                        const double* D = Dminv + 4 * t; const double* K = triK + 5 * t;   // D = [[a,b],[c,d]] row major
                        const double A = K[0];
                        for (int ax = 0; ax < 2; ax++) {
                            const double k = K[1 + ax]; if (k <= 0) continue;
                            const double g1 = D[ax], g2 = D[2 + ax], g0 = -g1 - g2;
                            V3 wu = (x[i1] - x[i0]) * g1 + (x[i2] - x[i0]) * g2; double l = len(wu); if (l < 1e-12) continue;
                            V3 n = wu * (1.0 / l); const double rest = ax == 0 ? K[4] : triSv[t];
                            const double C = l - rest, den = w0 * g0 * g0 + w1 * g1 * g1 + w2 * g2 * g2 + idt2 / (k * A);
                            const double dl = -C / den;
                            x[i0] += n * (w0 * g0 * dl); x[i1] += n * (w1 * g1 * dl); x[i2] += n * (w2 * g2 * dl);
                        }
                        const double ks = K[3]; if (ks > 0) {
                            V3 wu = (x[i1] - x[i0]) * D[0] + (x[i2] - x[i0]) * D[2], wv = (x[i1] - x[i0]) * D[1] + (x[i2] - x[i0]) * D[3];
                            const double C = dot(wu, wv);
                            V3 g1 = wv * D[0] + wu * D[1], g2 = wv * D[2] + wu * D[3], g0 = (g1 + g2) * -1.0;
                            const double den = w0 * len2(g0) + w1 * len2(g1) + w2 * len2(g2) + idt2 / (ks * A);
                            const double dl = -C / den;
                            x[i0] += g0 * (w0 * dl); x[i1] += g1 * (w1 * dl); x[i2] += g2 * (w2 * dl);
                        }
                    }
                }
            }
            // --- bending, with optional permanent creasing
            for (size_t c = 0; c + 1 < cb.start.size(); c++) {
#pragma omp parallel for schedule(static)
                for (int o = cb.start[c]; o < cb.start[c + 1]; o++) {
                    const int b = cb.order[o]; const double k = bendK[b]; if (k <= 0) continue;
                    const int i3 = B[4 * b], i4 = B[4 * b + 1], i1 = B[4 * b + 2], i2 = B[4 * b + 3];
                    V3 E = x[i4] - x[i3]; double le = len(E); if (le < 1e-9) continue;
                    V3 N1 = cross(x[i1] - x[i3], x[i1] - x[i4]), N2 = cross(x[i2] - x[i4], x[i2] - x[i3]);
                    double n1 = len2(N1), n2 = len2(N2); if (n1 < 1e-24 || n2 < 1e-24) continue;
                    V3 e = E * (1.0 / le);
                    double th = std::atan2(dot(cross(N1, N2), e), dot(N1, N2));
                    V3 a = N1 * (1.0 / n1), d = N2 * (1.0 / n2);
                    V3 u1 = a * le, u2 = d * le;
                    V3 u3 = a * dot(x[i1] - x[i4], e) + d * dot(x[i2] - x[i4], e);
                    V3 u4 = (a * dot(x[i1] - x[i3], e) + d * dot(x[i2] - x[i3], e)) * -1.0;
                    double C = th - bendRest[b];
                    if (C > 3.14159265) C -= 6.2831853; else if (C < -3.14159265) C += 6.2831853;
                    if (P->plastic > 0) { double ex = std::fabs(C) - P->yield_angle; if (ex > 0) { double m = (C > 0 ? ex : -ex) * std::min(1.0, P->plastic * dt); bendRest[b] += m; C -= m; } }
                    if (C > 0.6) C = 0.6; else if (C < -0.6) C = -0.6;
                    const double den = W[i1] * len2(u1) + W[i2] * len2(u2) + W[i3] * len2(u3) + W[i4] * len2(u4) + idt2 / k;
                    if (den < 1e-20) continue;
                    const double dl = C / den;      // +: the u's point along -grad(theta)
                    x[i1] += u1 * (W[i1] * dl); x[i2] += u2 * (W[i2] * dl); x[i3] += u3 * (W[i3] * dl); x[i4] += u4 * (W[i4] * dl);
                }
            }
            // --- seams, stitches, cords
            for (size_t c = 0; c + 1 < cp.start.size(); c++) {
#pragma omp parallel for schedule(static)
                for (int o = cp.start[c]; o < cp.start[c + 1]; o++) {
                    const int q = cp.order[o], a = PR[2 * q], b = PR[2 * q + 1]; const double w = W[a] + W[b]; if (w <= 0 || pairK[q] == 0) continue;
                    V3 d = x[b] - x[a]; double l = len(d), r = std::fabs(pairRest[q]); if (l < 1e-12) continue;
                    if (pairRest[q] < 0 && l <= r) continue;                    // negative rest = rope: only resists stretching
                    const double kk = pairK[q], dl = (l - r) / (w + (kk > 0 ? idt2 / kk : 0)); V3 m = d * (dl / l);
                    x[a] += m * W[a]; x[b] -= m * W[b];
                }
            }
            for (int q = 0; q < npin; q++) {
                const int i = pin[q]; V3 tgt = ((const V3*)pinA)[q] * (1 - fa) + ((const V3*)pinB)[q] * fa; const double k = pinK[q];
                const double wi = W[i] > 0 ? W[i] : 0; const double al = k > 0 ? wi / (wi + idt2 / k) : 1.0;
                x[i] += (tgt - x[i]) * al;
            }
            // --- cloth against cloth
            if (P->self_dist > 0) {
                const double R = P->self_dist * 1.6, cell = R;
                if (++since >= P->self_every) {
                    since = 0;
                    auto H = [&](int a, int b, int c) { return (int)(((unsigned)(a * 73856093) ^ (unsigned)(b * 19349663) ^ (unsigned)(c * 83492791)) & (HS - 1)); };
                    cellStart.assign(HS + 1, 0); cellItem.resize(nv);
                    for (int i = 0; i < nv; i++) { cellOf[i] = H((int)std::floor(x[i].x / cell), (int)std::floor(x[i].y / cell), (int)std::floor(x[i].z / cell)); cellStart[cellOf[i] + 1]++; }
                    for (int i = 0; i < HS; i++) cellStart[i + 1] += cellStart[i];
                    std::vector<int> at(cellStart.begin(), cellStart.end() - 1);
                    for (int i = 0; i < nv; i++) cellItem[at[cellOf[i]]++] = i;
                    std::vector<std::vector<int>> loc(omp_get_max_threads());
#pragma omp parallel for schedule(dynamic, 512)
                    for (int i = 0; i < nv; i++) {
                        auto& L = loc[omp_get_thread_num()];
                        int a = (int)std::floor(x[i].x / cell), b = (int)std::floor(x[i].y / cell), c = (int)std::floor(x[i].z / cell);
                        int doneH[27], nd = 0;
                        for (int da = -1; da <= 1; da++) for (int db = -1; db <= 1; db++) for (int dc = -1; dc <= 1; dc++) {
                            int hh = H(a + da, b + db, c + dc); bool dup = false; for (int q = 0; q < nd; q++) if (doneH[q] == hh) { dup = true; break; }
                            if (dup) continue; doneH[nd++] = hh;
                            for (int q = cellStart[hh]; q < cellStart[hh + 1]; q++) {
                                int j = cellItem[q]; if (j <= i) continue;
                                if (len2(x[i] - x[j]) < R * R && !std::binary_search(ring[i].begin(), ring[i].end(), j)) { L.push_back(i); L.push_back(j); }
                            }
                        }
                    }
                    pairs.clear(); for (auto& L : loc) pairs.insert(pairs.end(), L.begin(), L.end());
                    cs = colour((int)pairs.size() / 2, pairs.data(), 2, nv);
                }
                const double sd = P->self_dist, mu = P->self_friction;
                for (size_t c = 0; c + 1 < cs.start.size(); c++) {
#pragma omp parallel for schedule(static)
                    for (int o = cs.start[c]; o < cs.start[c + 1]; o++) {
                        const int q = cs.order[o], a = pairs[2 * q], b = pairs[2 * q + 1]; V3 d = x[b] - x[a]; double l2 = len2(d); if (l2 >= sd * sd || l2 < 1e-16) continue;
                        const double w = W[a] + W[b]; if (w <= 0) continue; double l = std::sqrt(l2); V3 n = d * (1.0 / l); double push = std::min(sd - l, P->max_push);
                        x[a] -= n * (push * W[a] / w); x[b] += n * (push * W[b] / w);
                        V3 va = x[a] - p[a], vb = x[b] - p[b], av = (va + vb) * 0.5;
                        x[a] += (av - va) * mu; x[b] += (av - vb) * mu;
                    }
                }
            }
            // --- cloth against the body and the layers already on it
            if (sdf) {
#pragma omp parallel for schedule(static)
                for (int i = 0; i < nv; i++) {
                    if (W[i] <= 0 || (colMask && colMask[i] < 0)) continue;
                    V3 g; const double th = P->thickness + (colMask ? colMask[i] : 0); double d = sdf_at(S, x[i], g);
                    if (d >= th) continue;
                    V3 n = norm(g); double push = std::min(th - d, P->max_push); x[i] += n * push;
                    V3 m = x[i] - p[i], tg = m - n * dot(m, n); double lt = len(tg), lim = P->friction * push;
                    if (lt > 1e-15) x[i] -= tg * (lt <= lim ? 1.0 : lim / lt);
                }
            }
#pragma omp parallel for schedule(static)
            for (int i = 0; i < nv; i++) v[i] = (x[i] - p[i]) * (1.0 / dt);
        }
    }
    double ke = 0; for (int i = 0; i < nv; i++) { double s = len(v[i]); ke += s; maxSpeedSeen = std::max(maxSpeedSeen, s); if (!(s < 1e6)) return -1; }
    if (stats) { stats[0] = ke / nv; stats[1] = maxSpeedSeen; stats[2] = (double)pairs.size() / 2; stats[3] = (double)ct.start.size() - 1; stats[4] = (double)cb.start.size() - 1; }
    return 0;
}

// Dihedral angle of every interior edge, for measuring rest creases and checking the bend gradient.
API void bend_angles(int nb, const int* B, const double* X, double* out)
{
    const V3* x = (const V3*)X;
#pragma omp parallel for
    for (int b = 0; b < nb; b++) {
        int i3 = B[4 * b], i4 = B[4 * b + 1], i1 = B[4 * b + 2], i2 = B[4 * b + 3];
        V3 e = norm(x[i4] - x[i3]), N1 = cross(x[i1] - x[i3], x[i1] - x[i4]), N2 = cross(x[i2] - x[i4], x[i2] - x[i3]);
        out[b] = std::atan2(dot(cross(N1, N2), e), dot(N1, N2));
    }
}

// ------------------------------------------------------------------------------------------------ BVH
struct Node { float lo[3], hi[3]; int left, count; };          // leaf: count > 0, left = first triangle
struct BVH { std::vector<Node> nodes; std::vector<int> tri; std::vector<V3> v; std::vector<int> t; };
static void bvh_split(BVH& b, int ni, int first, int count, std::vector<V3>& cen)
{
    Node nd; for (int q = 0; q < 3; q++) { nd.lo[q] = 1e30f; nd.hi[q] = -1e30f; }
    double clo[3] = { 1e30, 1e30, 1e30 }, chi[3] = { -1e30, -1e30, -1e30 };
    for (int i = first; i < first + count; i++) {
        int t = b.tri[i]; for (int c = 0; c < 3; c++) { const double* p = (const double*)&b.v[b.t[3 * t + c]]; for (int q = 0; q < 3; q++) { nd.lo[q] = std::min(nd.lo[q], (float)p[q]); nd.hi[q] = std::max(nd.hi[q], (float)p[q]); } }
        const double* c = (const double*)&cen[t]; for (int q = 0; q < 3; q++) { clo[q] = std::min(clo[q], c[q]); chi[q] = std::max(chi[q], c[q]); }
    }
    for (int q = 0; q < 3; q++) { nd.lo[q] -= 1e-6f; nd.hi[q] += 1e-6f; }
    int ax = 0; if (chi[1] - clo[1] > chi[ax] - clo[ax]) ax = 1; if (chi[2] - clo[2] > chi[ax] - clo[ax]) ax = 2;
    if (count <= 4 || chi[ax] - clo[ax] < 1e-12) { nd.left = first; nd.count = count; b.nodes[ni] = nd; return; }
    int mid = first + count / 2;
    std::nth_element(b.tri.begin() + first, b.tri.begin() + mid, b.tri.begin() + first + count, [&](int A, int B) { return ((const double*)&cen[A])[ax] < ((const double*)&cen[B])[ax]; });
    int l = (int)b.nodes.size(); b.nodes.push_back(Node()); b.nodes.push_back(Node());
    nd.left = l; nd.count = 0; b.nodes[ni] = nd;
    bvh_split(b, l, first, mid - first, cen); bvh_split(b, l + 1, mid, first + count - mid, cen);
}
API void* bvh_new(int nv, const double* X, int nt, const int* T)
{
    BVH* b = new BVH(); b->v.assign((const V3*)X, (const V3*)X + nv); b->t.assign(T, T + 3 * (size_t)nt); b->tri.resize(nt);
    std::vector<V3> cen(nt); for (int t = 0; t < nt; t++) { b->tri[t] = t; cen[t] = (b->v[T[3 * t]] + b->v[T[3 * t + 1]] + b->v[T[3 * t + 2]]) * (1.0 / 3); }
    b->nodes.reserve(nt); b->nodes.push_back(Node()); bvh_split(*b, 0, 0, nt, cen); return b;
}
API void bvh_free(void* h) { delete (BVH*)h; }
static inline double box_d2(const Node& n, V3 p)
{
    double d = 0; const double* q = (const double*)&p;
    for (int a = 0; a < 3; a++) { double e = q[a] < n.lo[a] ? n.lo[a] - q[a] : (q[a] > n.hi[a] ? q[a] - n.hi[a] : 0); d += e * e; } return d;
}
API void bvh_closest(void* h, int nq, const double* Q, int* tri, double* bary, double* dist)
{
    BVH& b = *(BVH*)h;
#pragma omp parallel for schedule(dynamic, 256)
    for (int i = 0; i < nq; i++) {
        V3 p = ((const V3*)Q)[i]; double best = 1e30, bw[3] = { 1, 0, 0 }; int bt = -1; int st[96], sp = 0; st[sp++] = 0;
        while (sp) {
            const Node& n = b.nodes[st[--sp]]; if (box_d2(n, p) >= best) continue;
            if (n.count) { for (int k = n.left; k < n.left + n.count; k++) { int t = b.tri[k]; V3 cp; double w[3]; double d = closest_tri(p, b.v[b.t[3 * t]], b.v[b.t[3 * t + 1]], b.v[b.t[3 * t + 2]], cp, w); if (d < best) { best = d; bt = t; bw[0] = w[0]; bw[1] = w[1]; bw[2] = w[2]; } } }
            else { double dl = box_d2(b.nodes[n.left], p), dr = box_d2(b.nodes[n.left + 1], p); if (dl < dr) { st[sp++] = n.left + 1; st[sp++] = n.left; } else { st[sp++] = n.left; st[sp++] = n.left + 1; } }
        }
        tri[i] = bt; bary[3 * i] = bw[0]; bary[3 * i + 1] = bw[1]; bary[3 * i + 2] = bw[2]; dist[i] = std::sqrt(best);
    }
}
static inline bool ray_hit(const BVH& b, V3 o, V3 d, double tmin, double tmax, int& ht, double& hd, double* hw, bool any)
{
    double inv[3] = { 1.0 / (std::fabs(d.x) < 1e-12 ? 1e-12 : d.x), 1.0 / (std::fabs(d.y) < 1e-12 ? 1e-12 : d.y), 1.0 / (std::fabs(d.z) < 1e-12 ? 1e-12 : d.z) };
    const double* O = (const double*)&o; int st[96], sp = 0; st[sp++] = 0; bool hit = false;
    while (sp) {
        const Node& n = b.nodes[st[--sp]]; double t0 = tmin, t1 = tmax;
        for (int a = 0; a < 3; a++) { double x0 = (n.lo[a] - O[a]) * inv[a], x1 = (n.hi[a] - O[a]) * inv[a]; if (x0 > x1) std::swap(x0, x1); t0 = std::max(t0, x0); t1 = std::min(t1, x1); }
        if (t0 > t1) continue;
        if (n.count) for (int k = n.left; k < n.left + n.count; k++) {
            int t = b.tri[k]; V3 A = b.v[b.t[3 * t]], e1 = b.v[b.t[3 * t + 1]] - A, e2 = b.v[b.t[3 * t + 2]] - A, pv = cross(d, e2); double det = dot(e1, pv); if (std::fabs(det) < 1e-18) continue;
            double id = 1.0 / det; V3 tv = o - A; double u = dot(tv, pv) * id; if (u < -1e-9 || u > 1 + 1e-9) continue; V3 qv = cross(tv, e1); double w = dot(d, qv) * id; if (w < -1e-9 || u + w > 1 + 1e-9) continue;
            double tt = dot(e2, qv) * id; if (tt > tmin && tt < tmax) { hit = true; tmax = tt; ht = t; hd = tt; hw[0] = 1 - u - w; hw[1] = u; hw[2] = w; if (any) return true; }
        }
        else { st[sp++] = n.left; st[sp++] = n.left + 1; }
    }
    return hit;
}
API void bvh_rays(void* h, int nq, const double* O, const double* D, double tmin, double tmax, int* tri, double* bary, double* dist)
{
    BVH& b = *(BVH*)h;
#pragma omp parallel for schedule(dynamic, 256)
    for (int i = 0; i < nq; i++) { int t = -1; double hd = 0, w[3] = { 0, 0, 0 }; bool r = ray_hit(b, ((const V3*)O)[i], ((const V3*)D)[i], tmin, tmax, t, hd, w, false); tri[i] = r ? t : -1; dist[i] = r ? hd : 1e30; bary[3 * i] = w[0]; bary[3 * i + 1] = w[1]; bary[3 * i + 2] = w[2]; }
}
// Cosine-weighted ambient occlusion at points; 1 = open. Also returns the mean unoccluded direction if asked.
API void bvh_ao(void* h, int nq, const double* Pt, const double* Nm, int rays, double bias, double tmax, float* out)
{
    BVH& b = *(BVH*)h;
#pragma omp parallel for schedule(dynamic, 128)
    for (int i = 0; i < nq; i++) {
        V3 n = norm(((const V3*)Nm)[i]), o = ((const V3*)Pt)[i] + n * bias; V3 a = std::fabs(n.x) > 0.7 ? V3{ 0, 1, 0 } : V3{ 1, 0, 0 }; V3 t = norm(cross(n, a)), s = cross(n, t);
        uint32_t r = (uint32_t)i * 2654435761u + 12345u; double open = 0; double r1 = (r >> 8) / 16777216.0; r = r * 1664525u + 1013904223u; double r2 = (r >> 8) / 16777216.0;
        for (int k = 0; k < rays; k++) {
            double u = std::fmod((k + 0.5) / rays + r1, 1.0), w = std::fmod(k * 0.6180339887498949 + r2, 1.0), rr = std::sqrt(u), ph = 6.283185307 * w; V3 d = t * (rr * std::cos(ph)) + s * (rr * std::sin(ph)) + n * std::sqrt(std::max(0.0, 1 - u));
            int ht; double hd, hw[3]; if (ray_hit(b, o, d, 0, tmax, ht, hd, hw, false)) open += std::min(1.0, hd / tmax) * 0.6; else open += 1;
        }
        out[i] = (float)(open / rays);
    }
}

// ------------------------------------------------------------------------------------------------ UV rasteriser
// Interpolates k values per triangle corner over a texture. id = triangle index per texel, -1 = empty.
API void raster_uv(int nt, const double* UV /*nt*6*/, const float* A /*nt*3*k*/, int k, int W, int H, float* out, int* id)
{
    std::fill(id, id + (size_t)W * H, -1);
    const int band = 32, nbn = (H + band - 1) / band;
#pragma omp parallel for schedule(dynamic)
    for (int bn = 0; bn < nbn; bn++) {
        int y0 = bn * band, y1 = std::min(H, y0 + band) - 1;
        for (int t = 0; t < nt; t++) {
            const double* q = UV + 6 * t; double ax = q[0] * W, ay = (1 - q[1]) * H, bx = q[2] * W, by = (1 - q[3]) * H, cx = q[4] * W, cy = (1 - q[5]) * H;
            double mnx = std::min(ax, std::min(bx, cx)), mxx = std::max(ax, std::max(bx, cx)), mny = std::min(ay, std::min(by, cy)), mxy = std::max(ay, std::max(by, cy));
            int iy0 = std::max(y0, (int)std::floor(mny - 0.5)), iy1 = std::min(y1, (int)std::ceil(mxy + 0.5)); if (iy0 > iy1) continue;
            int ix0 = std::max(0, (int)std::floor(mnx - 0.5)), ix1 = std::min(W - 1, (int)std::ceil(mxx + 0.5));
            double det = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay); if (std::fabs(det) < 1e-12) continue; double inv = 1.0 / det;
            const float* a = A + (size_t)3 * k * t;
            for (int y = iy0; y <= iy1; y++) for (int x = ix0; x <= ix1; x++) {
                double px = x + 0.5 - ax, py = y + 0.5 - ay; double w1 = (px * (cy - ay) - (cx - ax) * py) * inv, w2 = ((bx - ax) * py - px * (by - ay)) * inv, w0 = 1 - w1 - w2;
                const double eps = -1e-6; if (w0 < eps || w1 < eps || w2 < eps) continue;
                size_t ii = (size_t)y * W + x; id[ii] = t; float* o = out + ii * k; for (int c = 0; c < k; c++) o[c] = (float)(a[c] * w0 + a[k + c] * w1 + a[2 * k + c] * w2);
            }
        }
    }
}
API int kit_threads() { return omp_get_max_threads(); }

// ------------------------------------------------------------------------------------------------ noise
// same lattice hash as sculpt.noise3, so nothing that was already sculpted changes
API void noise3_batch(long long n, const double* p, int seed, double* out)
{
#pragma omp parallel for schedule(static) num_threads(5)
    for (long long k = 0; k < n; k++) {
        const double* q = p + 3 * k; long long i[3]; double u[3];
        for (int c = 0; c < 3; c++) { double fl = std::floor(q[c]), f = q[c] - fl; i[c] = (long long)fl; u[c] = f * f * f * (f * (f * 6 - 15) + 10); }
        double r = 0;
        for (int d = 0; d < 8; d++) {
            int dx = d & 1, dy = (d >> 1) & 1, dz = (d >> 2) & 1;
            uint64_t h = (uint64_t)(i[0] + dx) * 374761393ULL + (uint64_t)(i[1] + dy) * 668265263ULL + (uint64_t)(i[2] + dz) * 2147483647ULL + (uint64_t)((long long)seed * 1274126177LL);
            h &= 0xFFFFFFFFULL; h = ((h ^ (h >> 13)) * 1274126177ULL) & 0xFFFFFFFFULL; h ^= h >> 16; double v = (double)(h & 0xFFFFFFULL) / 8388607.5 - 1;
            r += v * (dx ? u[0] : 1 - u[0]) * (dy ? u[1] : 1 - u[1]) * (dz ? u[2] : 1 - u[2]);
        }
        out[k] = r;
    }
}

// scattered round spots of very different sizes. rmax must not exceed the cell size. cov = 0..1, rnd = one random number per spot
API void drops_batch(long long n, const double* p, double cell, double prob, double rmin, double rmax, double power, double soft, int seed, float* cov, float* rnd)
{
#pragma omp parallel for schedule(static) num_threads(5)
    for (long long k = 0; k < n; k++) {
        const double* q = p + 3 * k; long long i[3]; for (int c = 0; c < 3; c++) i[c] = (long long)std::floor(q[c] / cell);
        double best = 0, br = 0;
        for (int dx = -1; dx <= 1; dx++) for (int dy = -1; dy <= 1; dy++) for (int dz = -1; dz <= 1; dz++) {
            uint64_t h = (uint64_t)(i[0] + dx) * 73856093ULL ^ (uint64_t)(i[1] + dy) * 19349663ULL ^ (uint64_t)(i[2] + dz) * 83492791ULL ^ (uint64_t)(long long)seed * 2654435761ULL;
            auto next = [&h]() { h += 0x9E3779B97F4A7C15ULL; uint64_t z = h; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; z ^= z >> 31; return (double)(z >> 11) / 9007199254740992.0; };
            if (next() > prob) continue;
            double cx = (i[0] + dx + next()) * cell - q[0], cy = (i[1] + dy + next()) * cell - q[1], cz = (i[2] + dz + next()) * cell - q[2], r = rmin + (rmax - rmin) * std::pow(next(), power), d = std::sqrt(cx * cx + cy * cy + cz * cz); if (d >= r) continue;
            double v = std::min(1.0, (r - d) / (soft * r)); v = v * v * (3 - 2 * v); if (v > best) { best = v; br = next(); }
        }
        cov[k] = (float)best; rnd[k] = (float)br;
    }
}

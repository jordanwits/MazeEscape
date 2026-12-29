// Cloth on a moving body: the robe and the loincloth of the Jailor, simulated for every clip against round limbs that
// move smoothly between the frames of the clip. Same constraints as kit.cpp's cloth_run, other colliders, plus wind.
#include <vector>
#include <cmath>
#include <cstdint>
#include <algorithm>
#define API extern "C" __declspec(dllexport)
struct V3 { double x, y, z; };
static inline V3 operator+(V3 a, V3 b) { return { a.x + b.x, a.y + b.y, a.z + b.z }; }
static inline V3 operator-(V3 a, V3 b) { return { a.x - b.x, a.y - b.y, a.z - b.z }; }
static inline V3 operator*(V3 a, double s) { return { a.x * s, a.y * s, a.z * s }; }
static inline V3& operator+=(V3& a, V3 b) { a.x += b.x; a.y += b.y; a.z += b.z; return a; }
static inline V3& operator-=(V3& a, V3 b) { a.x -= b.x; a.y -= b.y; a.z -= b.z; return a; }
static inline double dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline V3 cross(V3 a, V3 b) { return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x }; }
static inline double len2(V3 a) { return dot(a, a); }
static inline double len(V3 a) { return std::sqrt(dot(a, a)); }

struct RobeParams { double dt, gravity, damping, thickness, friction, max_push, max_speed, air, floor_z, hold_damp; int substeps, frames; };

// X, V: state at frame 0, left at the last frame. Pins and capsule ends are given for frames 0..frames (frames + 1 of them).
// out: frames * nv positions, after each frame. mask: nv * ncap bytes, 1 = this point meets this capsule.
API int robe_run(const RobeParams* P, int nv, double* X, double* V, const double* W,
                 int nt, const int* T, const double* Dminv, const double* area, double ku, double kv, double ks,
                 int nb, const int* B, const double* bendRest, const double* bendK,
                 int ntether, const int* tether, const double* tetherLen,
                 int npin, const int* pin, const double* pinK, const double* pinPos,
                 int ncap, const double* capA, const double* capB, const double* capR, const unsigned char* mask, float* out)
{
    V3* x = (V3*)X; V3* v = (V3*)V; std::vector<V3> p(nv); const double dt = P->dt / P->substeps, idt2 = 1 / (dt * dt);
    const V3* pp = (const V3*)pinPos; const V3* ca = (const V3*)capA; const V3* cb = (const V3*)capB;
    std::vector<int> pinOf(nv, -1); for (int q = 0; q < npin; q++) pinOf[pin[q]] = q;
    for (int f = 0; f < P->frames; f++) {
        for (int s = 0; s < P->substeps; s++) {
            const double t = (s + 1.0) / P->substeps, t0 = (double)s / P->substeps; const double damp = std::exp(-P->damping * dt);
            // air pushes on every triangle along its normal, with the square of the speed
            if (P->air > 0) for (int k = 0; k < nt; k++) {
                const int a = T[3 * k], b = T[3 * k + 1], c = T[3 * k + 2]; V3 n = cross(x[b] - x[a], x[c] - x[a]); double l = len(n); if (l < 1e-12) continue; n = n * (1 / l);
                V3 u = (v[a] + v[b] + v[c]) * (1.0 / 3); double q = dot(u, n), F = -P->air * area[k] * q * std::fabs(q);      // N
                double wm = (W[a] + W[b] + W[c]) / 3, dv = F / 3 * wm * dt, lim = std::fabs(q) * .5; dv = std::max(-lim, std::min(lim, dv)); V3 d = n * dv; if (W[a] > 0) v[a] += d; if (W[b] > 0) v[b] += d; if (W[c] > 0) v[c] += d;
            }
            for (int i = 0; i < nv; i++) {
                p[i] = x[i]; if (W[i] <= 0) { v[i] = { 0, 0, 0 }; continue; }
                v[i].z -= P->gravity * dt; v[i] = v[i] * damp;
                if (pinOf[i] >= 0) { int q = pinOf[i]; V3 u = (pp[(size_t)(f + 1) * npin + q] - pp[(size_t)f * npin + q]) * (1 / P->dt); double g = pinK[q] > 0 ? std::exp(-P->hold_damp * dt) : 0; v[i] = u + (v[i] - u) * g; }   // held cloth moves with what holds it
                double l = len(v[i]); if (l > P->max_speed) v[i] = v[i] * (P->max_speed / l);
                x[i] += v[i] * dt;
            }
            for (int k = 0; k < nt; k++) {
                const int i0 = T[3 * k], i1 = T[3 * k + 1], i2 = T[3 * k + 2]; const double w0 = W[i0], w1 = W[i1], w2 = W[i2]; if (w0 + w1 + w2 <= 0) continue; const double* D = Dminv + 4 * k; const double A = area[k];
                for (int ax = 0; ax < 2; ax++) {
                    const double g1 = D[ax], g2 = D[2 + ax], g0 = -g1 - g2; V3 wu = (x[i1] - x[i0]) * g1 + (x[i2] - x[i0]) * g2; double l = len(wu); if (l < 1e-12) continue; V3 n = wu * (1 / l);
                    double kk = ax ? kv : ku; if (l < 1) kk *= .15;          // cloth gives way when pushed together, it does not when pulled
                    const double dl = -(l - 1) / (w0 * g0 * g0 + w1 * g1 * g1 + w2 * g2 * g2 + idt2 / (kk * A)); x[i0] += n * (w0 * g0 * dl); x[i1] += n * (w1 * g1 * dl); x[i2] += n * (w2 * g2 * dl);
                }
                V3 wu = (x[i1] - x[i0]) * D[0] + (x[i2] - x[i0]) * D[2], wv = (x[i1] - x[i0]) * D[1] + (x[i2] - x[i0]) * D[3]; const double C = dot(wu, wv); V3 g1 = wv * D[0] + wu * D[1], g2 = wv * D[2] + wu * D[3], g0 = (g1 + g2) * -1.0;
                const double dl = -C / (w0 * len2(g0) + w1 * len2(g1) + w2 * len2(g2) + idt2 / (ks * A)); x[i0] += g0 * (w0 * dl); x[i1] += g1 * (w1 * dl); x[i2] += g2 * (w2 * dl);
            }
            for (int b = 0; b < nb; b++) {
                const double k = bendK[b]; const int i3 = B[4 * b], i4 = B[4 * b + 1], i1 = B[4 * b + 2], i2 = B[4 * b + 3]; if (k <= 0 || W[i1] + W[i2] + W[i3] + W[i4] <= 0) continue;
                V3 E = x[i4] - x[i3]; double le = len(E); if (le < 1e-9) continue; V3 N1 = cross(x[i1] - x[i3], x[i1] - x[i4]), N2 = cross(x[i2] - x[i4], x[i2] - x[i3]); double n1 = len2(N1), n2 = len2(N2); if (n1 < 1e-20 || n2 < 1e-20) continue;
                V3 e = E * (1 / le); double th = std::atan2(dot(cross(N1, N2), e), dot(N1, N2)); V3 a = N1 * (1 / n1), d = N2 * (1 / n2), u1 = a * le, u2 = d * le, u3 = a * dot(x[i1] - x[i4], e) + d * dot(x[i2] - x[i4], e), u4 = (a * dot(x[i1] - x[i3], e) + d * dot(x[i2] - x[i3], e)) * -1.0;
                double C = th - bendRest[b]; if (C > 3.14159265) C -= 6.2831853; else if (C < -3.14159265) C += 6.2831853; C = std::max(-.6, std::min(.6, C));
                const double den = W[i1] * len2(u1) + W[i2] * len2(u2) + W[i3] * len2(u3) + W[i4] * len2(u4) + idt2 / k; if (den < 1e-20) continue; const double dl = C / den;
                x[i1] += u1 * (W[i1] * dl); x[i2] += u2 * (W[i2] * dl); x[i3] += u3 * (W[i3] * dl); x[i4] += u4 * (W[i4] * dl);
            }
            for (int q = 0; q < npin; q++) { const int i = pin[q]; V3 g = pp[(size_t)f * npin + q] * (1 - t) + pp[(size_t)(f + 1) * npin + q] * t; const double k = pinK[q], a = k > 0 ? W[i] / (W[i] + idt2 / k) : 1; x[i] += (g - x[i]) * a; }
            // no point gets farther from where it hangs than the cloth is long
            for (int q = 0; q < ntether; q++) { const int a = tether[2 * q], b = tether[2 * q + 1]; if (W[b] <= 0) continue; V3 d = x[b] - x[a]; double l = len(d); if (l > tetherLen[q]) x[b] -= d * ((l - tetherLen[q]) / l); }
            for (int c = 0; c < ncap; c++) {
                const size_t o0 = (size_t)f * ncap + c, o1 = (size_t)(f + 1) * ncap + c; V3 A1 = ca[o0] * (1 - t) + ca[o1] * t, B1 = cb[o0] * (1 - t) + cb[o1] * t, A0 = ca[o0] * (1 - t0) + ca[o1] * t0, B0 = cb[o0] * (1 - t0) + cb[o1] * t0;
                V3 ab = B1 - A1; const double il = 1 / std::max(1e-12, len2(ab)), ra = capR[2 * c], rb = capR[2 * c + 1], rm = std::max(ra, rb) + P->thickness; V3 lo = { std::min(A1.x, B1.x) - rm, std::min(A1.y, B1.y) - rm, std::min(A1.z, B1.z) - rm }, hi = { std::max(A1.x, B1.x) + rm, std::max(A1.y, B1.y) + rm, std::max(A1.z, B1.z) + rm };
                for (int i = 0; i < nv; i++) {
                    if (W[i] <= 0 || !mask[(size_t)i * ncap + c] || x[i].x < lo.x || x[i].x > hi.x || x[i].y < lo.y || x[i].y > hi.y || x[i].z < lo.z || x[i].z > hi.z) continue;
                    double u = std::max(0.0, std::min(1.0, dot(x[i] - A1, ab) * il)); V3 d = x[i] - (A1 + ab * u); double r = ra + (rb - ra) * u + P->thickness, l2 = len2(d); if (l2 >= r * r || l2 < 1e-14) continue;
                    double l = std::sqrt(l2), push = std::min(r - l, P->max_push); V3 n = d * (1 / l); x[i] += n * push;
                    V3 skin = (A1 - A0) * (1 - u) + (B1 - B0) * u, m = x[i] - p[i] - skin, tg = m - n * dot(m, n); double lt = len(tg), lim = P->friction * push; if (lt > 1e-15) x[i] -= tg * (lt <= lim ? 1.0 : lim / lt);
                }
            }
            for (int i = 0; i < nv; i++) { if (W[i] > 0 && x[i].z < P->floor_z) x[i].z = P->floor_z; v[i] = (x[i] - p[i]) * (1 / dt); }
        }
        for (int i = 0; i < nv; i++) { float* o = out + 3 * ((size_t)f * nv + i); o[0] = (float)x[i].x; o[1] = (float)x[i].y; o[2] = (float)x[i].z; if (!(len2(x[i]) < 1e8)) return -1; }
    }
    return 0;
}

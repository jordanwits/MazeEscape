// Mesh reducer for the game model. Half-edge collapses only: every point that is left is a point of the sculpt, so its
// position, texture coordinate and skin weights are exact. Texture seams and open edges can only shrink along themselves.
#include <vector>
#include <queue>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <cstdint>
#define API extern "C" __declspec(dllexport)
struct V3 { double x, y, z; };
static V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
static double dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static double len(V3 a) { return std::sqrt(dot(a, a)); }
struct Q { double a[10]; double w; };
static void addplane(Q& q, V3 n, double d, double w) {
    q.a[0] += w * n.x * n.x; q.a[1] += w * n.x * n.y; q.a[2] += w * n.x * n.z; q.a[3] += w * n.x * d; q.a[4] += w * n.y * n.y; q.a[5] += w * n.y * n.z; q.a[6] += w * n.y * d; q.a[7] += w * n.z * n.z; q.a[8] += w * n.z * d; q.a[9] += w * d * d; q.w += w;
}
static double eval(const Q& q, V3 p) {
    const double* a = q.a; double e = a[0] * p.x * p.x + 2 * a[1] * p.x * p.y + 2 * a[2] * p.x * p.z + 2 * a[3] * p.x + a[4] * p.y * p.y + 2 * a[5] * p.y * p.z + 2 * a[6] * p.y + a[7] * p.z * p.z + 2 * a[8] * p.z + a[9]; return e < 0 ? 0 : e;
}
struct Cand { double e; int u, v; int su, sv; bool operator<(const Cand& o) const { return e > o.e; } };

// pos: np x 3, imp: importance per point (error is multiplied by its square), cap: longest side allowed at that point (0 = none)
// wed: nw -> point, uv: nw x 2, tri: nt x 3 wedges. keep: 1 = the point must stay. out: nt x 3 wedges, returns the number of faces left
API int slim(int np, const double* pos, const double* imp, const double* cap, const unsigned char* keep, int nw, const int* wed, const double* uv, int nt, const int* tri,
             int target, double maxerr, double seamw, double flat, int* out, double* lasterr) {
    const V3* P = (const V3*)pos; std::vector<int> T(tri, tri + 3 * (size_t)nt); std::vector<char> dead(nt, 0); std::vector<std::vector<int>> F(np);
    for (int t = 0; t < nt; t++) for (int k = 0; k < 3; k++) F[wed[T[3 * t + k]]].push_back(t);
    std::vector<Q> q(np); std::memset(q.data(), 0, sizeof(Q) * np); auto pt = [&](int t, int k) { return wed[T[3 * t + k]]; };
    std::vector<char> rim(np, 0);
    struct E { int a, b, wa, wb, t; }; std::vector<E> es; es.reserve(3 * (size_t)nt);
    for (int t = 0; t < nt; t++) {
        V3 a = P[pt(t, 0)], b = P[pt(t, 1)], c = P[pt(t, 2)], n = cross(b - a, c - a); double l = len(n); if (l < 1e-16) continue; double ar = l / 2; n = {n.x / l, n.y / l, n.z / l}; double d = -dot(n, a);
        for (int k = 0; k < 3; k++) { int v = pt(t, k); addplane(q[v], n, d, ar / 3); }
        for (int k = 0; k < 3; k++) { int i = pt(t, k), j = pt(t, (k + 1) % 3), wi = T[3 * t + k], wj = T[3 * t + (k + 1) % 3]; if (i < j) es.push_back({i, j, wi, wj, t}); else es.push_back({j, i, wj, wi, t}); }
    }
    std::sort(es.begin(), es.end(), [](const E& x, const E& y) { return x.a != y.a ? x.a < y.a : x.b < y.b; });
    for (size_t i = 0; i < es.size();) {
        size_t j = i; while (j < es.size() && es[j].a == es[i].a && es[j].b == es[i].b) j++; bool open = (j - i) == 1, seam = false; for (size_t k = i + 1; k < j; k++) if (es[k].wa != es[i].wa || es[k].wb != es[i].wb) seam = true;
        if (open || seam || j - i > 2) {
            if (open || j - i > 2) rim[es[i].a] |= 1, rim[es[i].b] |= 1; V3 a = P[es[i].a], b = P[es[i].b], e = b - a; double l2 = dot(e, e);
            for (size_t k = i; k < j; k++) { int t = es[k].t; V3 n = cross(P[pt(t, 1)] - P[pt(t, 0)], P[pt(t, 2)] - P[pt(t, 0)]), m = cross(e, n); double l = len(m); if (l < 1e-18) continue; m = {m.x / l, m.y / l, m.z / l}; double w = l2 * (open ? seamw * 4 : seamw); addplane(q[es[i].a], m, -dot(m, a), w); addplane(q[es[i].b], m, -dot(m, a), w); }
        } i = j;
    }
    std::vector<int> stamp(np, 0), mark(np, 0); int tick = 0; std::vector<char> gone(np, 0);
    auto cost = [&](int u, int v) { double e = eval(q[u], P[v]) + eval(q[v], P[v]); double im = std::max(imp[u], imp[v]); double l = len(P[u] - P[v]); return e * im * im + flat * im * im * l * l * l * l; };          // the small length term keeps faces even where the surface is flat
    std::priority_queue<Cand> H; auto push = [&](int u, int v) { if (!keep[u]) H.push({cost(u, v), u, v, stamp[u], stamp[v]}); };
    for (size_t i = 0; i < es.size(); i++) if (i == 0 || es[i].a != es[i - 1].a || es[i].b != es[i - 1].b) push(es[i].a, es[i].b), push(es[i].b, es[i].a);
    es.clear(); es.shrink_to_fit(); int left = nt; double last = 0;
    // several rounds: a collapse that was blocked once gets another chance when its surroundings have changed
    for (int round = 0, before = nt + 1; left > target && left < before; round++) {
        before = left; if (round) { while (!H.empty()) H.pop(); for (int t = 0; t < nt; t++) if (!dead[t]) for (int k = 0; k < 3; k++) push(pt(t, k), pt(t, (k + 1) % 3)), push(pt(t, (k + 1) % 3), pt(t, k)); }
        int goal = std::max(target, before / 3);
    while (left > goal && !H.empty()) {
        Cand c = H.top(); H.pop(); int u = c.u, v = c.v; if (gone[u] || gone[v] || stamp[u] != c.su || stamp[v] != c.sv) continue; if (c.e > maxerr) break;
        // the faces that vanish say which texture point of v each texture point of u becomes
        int from[4], to[4], m = 0, die = 0; bool ok = true;
        for (int t : F[u]) { if (dead[t]) continue; int ku = -1, kv = -1; for (int k = 0; k < 3; k++) { int p = pt(t, k); if (p == u) ku = k; if (p == v) kv = k; } if (kv < 0) continue; die++; int a = T[3 * t + ku], b = T[3 * t + kv]; bool f = false; for (int i = 0; i < m; i++) if (from[i] == a) { f = true; if (to[i] != b) ok = false; } if (!f) { if (m == 4) { ok = false; break; } from[m] = a; to[m++] = b; } }
        if (!ok || die == 0 || die > 2) continue; if (rim[u] && (!rim[v] || die != 1)) continue;
        // no fins: u and v may share exactly the neighbours of the vanishing faces
        tick++; for (int t : F[u]) if (!dead[t]) for (int k = 0; k < 3; k++) mark[pt(t, k)] = tick; int common = 0; for (int t : F[v]) if (!dead[t]) for (int k = 0; k < 3; k++) { int p = pt(t, k); if (p != u && p != v && mark[p] == tick) { mark[p] = 0; common++; } } if (common != die) continue;
        double cp = cap[v] > 0 ? cap[v] : 1e9;
        for (int t : F[u]) {
            if (dead[t]) continue; int ku = -1; bool has = false; for (int k = 0; k < 3; k++) { int p = pt(t, k); if (p == u) ku = k; if (p == v) has = true; } if (has) continue; int w = -1; for (int i = 0; i < m; i++) if (from[i] == T[3 * t + ku]) w = to[i]; if (w < 0) { ok = false; break; }
            int i = pt(t, (ku + 1) % 3), j = pt(t, (ku + 2) % 3); V3 n0 = cross(P[i] - P[u], P[j] - P[u]), n1 = cross(P[i] - P[v], P[j] - P[v]); double l0 = len(n0), l1 = len(n1), e1 = len(P[i] - P[v]), e2 = len(P[j] - P[v]), e3 = len(P[i] - P[j]), em = std::max(e1, std::max(e2, e3));
            if (l0 > 1e-16 && (l1 < 1e-16 || dot(n0, n1) < .35 * l0 * l1)) { ok = false; break; } if (l1 < .10 * em * em && l1 / (em * em) < l0 / std::max(1e-30, std::pow(std::max(len(P[i] - P[u]), std::max(len(P[j] - P[u]), e3)), 2)) ) { ok = false; break; } if (std::max(e1, e2) > cp && std::max(e1, e2) > std::max(len(P[i] - P[u]), len(P[j] - P[u]))) { ok = false; break; }
            const double *a = uv + 2 * T[3 * t + ku], *b = uv + 2 * w, *g = uv + 2 * T[3 * t + (ku + 1) % 3], *h = uv + 2 * T[3 * t + (ku + 2) % 3]; double s0 = (g[0] - a[0]) * (h[1] - a[1]) - (g[1] - a[1]) * (h[0] - a[0]), s1 = (g[0] - b[0]) * (h[1] - b[1]) - (g[1] - b[1]) * (h[0] - b[0]); if (s0 * s1 <= 0 && s0 != 0) { ok = false; break; }
        }
        if (!ok) continue; last = c.e;
        for (int t : F[u]) { if (dead[t]) continue; int ku = -1; bool has = false; for (int k = 0; k < 3; k++) { int p = pt(t, k); if (p == u) ku = k; if (p == v) has = true; } if (has) { dead[t] = 1; left--; continue; } for (int i = 0; i < m; i++) if (from[i] == T[3 * t + ku]) { T[3 * t + ku] = to[i]; break; } F[v].push_back(t); }
        gone[u] = 1; F[u].clear(); F[u].shrink_to_fit(); for (int i = 0; i < 10; i++) q[v].a[i] += q[u].a[i]; q[v].w += q[u].w; auto& f = F[v]; f.erase(std::remove_if(f.begin(), f.end(), [&](int t) { return dead[t]; }), f.end());
        stamp[v]++; tick++; for (int t : f) for (int k = 0; k < 3; k++) { int p = pt(t, k); if (p != v && mark[p] != tick) { mark[p] = tick; push(p, v); push(v, p); } }
        }
    }
    int n = 0; for (int t = 0; t < nt; t++) if (!dead[t]) { out[3 * n] = T[3 * t]; out[3 * n + 1] = T[3 * t + 1]; out[3 * n + 2] = T[3 * t + 2]; n++; } *lasterr = last; return n;
}

// SRX8 GTE-R physics of car.py in C++ on MuJoCo C: one mjData per environment, persistent thread pool.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif
namespace {
using std::clamp; constexpr int NB = 64;
struct V { double x = 0, y = 0, z = 0; };
V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
V operator*(double s, V a) { return {s * a.x, s * a.y, s * a.z}; }
double dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V cross(V a, V b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
double len(V a) { return std::sqrt(dot(a, a)); }
V vec(const double* p) { return {p[0], p[1], p[2]}; }
struct P {   // same order as physics.CpuPhysics
    double dt, mass, fz_cap, max_delta, ray_off, steer_lag, steer_rate, kerpm, kr, wheel_mass, kx, v_eps, drag, kd_steer, kd_drive;
    double wheel[4][3], radius[4], half_width[4], fz0[4], ks[4], cs[4], bump[4], droop[4], arb_k[2], arb_c[2], tire[2][4];
    double ramp, kp, ki, p_drive, p_brake, i_max, i_regen, min_erpm, kp_off, p_off, thrust, brake_gain, duty_erpm, duty_amp, v_nom, fric_c, fric_v;
};
struct Car { mjData* d; double sbuf[NB], vbuf[NB], delta, sp, integ, vw[4], spin[4], travel[4], load[4], ang[3]; int k; };
struct Sim {
    const mjModel* m; P p; std::vector<float> table; int body; std::vector<Car> cars; mjtByte road[6] = {1, 0, 0, 0, 0, 0}, range[6] = {1, 0, 0, 1, 0, 1};
    std::vector<std::thread> pool; std::mutex mu; std::condition_variable go, done; std::function<void(int)> job; std::atomic<int> next{0}; int gen = 0, busy = 0, jobs = 0, K = 1; bool quit = false; double box[9]; std::vector<double> line, yaw; std::vector<int> lo, ln; std::vector<double> half; const int* at = nullptr;
    void work() { int seen = 0; for (;;) { { std::unique_lock<std::mutex> l(mu); go.wait(l, [&] { return quit || gen != seen; }); if (quit) return; seen = gen; }
        drain(); { std::lock_guard<std::mutex> l(mu); if (!--busy) done.notify_one(); } } }
    void drain() { int n = jobs; for (int i; (i = next.fetch_add(1)) < n;) job(i); }
    void run(std::function<void(int)> f, int n = 0) { { std::lock_guard<std::mutex> l(mu); jobs = n ? n : cars.size(); job = std::move(f); next = 0; busy = pool.size(); ++gen; } go.notify_all(); drain();
        std::unique_lock<std::mutex> l(mu); done.wait(l, [&] { return !busy; }); }
    void step(Car& c, double steer, double speed, double mu_scale) {
        mjData* d = c.d; int t = c.k++; c.sbuf[t % NB] = clamp(steer, -p.max_delta, p.max_delta); c.vbuf[t % NB] = speed * p.kerpm;
        double dd = clamp(p.steer_lag * (c.sbuf[(t - (int)p.kd_steer + NB) % NB] - c.delta), -p.steer_rate, p.steer_rate);
        c.delta = clamp(c.delta + dd, -p.max_delta, p.max_delta);
        int nt = table.size() / 3; double x = (c.delta + p.max_delta) / (2 * p.max_delta) * (nt - 1); int j = clamp((int)x, 0, nt - 2);
        for (int a = 0; a < 3; ++a) c.ang[a] = table[3 * j + a] + (x - j) * (table[3 * j + 3 + a] - table[3 * j + a]);
        double v = .25 * (c.vw[0] + c.vw[1] + c.vw[2] + c.vw[3]), erpm = v * p.kerpm;
        c.sp += clamp(c.vbuf[(t - (int)p.kd_drive + NB) % NB] - c.sp, -p.ramp * p.dt, p.ramp * p.dt);
        double e = c.sp - erpm, sg = erpm + .1 * c.sp + 1e-9 > 0 ? 1 : -1, raw = sg * p.kp * e, om;
        if (std::abs(c.sp) >= p.min_erpm) {
            if (raw <= p.p_drive && raw >= -p.p_brake) c.integ = clamp(c.integ + p.ki * e * p.dt, -p.i_max, p.i_max);
            om = clamp(raw, -p.p_brake, p.p_drive) + sg * c.integ;
            double duty = std::max(std::abs(p.duty_erpm * erpm + p.duty_amp * sg * om) / p.v_nom, .02); om = std::min(std::max(om, -p.i_regen / duty), p.i_max);
        } else { c.integ = 0; om = clamp(sg * p.kp_off * e, -p.p_off, p.p_drive); }
        double cur = sg * om, drive = .25 * p.mass * (cur * p.thrust * p.kr * (cur * v < 0 ? p.brake_gain : 1.) - (p.fric_c * std::tanh(v / .05) + p.fric_v * v) * p.kr);
        const double* R = d->xmat + 9 * body; V X{R[0], R[3], R[6]}, Y{R[1], R[4], R[7]}, Z{R[2], R[5], R[8]}, ray = -1. * Z;
        V pos = vec(d->xpos + 3 * body), cg = vec(d->xipos + 3 * body), vel = vec(d->qvel), w = d->qvel[3] * X + d->qvel[4] * Y + d->qvel[5] * Z;
        double s4[4], sv[4] = {}, fs[4] = {}; bool on[4] = {}; V pt[4], nn[4], fw4[4];
        for (int i = 0; i < 4; ++i) {
            double a = i == 0 ? c.ang[0] : i == 1 ? c.ang[1] : 0; fw4[i] = std::cos(a) * X + std::sin(a) * Y; V lat = cross(Z, fw4[i]);
            V arm = p.wheel[i][0] * X + p.wheel[i][1] * Y + p.wheel[i][2] * Z, hub = pos + arm; double best = -1e9, ws = 0; V q, n, qb, nb; s4[i] = -p.droop[i];
            for (int r = 0; r < 3; ++r) {
                V o = hub + (r == 0 ? 0. : r == 1 ? -p.half_width[i] : p.half_width[i]) * lat + p.ray_off * Z; int id = -1; double N[3];
                double h = mj_ray(m, d, &o.x, &ray.x, road, 1, body, &id, N); V nr = vec(N);
                if (h < 0 || h - p.ray_off > p.radius[i] + p.droop[i] || dot(nr, ray) > -.05) continue;
                double s = p.radius[i] - (h - p.ray_off), g = std::max(s + p.droop[i], 0.); V hit = o + h * ray; q = q + g * hit; n = n + g * nr; ws += g;
                if (s > best) best = s, qb = hit, nb = nr;
            }
            if (best < -1e8) continue;
            if (ws > 0) q = (1 / ws) * q, n = (1 / ws) * n; else q = qb, n = nb;
            n = len(n) > .5 ? (1 / len(n)) * n : V{0, 0, 1}; if (dot(n, Z) < .3) n = {0, 0, 1};
            double rate = dot(vel + cross(w, arm), ray); fs[i] = p.fz0[i] + p.ks[i] * best + p.cs[i] * rate + (best > p.bump[i] ? 20 * p.ks[i] * (best - p.bump[i]) : 0);
            s4[i] = best; sv[i] = rate; on[i] = true; pt[i] = q; nn[i] = n;
        }
        for (int a = 0; a < 2; ++a) if (on[2 * a] && on[2 * a + 1]) { double f = p.arb_k[a] * (s4[2 * a] - s4[2 * a + 1]) + p.arb_c[a] * (sv[2 * a] - sv[2 * a + 1]); fs[2 * a] += f; fs[2 * a + 1] -= f; }
        V F, T;
        for (int i = 0; i < 4; ++i) {
            double fx = 0, fz = 0, u = c.vw[i];
            if (on[i]) {
                V n = nn[i]; fz = clamp(fs[i], 0., p.fz_cap); V f = fw4[i] - dot(fw4[i], n) * n; f = (1 / len(f)) * f; V l = cross(n, f), rel = vel + cross(w, pt[i] - pos);
                double vx = dot(rel, f), vy = dot(rel, l); const double* q = p.tire[i / 2]; double vn = std::sqrt(std::max(u * u, vx * vx) + p.v_eps * p.v_eps);
                double sx = p.kx * (u - vx) / vn, sy = -vy / vn, sm = std::sqrt(sx * sx + sy * sy + 1e-10), bs = q[0] * sm;
                double mu = mu_scale * q[2] * std::sin(q[1] * std::atan(bs - q[3] * (bs - std::atan(bs)))); fx = fz * mu * sx / sm;
                V fw = fz * n + fx * f + (fz * mu * sy / sm) * l; F = F + fw; T = T + cross(pt[i] - cg, fw);
            }
            c.vw[i] = u + p.dt * (drive - fx) / p.wheel_mass; c.spin[i] += c.vw[i] * p.dt / p.radius[i]; c.travel[i] = s4[i]; c.load[i] = fz;
        }
        double vl = dot(vel, X); F = F - (p.drag * p.mass * vl * std::abs(vl)) * X;
        double* out = d->xfrc_applied + 6 * body; out[0] = F.x; out[1] = F.y; out[2] = F.z; out[3] = T.x; out[4] = T.y; out[5] = T.z;
    }
    float walls(Car& c, int i) {   // race.walls in C++
        mjData* d = c.d; const double *R = d->xmat + 9 * body, *q = d->qvel; double* w = d->xfrc_applied + 6 * body; V X{R[0], R[3], R[6]}, Y{R[1], R[4], R[7]}, Z{R[2], R[5], R[8]}, o = vec(d->xpos + 3 * body), cg = vec(d->xipos + 3 * body), om = q[3] * X + q[4] * Y + q[5] * Z;
        int a0 = lo[at[i]], n = ln[at[i]]; double sum = 0;
        for (int a = 0; a < 4; ++a) { V r = (box[0] + (a == 1 || a == 2 ? -box[3] : box[3])) * X + (box[1] + (a >= 2 ? -box[4] : box[4])) * Y + box[2] * Z, p = o + r, e; double best = 1e9; int j = 0;
            for (int k = -25; k < 60; ++k) { int m = a0 + (at[i] - a0 + k + n) % n; V u = p - vec(&line[3 * m]); double s = dot(u, u); if (s < best) best = s, j = m, e = u; }
            V left{-std::sin(yaw[j]), std::cos(yaw[j]), 0}, along{left.y, -left.x, 0}; double lat = dot(e, left), pen = std::abs(lat) - half[j]; if (pen <= 0 || pen > .3 || std::abs(e.z) > .35) continue;
            V in = (lat > 0 ? -1. : 1.) * left, v = vec(q) + cross(om, r); double fn = std::max(box[6] * pen - box[7] * dot(v, in), 0.); V f = fn * in - (box[8] * fn * std::tanh(dot(v, along) / .1)) * along;
            w[0] += f.x; w[1] += f.y; w[5] += (p.x - cg.x) * f.y - (p.y - cg.y) * f.x; sum += fn; }
        return sum;
    }
    float contact(Car& A, Car& B) {   // race.contact in C++: bodies as boxes seen from above, equal and opposite forces. Returns the push, N
        struct W { double x, y; }; auto dt2 = [](W a, W b) { return a.x * b.x + a.y * b.y; }; mjData* D[2] = {A.d, B.d}; V c[2], o[2], om[2], cg[2], ve[2]; W X[2], Y[2]; double hx = box[3], hy = box[4];
        for (int k = 0; k < 2; ++k) { const double *R = D[k]->xmat + 9 * body, *q = D[k]->qvel; double l = std::hypot(R[0], R[3]); X[k] = {R[0] / l, R[3] / l}; Y[k] = {-X[k].y, X[k].x}; o[k] = vec(D[k]->xpos + 3 * body); cg[k] = vec(D[k]->xipos + 3 * body); ve[k] = vec(q);
            c[k] = o[k] + V{R[0] * box[0] + R[1] * box[1] + R[2] * box[2], R[3] * box[0] + R[4] * box[1] + R[5] * box[2], R[6] * box[0] + R[7] * box[1] + R[8] * box[2]}; om[k].z = R[6] * q[3] + R[7] * q[4] + R[8] * q[5]; }
        if (std::abs(c[0].z - c[1].z) > 2.5 * box[5]) return 0; W d{c[1].x - c[0].x, c[1].y - c[0].y}, n{}; if (std::hypot(d.x, d.y) > 2 * std::hypot(hx, hy)) return 0;
        double pen = 1e9; for (W u : {X[0], Y[0], X[1], Y[1]}) { double g = dt2(d, u), q = -std::abs(g); for (int k = 0; k < 2; ++k) q += hx * std::abs(dt2(X[k], u)) + hy * std::abs(dt2(Y[k], u)); if (q < pen) pen = q, n = g < 0 ? W{-u.x, -u.y} : u; }
        if (pen <= 0) return 0; W p{}; int cnt = 0;
        for (int k = 0; k < 2; ++k) for (int a = 0; a < 4; ++a) { double sx = a == 1 || a == 2 ? -hx : hx, sy = a >= 2 ? -hy : hy; W v{c[k].x + sx * X[k].x + sy * Y[k].x, c[k].y + sx * X[k].y + sy * Y[k].y}, r{v.x - c[1 - k].x, v.y - c[1 - k].y};
            if (std::abs(dt2(r, X[1 - k])) <= hx && std::abs(dt2(r, Y[1 - k])) <= hy) p.x += v.x, p.y += v.y, ++cnt; }
        if (cnt) p.x /= cnt, p.y /= cnt; else p = {(c[0].x + c[1].x) / 2, (c[0].y + c[1].y) / 2};
        W r{ve[0].x - om[0].z * (p.y - o[0].y) - ve[1].x + om[1].z * (p.y - o[1].y), ve[0].y + om[0].z * (p.x - o[0].x) - ve[1].y - om[1].z * (p.x - o[1].x)}, t{-n.y, n.x};
        double fn = std::max(box[6] * pen + box[7] * dt2(r, n), 0.), ft = box[8] * fn * std::tanh(dt2(r, t) / .1); W f{fn * n.x + ft * t.x, fn * n.y + ft * t.y};
        for (int k = 0; k < 2; ++k) { double s = k ? 1 : -1, *w = D[k]->xfrc_applied + 6 * body; w[0] += s * f.x; w[1] += s * f.y; w[5] += s * ((p.x - cg[k].x) * f.y - (p.y - cg[k].y) * f.x); }
        return fn;
    }
};
}
extern "C" {
API void* srx_new(void* model, const double* par, int npar, const float* table, int nt, int n, int threads) {
    if (npar * sizeof(double) != sizeof(P)) return nullptr;
    auto* s = new Sim; s->m = (const mjModel*)model; std::memcpy(&s->p, par, sizeof(P)); s->table.assign(table, table + 3 * nt); s->body = mj_name2id(s->m, mjOBJ_BODY, "srx");
    s->cars.resize(n); for (auto& c : s->cars) { std::memset(&c, 0, sizeof c); c.d = mj_makeData(s->m); }
    for (int i = 1; i < threads; ++i) s->pool.emplace_back([s] { s->work(); });
    return s;
}
API void srx_walls(void* h, const double* p, const double* yaw, const int* lo, const int* ln, int n, const double* half, const int* at) { auto* s = (Sim*)h; s->line.assign(p, p + 3 * n); s->yaw.assign(yaw, yaw + n); s->lo.assign(lo, lo + n); s->ln.assign(ln, ln + n); s->half.assign(half, half + n); s->at = at; }
API void srx_race(void* h, int K, const double* box) { auto* s = (Sim*)h; s->K = K; std::memcpy(s->box, box, sizeof s->box); }
API void srx_reset(void* h, int i, const double* qpos) { auto* s = (Sim*)h; Car& c = s->cars[i]; mjData* d = c.d; std::memset(&c, 0, sizeof c); c.d = d; mj_resetData(s->m, d); mju_copy(d->qpos, qpos, 7); mj_forward(s->m, d); }
API void srx_step(void* h, const float* cmd, const float* mu, int sub, float* qpos, float* qvel, float* vis, float* hit, float* wall) {
    auto* s = (Sim*)h; const int K = s->K; s->run([=](int g) { for (int i = g * K; i < g * K + K; ++i) hit[i] = wall[i] = 0;
        for (int k = 0; k < sub; ++k) {
            for (int i = g * K; i < g * K + K; ++i) s->step(s->cars[i], cmd[2 * i], cmd[2 * i + 1], mu[i]);
            for (int i = g * K; i < g * K + K; ++i) for (int j = i + 1; j < g * K + K; ++j) { float f = s->contact(s->cars[i], s->cars[j]) * s->p.dt; hit[i] += f; hit[j] += f; }
            if (s->at) for (int i = g * K; i < g * K + K; ++i) wall[i] += s->walls(s->cars[i], i) * s->p.dt;
            for (int i = g * K; i < g * K + K; ++i) mj_step(s->m, s->cars[i].d);
        }
        for (int i = g * K; i < g * K + K; ++i) { Car& c = s->cars[i];
        for (int j = 0; j < 7; ++j) qpos[7 * i + j] = c.d->qpos[j]; for (int j = 0; j < 6; ++j) qvel[6 * i + j] = c.d->qvel[j];
        float* v = vis + 14 * i; v[0] = c.ang[0]; v[1] = c.ang[1]; for (int j = 0; j < 4; ++j) v[2 + j] = c.travel[j], v[6 + j] = c.spin[j], v[10 + j] = c.load[j]; } }, s->cars.size() / K);
}
API void srx_lidar(void* h, const double* pos, const double* dirs, int nb, double far, float* out) {
    auto* s = (Sim*)h; s->run([=](int i) { mjData* d = s->cars[i].d; mj_kinematics(s->m, d); const double* R = d->xmat + 9 * s->body; double o[3]; mju_mulMatVec3(o, R, pos); mju_addTo3(o, d->xpos + 3 * s->body);
        std::vector<double> v(3 * nb), r(nb); std::vector<int> id(nb); for (int j = 0; j < nb; ++j) mju_mulMatVec3(&v[3 * j], R, dirs + 3 * j);
        mj_multiRay(s->m, d, o, v.data(), s->range, 1, s->body, id.data(), r.data(), nullptr, nb, far); for (int j = 0; j < nb; ++j) out[(size_t)i * nb + j] = id[j] < 0 || r[j] > far ? far : r[j]; });
}
API void srx_free(void* h) { auto* s = (Sim*)h; { std::lock_guard<std::mutex> l(s->mu); s->quit = true; } s->go.notify_all(); for (auto& t : s->pool) t.join(); for (auto& c : s->cars) mj_deleteData(c.d); delete s; }
}

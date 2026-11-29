// ectbn_fast._core: compiled simulator and sufficient-statistic replay for ectbn.
//
// This module works on flat arrays only; ectbn (src/ectbn/_fast.py) converts a
// Network to these arrays and the results back to Python objects. The model
// semantics follow ectbn.simulate.gillespie exactly:
//
//   * log rate of k -> l for component c:
//       log Q_active[k, l] + sum over parents p (in network.parents[c] order)
//         theta_(p,c)[src_prev, src_curr, tgt_at_event, k, l]
//     where src_prev falls back to the parent's initial_state before its first
//     transition, and tgt_at_event is c's state at p's last transition
//     (initially c's state at t = 0). Only entries with Q_active[k, l] > 0 exist.
//   * Direct method: holding time Exp(R) drawn as exp(log E - log R), E ~ Exp(1),
//     R by log-sum-exp; the firing transition by Gumbel-max over log rates, in
//     component order then target-state order.
//   * After a firing, only the fired component and its children are recomputed.
//   * Q_schedule boundaries: if a boundary falls at or before min(candidate time,
//     T_max), jump to it, switch the regimes that start there, and draw afresh
//     (restart the clock; exact by memorylessness). Each loop iteration, event or
//     boundary, counts towards max_events.
//
// The random stream (xoshiro256++, seeded through splitmix64) differs from
// NumPy's, so trajectories match the Python backend in distribution, not path
// by path.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

template <class T>
using In = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

template <class T>
static std::vector<T> to_vec(const In<T>& a) {
    return std::vector<T>(a.data(), a.data() + a.shape(0));
}

template <class T>
static nb::ndarray<nb::numpy, T, nb::ndim<1>> to_numpy(std::vector<T>&& v) {
    auto* owned = new std::vector<T>(std::move(v));
    nb::capsule owner(owned, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
    return nb::ndarray<nb::numpy, T, nb::ndim<1>>(owned->data(), {owned->size()}, owner);
}

static void require(bool ok, const std::string& msg) {
    if (!ok) throw std::invalid_argument(msg);
}

// ---------------------------------------------------------------------------
// Random numbers: xoshiro256++ (Blackman & Vigna), seeded by splitmix64.

struct Rng {
    uint64_t s[4];
    static uint64_t splitmix64(uint64_t& x) {
        uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    explicit Rng(uint64_t seed) {
        for (auto& v : s) v = splitmix64(seed);
    }
    static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    uint64_t next() {
        const uint64_t result = rotl(s[0] + s[3], 23) + s[0];
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }
    // Uniform on the open interval (0, 1): 53-bit grid shifted by half a step.
    double open01() { return (static_cast<double>(next() >> 11) + 0.5) * 0x1.0p-53; }
    double exp1() { return -std::log(open01()); }
    double gumbel() { return -std::log(-std::log(open01())); }
};

// ---------------------------------------------------------------------------
// Network in flat form.

struct Net {
    int32_t n = 0;
    std::vector<int32_t> m, init;
    std::vector<int64_t> q_off;          // baseline generator of component c at q[q_off[c]]
    std::vector<double> q;               // all generators, row-major
    std::vector<int64_t> sched_ptr;      // regimes of c: sched_ptr[c] .. sched_ptr[c+1]-1
    std::vector<double> sched_t;         // regime start times (strictly increasing per c)
    std::vector<int64_t> sched_q_off;    // regime generator at q[sched_q_off[j]]
    std::vector<int64_t> par_ptr;        // parents of c: par_ptr[c] .. par_ptr[c+1]-1
    std::vector<int32_t> par_src, par_edge;
    std::vector<int64_t> ch_ptr;         // children of c
    std::vector<int32_t> ch_tgt, ch_edge;
    std::vector<int32_t> e_src, e_tgt;
    std::vector<int64_t> th_off;         // theta of edge e at th[th_off[e]], shape (ms, ms, mt, mt, mt)
    std::vector<double> th;
    std::vector<int64_t> trig_off;       // trig[trig_off[c] + state] = 1 if a trigger state
    std::vector<uint8_t> trig;

    Net(In<int32_t> m_, In<int32_t> init_, In<double> q_, In<int64_t> q_off_,
        In<int64_t> sched_ptr_, In<double> sched_t_, In<int64_t> sched_q_off_,
        In<int64_t> par_ptr_, In<int32_t> par_src_, In<int32_t> par_edge_,
        In<int64_t> ch_ptr_, In<int32_t> ch_tgt_, In<int32_t> ch_edge_,
        In<int32_t> e_src_, In<int32_t> e_tgt_, In<double> th_, In<int64_t> th_off_,
        In<uint8_t> trig_, In<int64_t> trig_off_)
        : m(to_vec(m_)), init(to_vec(init_)), q_off(to_vec(q_off_)), q(to_vec(q_)),
          sched_ptr(to_vec(sched_ptr_)), sched_t(to_vec(sched_t_)), sched_q_off(to_vec(sched_q_off_)),
          par_ptr(to_vec(par_ptr_)), par_src(to_vec(par_src_)), par_edge(to_vec(par_edge_)),
          ch_ptr(to_vec(ch_ptr_)), ch_tgt(to_vec(ch_tgt_)), ch_edge(to_vec(ch_edge_)),
          e_src(to_vec(e_src_)), e_tgt(to_vec(e_tgt_)), th_off(to_vec(th_off_)), th(to_vec(th_)),
          trig_off(to_vec(trig_off_)), trig(to_vec(trig_)) {
        n = static_cast<int32_t>(m.size());
        validate();
    }

    // Every index used by the kernels is checked here once, so malformed input
    // raises instead of reading out of bounds.
    void validate() const {
        const size_t N = static_cast<size_t>(n);
        const size_t E = e_src.size();
        require(init.size() == N && q_off.size() == N && trig_off.size() == N, "per-component array sizes differ");
        require(sched_ptr.size() == N + 1 && par_ptr.size() == N + 1 && ch_ptr.size() == N + 1, "pointer arrays must have n+1 entries");
        require(e_tgt.size() == E && th_off.size() == E, "per-edge array sizes differ");
        require(sched_q_off.size() == sched_t.size(), "schedule array sizes differ");
        require(par_src.size() == par_edge.size() && ch_tgt.size() == ch_edge.size(), "parent/child array sizes differ");
        auto check_ptr = [](const std::vector<int64_t>& p, size_t len, const char* what) {
            require(p.front() == 0 && static_cast<size_t>(p.back()) == len, std::string(what) + " pointer does not span its array");
            for (size_t i = 0; i + 1 < p.size(); ++i) require(p[i] <= p[i + 1], std::string(what) + " pointer decreases");
        };
        check_ptr(sched_ptr, sched_t.size(), "schedule");
        check_ptr(par_ptr, par_src.size(), "parent");
        check_ptr(ch_ptr, ch_tgt.size(), "child");
        auto in_q = [&](int64_t off, int32_t mc) {
            return off >= 0 && static_cast<uint64_t>(off) + static_cast<uint64_t>(mc) * mc <= q.size();
        };
        for (int32_t c = 0; c < n; ++c) {
            require(m[c] >= 1, "a component needs at least one state");
            require(init[c] >= 0 && init[c] < m[c], "initial state out of range");
            require(in_q(q_off[c], m[c]), "generator offset out of range");
            require(trig_off[c] >= 0 && static_cast<size_t>(trig_off[c] + m[c]) <= trig.size(), "trigger offset out of range");
            for (int64_t j = sched_ptr[c]; j < sched_ptr[c + 1]; ++j) {
                require(in_q(sched_q_off[j], m[c]), "schedule generator offset out of range");
                require(sched_t[j] > (j > sched_ptr[c] ? sched_t[j - 1] : 0.0), "schedule times must increase and be > 0");
            }
            for (int64_t j = par_ptr[c]; j < par_ptr[c + 1]; ++j) {
                const int32_t e = par_edge[j];
                require(e >= 0 && static_cast<size_t>(e) < E, "parent edge index out of range");
                require(e_tgt[e] == c && e_src[e] == par_src[j], "parent list disagrees with the edge list");
            }
            for (int64_t j = ch_ptr[c]; j < ch_ptr[c + 1]; ++j) {
                const int32_t e = ch_edge[j];
                require(e >= 0 && static_cast<size_t>(e) < E, "child edge index out of range");
                require(e_src[e] == c && e_tgt[e] == ch_tgt[j], "child list disagrees with the edge list");
            }
        }
        for (size_t e = 0; e < E; ++e) {
            require(e_src[e] >= 0 && e_src[e] < n && e_tgt[e] >= 0 && e_tgt[e] < n, "edge endpoint out of range");
            const uint64_t ms = m[e_src[e]], mt = m[e_tgt[e]];
            require(th_off[e] >= 0 && static_cast<uint64_t>(th_off[e]) + ms * ms * mt * mt * mt <= th.size(), "theta offset out of range");
        }
    }

    double theta(int32_t e, int32_t sp, int32_t sc, int32_t ta, int32_t k, int32_t l) const {
        const int64_t ms = m[e_src[e]], mt = m[e_tgt[e]];
        return th[th_off[e] + (((((sp * ms) + sc) * mt + ta) * mt + k) * mt + l)];
    }
    bool is_trigger(int32_t c, int32_t state) const { return trig[trig_off[c] + state] != 0; }
};

// ---------------------------------------------------------------------------
// Simulation.

struct SimOut {
    std::vector<double> t;
    std::vector<int32_t> comp, from, to;
    double t_end = 0.0;
    bool truncated = false;
};

static SimOut simulate_one(const Net& N, const std::vector<int32_t>& s0, double T_max,
                           int64_t max_events, uint64_t seed) {
    const int32_t n = N.n;
    const size_t E = N.e_src.size();
    Rng rng(seed);
    std::vector<int32_t> cur(s0), prev(n, -1), tgt_at(E);
    for (size_t e = 0; e < E; ++e) tgt_at[e] = cur[N.e_tgt[e]];
    std::vector<int64_t> regime(n, -1);  // -1: baseline Q, else index into the schedule arrays

    std::vector<double> bounds(N.sched_t);
    std::sort(bounds.begin(), bounds.end());
    bounds.erase(std::unique(bounds.begin(), bounds.end()), bounds.end());
    size_t next_bound = 0;

    std::vector<std::vector<std::pair<int32_t, double>>> cache(n);
    auto recompute = [&](int32_t c) {
        auto& out = cache[c];
        out.clear();
        const int32_t mc = N.m[c], k = cur[c];
        const double* Q = &N.q[regime[c] < 0 ? N.q_off[c] : N.sched_q_off[regime[c]]];
        for (int32_t l = 0; l < mc; ++l) {
            if (l == k) continue;
            const double base = Q[static_cast<int64_t>(k) * mc + l];
            if (base <= 0.0) continue;
            double theta_sum = 0.0;
            for (int64_t j = N.par_ptr[c]; j < N.par_ptr[c + 1]; ++j) {
                const int32_t src = N.par_src[j], e = N.par_edge[j];
                const int32_t sp = prev[src] >= 0 ? prev[src] : N.init[src];
                theta_sum += N.theta(e, sp, cur[src], tgt_at[e], k, l);
            }
            out.emplace_back(l, std::log(base) + theta_sum);
        }
    };
    for (int32_t c = 0; c < n; ++c) recompute(c);

    SimOut out;
    std::vector<double> log_rates;
    std::vector<int32_t> key_c, key_l;
    double t = 0.0;
    bool exhausted = true;
    for (int64_t it = 0; it < max_events; ++it) {
        log_rates.clear();
        key_c.clear();
        key_l.clear();
        for (int32_t c = 0; c < n; ++c)
            for (const auto& [l, v] : cache[c]) {
                log_rates.push_back(v);
                key_c.push_back(c);
                key_l.push_back(l);
            }
        if (log_rates.empty()) { exhausted = false; break; }  // absorbing state

        const double mx = *std::max_element(log_rates.begin(), log_rates.end());
        double total = 0.0;
        for (double v : log_rates) total += std::exp(v - mx);
        const double log_R = std::log(total) + mx;

        const double dt = std::exp(std::log(rng.exp1()) - log_R);
        const double t_candidate = t + dt;

        if (next_bound < bounds.size()) {
            const double tb = bounds[next_bound];
            if (tb <= std::min(t_candidate, T_max)) {
                t = tb;
                ++next_bound;
                for (int32_t c = 0; c < n; ++c) {
                    const int64_t j = regime[c] < 0 ? N.sched_ptr[c] : regime[c] + 1;
                    if (j < N.sched_ptr[c + 1] && N.sched_t[j] == tb) {
                        regime[c] = j;
                        recompute(c);
                    }
                }
                continue;
            }
        }
        if (t_candidate > T_max) { exhausted = false; break; }
        t = t_candidate;

        size_t best = 0;
        double best_v = -std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < log_rates.size(); ++i) {
            const double g = log_rates[i] + rng.gumbel();
            if (g > best_v) { best_v = g; best = i; }
        }
        const int32_t fc = key_c[best], to = key_l[best], fr = cur[fc];
        prev[fc] = fr;
        cur[fc] = to;
        for (int64_t j = N.ch_ptr[fc]; j < N.ch_ptr[fc + 1]; ++j) tgt_at[N.ch_edge[j]] = cur[N.ch_tgt[j]];
        recompute(fc);
        for (int64_t j = N.ch_ptr[fc]; j < N.ch_ptr[fc + 1]; ++j) recompute(N.ch_tgt[j]);

        out.t.push_back(t);
        out.comp.push_back(fc);
        out.from.push_back(fr);
        out.to.push_back(to);
    }
    out.truncated = exhausted;
    out.t_end = exhausted ? t : T_max;
    return out;
}

static std::vector<int32_t> check_s0(const Net& N, const In<int32_t>& s0_) {
    std::vector<int32_t> s0 = to_vec(s0_);
    require(s0.size() == static_cast<size_t>(N.n), "s0 must give a state for every component");
    for (int32_t c = 0; c < N.n; ++c) require(s0[c] >= 0 && s0[c] < N.m[c], "s0 state out of range");
    return s0;
}

static nb::tuple pack(SimOut&& r) {
    const double t_end = r.t_end;
    const bool truncated = r.truncated;
    return nb::make_tuple(to_numpy(std::move(r.t)), to_numpy(std::move(r.comp)),
                          to_numpy(std::move(r.from)), to_numpy(std::move(r.to)), t_end, truncated);
}

static nb::tuple simulate(const Net& N, In<int32_t> s0_, double T_max, int64_t max_events, uint64_t seed) {
    require(std::isfinite(T_max) && T_max > 0.0, "T_max must be finite and > 0");
    require(max_events >= 0, "max_events must be >= 0");
    std::vector<int32_t> s0 = check_s0(N, s0_);
    SimOut r;
    {
        nb::gil_scoped_release release;
        r = simulate_one(N, s0, T_max, max_events, seed);
    }
    return pack(std::move(r));
}

// Independent replications on a thread pool; result i uses seeds[i], so the
// output does not depend on the number of threads.
static std::vector<nb::tuple> simulate_many(const Net& N, In<int32_t> s0_, double T_max, int64_t max_events,
                                            std::vector<uint64_t> seeds, int n_threads) {
    require(std::isfinite(T_max) && T_max > 0.0, "T_max must be finite and > 0");
    require(max_events >= 0, "max_events must be >= 0");
    std::vector<int32_t> s0 = check_s0(N, s0_);
    std::vector<SimOut> results(seeds.size());
    {
        nb::gil_scoped_release release;
        const size_t workers = std::max<size_t>(1, std::min<size_t>(n_threads > 0 ? n_threads : 1, seeds.size()));
        std::vector<std::thread> pool;
        for (size_t w = 0; w < workers; ++w)
            pool.emplace_back([&, w] {
                for (size_t i = w; i < seeds.size(); i += workers)
                    results[i] = simulate_one(N, s0, T_max, max_events, seeds[i]);
            });
        for (auto& th : pool) th.join();
    }
    std::vector<nb::tuple> out;
    out.reserve(results.size());
    for (auto& r : results) out.push_back(pack(std::move(r)));
    return out;
}

// ---------------------------------------------------------------------------
// Sufficient statistics by replaying a trajectory.
//
// A component's stratum (its state and its parents' context) can only change
// when it or one of its parents fires, so its exposure is credited once per
// such change ("flush") instead of once per event of any component. Modes:
//   0  key (k, a_1..a_P): parents' trigger activations   [compute_exposures_and_counts]
//   1  key (k, u_1..u_P): parents' states                [estimate_cims]
//   2  edge e, key (k, src_prev, a), src_prev -1 = None  [..._by_prev_state]
//   3  edge e, key (k, tgt_at_event, a)                  [..._by_tgt_at_event]
// Counts use (k, l, ...) with the stratum just before the transition. Modes
// 0, 2 and 3 skip zero-length intervals and a transition that follows one, as
// the Python functions do; mode 1 keeps them, as estimate_cims does.

using Key = std::vector<int32_t>;

struct Stats {
    int mode = 0;
    int32_t edge = -1;
    std::vector<std::map<Key, double>> exposure;
    std::vector<std::map<Key, int64_t>> count;
};

static void replay_one(const Net& N, Stats& S, const std::vector<int32_t>& s0, const double* times,
                       const int32_t* comp, const int32_t* from, const int32_t* to, size_t n_ev, double T_max) {
    const int32_t n = N.n;
    const bool edge_mode = S.mode >= 2;
    const int32_t es = edge_mode ? N.e_src[S.edge] : -1, et = edge_mode ? N.e_tgt[S.edge] : -1;
    const bool keep_zero = S.mode == 1;

    std::vector<int32_t> cur(s0), prev(n, -1);
    int32_t tgt_at = edge_mode ? cur[et] : 0;
    std::vector<double> last(n, 0.0);

    auto stratum = [&](int32_t c) {
        Key key;
        key.push_back(cur[c]);
        if (S.mode == 0 || S.mode == 1) {
            for (int64_t j = N.par_ptr[c]; j < N.par_ptr[c + 1]; ++j) {
                const int32_t p = N.par_src[j];
                key.push_back(S.mode == 0 ? static_cast<int32_t>(N.is_trigger(p, cur[p])) : cur[p]);
            }
        } else {
            key.push_back(S.mode == 2 ? prev[es] : tgt_at);
            key.push_back(static_cast<int32_t>(N.is_trigger(es, cur[es])));
        }
        return key;
    };
    auto flush = [&](int32_t c, double t) {
        const double dt = t - last[c];
        if (dt > 0.0 || keep_zero) S.exposure[edge_mode ? 0 : c][stratum(c)] += dt;
        last[c] = t;
    };

    double t_prev_event = 0.0;
    for (size_t i = 0; i < n_ev; ++i) {
        const double t = times[i];
        const int32_t c = comp[i];
        require(c >= 0 && c < n, "trajectory component index out of range");
        require(from[i] == cur[c], "trajectory from_state does not match the replayed state");
        require(to[i] >= 0 && to[i] < N.m[c] && to[i] != from[i], "trajectory to_state out of range");
        require(t >= t_prev_event && t <= T_max, "trajectory times must be non-decreasing and <= T_max");

        // Exposure up to t for every component whose stratum this event changes.
        if (edge_mode) {
            if (c == es || c == et) flush(et, t);
        } else {
            flush(c, t);
            for (int64_t j = N.ch_ptr[c]; j < N.ch_ptr[c + 1]; ++j) flush(N.ch_tgt[j], t);
        }
        const bool counted = keep_zero || t - t_prev_event > 0.0;
        if (counted && (!edge_mode || c == et)) {
            Key key = stratum(c);
            key.insert(key.begin() + 1, to[i]);
            S.count[edge_mode ? 0 : c][key] += 1;
        }
        prev[c] = cur[c];
        cur[c] = to[i];
        if (edge_mode && c == es) tgt_at = cur[et];
        t_prev_event = t;
    }
    if (edge_mode) {
        flush(et, T_max);
    } else {
        for (int32_t c = 0; c < n; ++c) flush(c, T_max);
    }
}

// trajectories: list of (s0, times, comp, from, to, T_max)
using TrajIn = std::tuple<In<int32_t>, In<double>, In<int32_t>, In<int32_t>, In<int32_t>, double>;

static nb::tuple replay_stats(const Net& N, std::vector<TrajIn> trajectories, int mode, int32_t edge) {
    require(mode >= 0 && mode <= 3, "mode must be 0, 1, 2 or 3");
    if (mode >= 2) require(edge >= 0 && static_cast<size_t>(edge) < N.e_src.size(), "edge index out of range");
    Stats S;
    S.mode = mode;
    S.edge = edge;
    const size_t slots = mode >= 2 ? 1 : static_cast<size_t>(N.n);
    S.exposure.resize(slots);
    S.count.resize(slots);
    for (const auto& tr : trajectories) {
        const auto& [s0_, times, comp, from, to, T_max] = tr;
        std::vector<int32_t> s0 = check_s0(N, s0_);
        const size_t n_ev = times.shape(0);
        require(comp.shape(0) == n_ev && from.shape(0) == n_ev && to.shape(0) == n_ev, "trajectory arrays differ in length");
        nb::gil_scoped_release release;
        replay_one(N, S, s0, times.data(), comp.data(), from.data(), to.data(), n_ev, T_max);
    }
    // Returned as lists of (slot, key, value); ectbn turns them into its dicts.
    std::vector<std::tuple<int32_t, Key, double>> exposure;
    std::vector<std::tuple<int32_t, Key, int64_t>> count;
    for (size_t c = 0; c < slots; ++c) {
        for (const auto& [k, v] : S.exposure[c]) exposure.emplace_back(static_cast<int32_t>(c), k, v);
        for (const auto& [k, v] : S.count[c]) count.emplace_back(static_cast<int32_t>(c), k, v);
    }
    return nb::make_tuple(exposure, count);
}

NB_MODULE(_core, mod) {
    mod.doc() = "Compiled simulator and sufficient statistics for ectbn (array-level API).";
    mod.attr("API_VERSION") = 1;

    nb::class_<Net>(mod, "Net")
        .def(nb::init<In<int32_t>, In<int32_t>, In<double>, In<int64_t>, In<int64_t>, In<double>, In<int64_t>,
                      In<int64_t>, In<int32_t>, In<int32_t>, In<int64_t>, In<int32_t>, In<int32_t>, In<int32_t>,
                      In<int32_t>, In<double>, In<int64_t>, In<uint8_t>, In<int64_t>>(),
             "m"_a, "init"_a, "q"_a, "q_off"_a, "sched_ptr"_a, "sched_t"_a, "sched_q_off"_a, "par_ptr"_a,
             "par_src"_a, "par_edge"_a, "ch_ptr"_a, "ch_tgt"_a, "ch_edge"_a, "e_src"_a, "e_tgt"_a, "th"_a,
             "th_off"_a, "trig"_a, "trig_off"_a)
        .def_prop_ro("n_components", [](const Net& N) { return N.n; })
        .def_prop_ro("n_edges", [](const Net& N) { return N.e_src.size(); });

    mod.def("simulate", &simulate, "net"_a, "s0"_a, "T_max"_a, "max_events"_a, "seed"_a,
            "One trajectory: (times, components, from_states, to_states, t_end, truncated).");
    mod.def("simulate_many", &simulate_many, "net"_a, "s0"_a, "T_max"_a, "max_events"_a, "seeds"_a,
            "n_threads"_a, "Independent trajectories, one per seed, on n_threads threads.");
    mod.def("replay_stats", &replay_stats, "net"_a, "trajectories"_a, "mode"_a, "edge"_a = -1,
            "Exposures and counts by replaying trajectories: (exposures, counts) as (slot, key, value) lists.");
}

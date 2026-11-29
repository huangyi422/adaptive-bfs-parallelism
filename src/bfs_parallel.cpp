#include "bfs.h"

#include <omp.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef BFS_ADAPTIVE_TRACE
#include <cstdio>
#endif

// ============================================================================
// Parallel level-synchronous BFS on a CSR graph.
//
// The scheduling policy of every version is the same as before:
//   bfs_static         : omp for schedule(runtime) with omp_set_schedule(static, 1)
//   bfs_guided         : omp for schedule(runtime) with omp_set_schedule(guided, 1)
//   bfs_edge_balanced  : every thread gets an equal slice of the frontier's edges
//   bfs_adaptive       : serial / static / guided / edge-balanced chosen per level
//
// What was changed is everything around the scheduling policy that kept the
// speed-up low:
//
//  1. Test-and-test-and-set.  A plain load of dist[v] now comes before the CAS.
//     Previously every edge executed a locked cmpxchg (even when v was long
//     visited), which drags the cache line of dist[v] into exclusive state on
//     every core.  Now only ~one CAS per *vertex* is executed.
//  2. No false sharing.  The per-thread output buffers used to be
//     std::vector<std::vector<int>>: the 24-byte vector headers of neighbouring
//     threads share a cache line and push_back writes the header every time.
//     Buffers are now thread-private objects on the thread's own stack.
//  3. No serial merge, no per-level allocation.  All frontiers live in ONE
//     preallocated array (each vertex enters it at most once).  A thread stages
//     discovered vertices in a small private buffer and copies it into the
//     array in blocks, reserving the block with a single fetch_add.
//  4. The degree prefix sum (edge-balanced / adaptive) is built in parallel
//     with a two-pass block scan instead of a serial loop.
//  5. Initialisation and copy-out of the distance array are parallel.
//  6. bfs_adaptive measures the frontier first (statistics only, no prefix
//     array) and builds the edge prefix only on levels that really use the
//     edge-balanced strategy.  See "Adaptive policy" below.
//  7. Tiny frontiers are processed by one thread (`if` clause on the parallel
//     region) because forking a team costs more than the work.  The schedule
//     clauses are untouched; with the clause false it is simply a team of one.
// ============================================================================

namespace {

// ----------------------------------------------------------------------------
// Tuning constants (internal).  Set kMinParallelVertices / kMinParallelEdges to
// 0 to always fork a team, as the original code did.
// ----------------------------------------------------------------------------
constexpr int       kFlushSize           = 1024;     // ints staged per thread before publishing
constexpr long long kMinParallelVertices = 1024;     // vertex-scheduled versions: smaller frontier -> 1 thread
constexpr long long kMinParallelEdges    = 4096;     // edge-balanced version: fewer edges -> 1 thread
constexpr long long kMinParallelScan     = 2048;     // frontier size above which the prefix sum is parallel
constexpr int       kMinParallelInit     = 1 << 15;  // vertex count above which init / copy-out are parallel

// ----------------------------------------------------------------------------
// Adaptive policy (bfs_adaptive).  Initial, experimental thresholds: tune them
// against the per-level trace (compile with -DBFS_ADAPTIVE_TRACE).
//
//   total_edges < kSerialMaxEdges                                         -> serial
//   skew >= kEdgeBalancedSkew                                             -> edge-balanced
//   one vertex holds more than 1/threads of the edges                     -> edge-balanced
//   avg_degree <= kStaticMaxAvgDegree  and  skew <= kStaticMaxSkew        -> static
//   otherwise                                                             -> guided
//
// avg_degree = total_edges / (number of frontier vertices with degree > 0)
// skew       = max_degree / avg_degree          (same definition as before)
//
// Differences from the original design note (the decisions of the first two are
// switchable below; the third changes speed only, never the decision):
//  * kSerialMaxFrontier: the note also sends every frontier with fewer than 1024
//    vertices to the serial path.  Vertex count is not work: a frontier made of
//    one or two hubs has few vertices and millions of edges, and is exactly the
//    case the edge-balanced strategy exists for.  Disabled (0) by default; set it
//    to 1024 to get the note's rule.
//  * kEdgeBalanceDominantVertex: skew = max/avg can never exceed the number of
//    frontier vertices, so it cannot flag a frontier dominated by one hub (a
//    single-vertex frontier always has skew 1.0).  If the largest vertex alone is
//    more than one thread's fair share of the edges, vertex-level scheduling
//    (static or guided) cannot balance the level, so edge-balanced is used.
//  * The statistics pass is parallel for large frontiers (kMinParallelStats): the
//    statistics, and therefore the decisions, are identical to a serial pass.
// ----------------------------------------------------------------------------
constexpr long long kSerialMaxFrontier         = 0;      // 0 = off (the note proposes 1024)
constexpr long long kSerialMaxEdges            = 1024;
constexpr double    kEdgeBalancedSkew          = 4.0;
constexpr long long kEdgeBalancedMinEdges      = 50000;
constexpr double    kEdgeBalancedMinAvgDegree  = 5.3;
constexpr double    kEdgeBalancedDominantRatio = 2.3;
constexpr double    kStaticMaxAvgDegree        = 3.0;
constexpr double    kStaticMaxSkew             = 1.5;

// The statistics pass runs in parallel for frontiers with at least this many
// vertices (a serial pass is a serial fraction of every BFS).  Use a huge value,
// e.g. LLONG_MAX, to get a strictly serial pass.
constexpr long long kMinParallelStats = 2048;

// Element types of the CSR arrays, whatever Graph declares them as.
using OffsetT = typename std::decay<decltype(std::declval<const Graph&>().offsets[0])>::type;
using EdgeT   = typename std::decay<decltype(std::declval<const Graph&>().edges[0])>::type;

// A shared counter alone on its cache line.
struct alignas(64) PaddedCounter {
    std::atomic<long long> value;
    char pad[64 - sizeof(std::atomic<long long>)];
};

// ----------------------------------------------------------------------------
// Claim vertex v for the next level.  Returns true for exactly one thread.
// ----------------------------------------------------------------------------
inline bool try_claim(std::atomic<int>& d, int next_level) {
    // Cheap shared-state read first: most edges lead to already visited vertices.
    if (d.load(std::memory_order_relaxed) != -1) {
        return false;
    }
    int expected = -1;
    return d.compare_exchange_strong(expected, next_level,
                                     std::memory_order_relaxed,
                                     std::memory_order_relaxed);
}

// ----------------------------------------------------------------------------
// Thread-private staging buffer for newly discovered vertices.  Lives on the
// stack of the thread that owns it (no false sharing, no heap allocation).
// Full blocks are copied into the shared next-frontier at a position reserved
// with one atomic fetch_add.
// ----------------------------------------------------------------------------
class FrontierWriter {
public:
    FrontierWriter(int* frontier_queue, std::atomic<long long>& cursor)
        : fq_(frontier_queue), cursor_(cursor), count_(0) {}

    void push(int v) {
        if (count_ == kFlushSize) {
            flush();
        }
        buf_[count_++] = v;
    }

    void flush() {
        if (count_ == 0) {
            return;
        }
        const long long pos = cursor_.fetch_add(count_, std::memory_order_relaxed);
        std::memcpy(fq_ + pos, buf_, sizeof(int) * static_cast<std::size_t>(count_));
        count_ = 0;
    }

private:
    int* fq_;
    std::atomic<long long>& cursor_;
    int count_;
    int buf_[kFlushSize];
};

// ----------------------------------------------------------------------------
// Per-call BFS state: distances, the single frontier queue and its cursors.
//
// The queue holds every vertex at most once (a vertex enters it only when its
// CAS from -1 succeeds), so capacity n is always enough.  The current frontier
// is fq[head, tail); the next one is appended behind it.
// ----------------------------------------------------------------------------
struct BfsState {
    const int      n;
    const OffsetT* offs;
    const EdgeT*   edges;

    std::unique_ptr<std::atomic<int>[]> dist_owner;
    std::unique_ptr<int[]>              fq_owner;
    std::atomic<int>* dist;
    int*              fq;

    long long head;           // current frontier = fq[head, tail)
    long long tail;
    int       level;          // BFS depth of the current frontier
    PaddedCounter next_tail;  // shared write cursor while the next frontier is built

    BfsState(const Graph& g, int source)
        : n(g.num_vertices),
          offs(&g.offsets[0]),
          edges(g.offsets[g.num_vertices] > 0 ? &g.edges[0] : nullptr),
          dist_owner(new std::atomic<int>[static_cast<std::size_t>(g.num_vertices)]),
          fq_owner(new int[static_cast<std::size_t>(g.num_vertices)]),
          dist(dist_owner.get()),
          fq(fq_owner.get()),
          head(0),
          tail(1),
          level(0) {
        std::atomic<int>* d = dist;
        const int nn = n;

        // -1 = not visited.  Parallel first touch of the array.
        #pragma omp parallel for schedule(static) if (nn >= kMinParallelInit)
        for (int v = 0; v < nn; ++v) {
            d[v].store(-1, std::memory_order_relaxed);
        }

        d[source].store(0, std::memory_order_relaxed);
        fq[0] = source;
        next_tail.value.store(tail, std::memory_order_relaxed);
    }

    // Called after a level has been expanded: the vertices appended behind the
    // old tail become the new frontier.
    void advance() {
        head = tail;
        tail = next_tail.value.load(std::memory_order_relaxed);
        ++level;
    }

    // Convert atomic distances into an ordinary vector (parallel copy).
    std::vector<int> result() const {
        std::vector<int> r(static_cast<std::size_t>(n));
        int* out = r.data();
        const std::atomic<int>* d = dist;
        const int nn = n;

        #pragma omp parallel for schedule(static) if (nn >= kMinParallelInit)
        for (int v = 0; v < nn; ++v) {
            out[v] = d[v].load(std::memory_order_relaxed);
        }
        return r;
    }
};

// ----------------------------------------------------------------------------
// Expansion kernels
// ----------------------------------------------------------------------------

// Expand all edges of one frontier vertex.
inline void expand_vertex(const OffsetT* offs, const EdgeT* edges,
                          std::atomic<int>* dist, int u, int next_level,
                          FrontierWriter& out) {
    const long long e_end = static_cast<long long>(offs[u + 1]);
    for (long long e = static_cast<long long>(offs[u]); e < e_end; ++e) {
        const int v = static_cast<int>(edges[e]);
        if (try_claim(dist[v], next_level) && offs[v + 1] > offs[v]) {
            out.push(v);
        }
    }
}

// Expand the edge positions [L, R) of the frontier's concatenated adjacency
// lists.  prefix[i] is the number of edges owned by frontier[0..i).
inline void expand_edge_range(const OffsetT* offs, const EdgeT* edges,
                              std::atomic<int>* dist, const int* frontier,
                              const long long* prefix, long long m,
                              long long L, long long R, int next_level,
                              FrontierWriter& out) {
    if (L >= R) {
        return;
    }

    // Frontier vertex that contains edge position L.
    long long i = static_cast<long long>(std::upper_bound(prefix, prefix + m + 1, L) - prefix) - 1;
    long long pos = L;

    while (pos < R) {
        // Skip zero-degree vertices and vertices that are already finished.
        while (i < m && prefix[i + 1] <= pos) {
            ++i;
        }
        if (i >= m) {
            break;
        }

        const int u = frontier[i];
        const long long seg_end = std::min(R, prefix[i + 1]);

        // Edge `pos` of the concatenated lists is edge (pos - prefix[i]) of u.
        const long long shift = static_cast<long long>(offs[u]) - prefix[i];
        for (long long e = pos + shift, e_end = seg_end + shift; e < e_end; ++e) {
            const int v = static_cast<int>(edges[e]);
            if (try_claim(dist[v], next_level) && offs[v + 1] > offs[v]) {
                out.push(v);
            }
        }

        pos = seg_end;
        ++i;
    }
}

// Single-threaded expansion of fq[head, tail); returns the new tail.
inline long long expand_serial(const OffsetT* offs, const EdgeT* edges,
                               std::atomic<int>* dist, int* fq,
                               long long head, long long tail, int next_level) {
    long long w = tail;
    for (long long i = head; i < tail; ++i) {
        const int u = fq[i];
        const long long e_end = static_cast<long long>(offs[u + 1]);
        for (long long e = static_cast<long long>(offs[u]); e < e_end; ++e) {
            const int v = static_cast<int>(edges[e]);
            if (dist[v].load(std::memory_order_relaxed) == -1) {
                dist[v].store(next_level, std::memory_order_relaxed);   // no other thread: plain store is enough
                if(offs[v + 1] > offs[v]) fq[w++] = v;
            }
        }
    }
    return w;
}

// ----------------------------------------------------------------------------
// Frontier analysis: statistics (all strategies) and the degree prefix sum
// (edge-balanced partition only).
// ----------------------------------------------------------------------------
struct FrontierStats {
    long long total_edges;   // W_k = sum of out-degrees
    long long max_degree;
    long long nonzero;       // N_k^+ = frontier vertices with degree > 0
};

// One slot per thread, padded so that no two slots share a cache line.
struct ScanSlot {
    long long sum;
    long long max_degree;
    long long nonzero;
    char pad[128 - 3 * sizeof(long long)];
};

class FrontierScratch {
public:
    explicit FrontierScratch(int max_threads)
        : slots_(static_cast<std::size_t>(std::max(1, max_threads))), capacity_(0) {}

    // Statistics only: reads the degrees, writes one slot per thread.
    /*FrontierStats stats(const OffsetT* offs, const int* frontier, long long m) {
        ScanSlot* slots = slots_.data();
        int used = 1;

        #pragma omp parallel if (m >= kMinParallelStats)
        {
            const int tid = omp_get_thread_num();
            const int P = omp_get_num_threads();
            const long long b0 = m * tid / P;
            const long long b1 = m * (tid + 1) / P;

            long long sum = 0, mx = 0, nz = 0;
            for (long long i = b0; i < b1; ++i) {
                const int u = frontier[i];
                const long long d = static_cast<long long>(offs[u + 1]) - static_cast<long long>(offs[u]);
                sum += d;
                if (d > mx) mx = d;
                if (d > 0) ++nz;
            }
            slots[tid].sum = sum;
            slots[tid].max_degree = mx;
            slots[tid].nonzero = nz;
            if (tid == 0) {
                used = P;
            }
        }   // implicit barrier: every slot is written

        FrontierStats st = {0, 0, 0};
        for (int t = 0; t < used; ++t) {
            st.total_edges += slots[t].sum;
            st.max_degree = std::max(st.max_degree, slots[t].max_degree);
            st.nonzero += slots[t].nonzero;
        }
        return st;
    }*/
    FrontierStats stats(
    const OffsetT* offs,
    const int* frontier,
    long long m
) {
    FrontierStats st = {0, 0, 0};

    // Small frontier: avoid OpenMP overhead completely.
    if (m < kMinParallelStats) {
        for (long long i = 0; i < m; ++i) {
            const int u = frontier[i];

            const long long d =
                static_cast<long long>(offs[u + 1]) -
                static_cast<long long>(offs[u]);

            st.total_edges += d;
            st.max_degree = std::max(st.max_degree, d);

            if (d > 0) {
                ++st.nonzero;
            }
        }

        return st;
    }

    // Large frontier: parallel statistics.
    ScanSlot* slots = slots_.data();

    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int P = omp_get_num_threads();

        const long long b0 = m * tid / P;
        const long long b1 = m * (tid + 1) / P;

        long long sum = 0;
        long long mx = 0;
        long long nz = 0;

        for (long long i = b0; i < b1; ++i) {
            const int u = frontier[i];

            const long long d =
                static_cast<long long>(offs[u + 1]) -
                static_cast<long long>(offs[u]);

            sum += d;
            mx = std::max(mx, d);

            if (d > 0) {
                ++nz;
            }
        }

        slots[tid].sum = sum;
        slots[tid].max_degree = mx;
        slots[tid].nonzero = nz;
    }

    // The parallel region has an implicit barrier.
    const int used = omp_get_max_threads();

    for (int t = 0; t < used; ++t) {
        st.total_edges += slots[t].sum;
        st.max_degree = std::max(st.max_degree, slots[t].max_degree);
        st.nonzero += slots[t].nonzero;
    }

    return st;
}

    // prefix[0] = 0, prefix[i + 1] = prefix[i] + degree(frontier[i]); returns
    // the total number of edges.  Parallel two-pass block scan.  The array is
    // allocated on first use, i.e. only if an edge-balanced level occurs.
    long long build_prefix(const OffsetT* offs, const int* frontier, long long m) {
        if (m + 1 > capacity_) {                       // grow only; contents are rebuilt every level
            capacity_ = std::max(m + 1, capacity_ * 2);
            prefix_.reset(new long long[static_cast<std::size_t>(capacity_)]);
        }
        long long* prefix = prefix_.get();
        ScanSlot* slots = slots_.data();
        prefix[0] = 0;

        #pragma omp parallel if (m >= kMinParallelScan)
        {
            const int tid = omp_get_thread_num();
            const int P = omp_get_num_threads();
            const long long b0 = m * tid / P;
            const long long b1 = m * (tid + 1) / P;

            // Pass 1: local inclusive scan of this thread's block.
            long long run = 0;
            for (long long i = b0; i < b1; ++i) {
                const int u = frontier[i];
                run += static_cast<long long>(offs[u + 1]) - static_cast<long long>(offs[u]);
                prefix[i + 1] = run;
            }
            slots[tid].sum = run;

            #pragma omp barrier

            // Pass 2: add the total of all preceding blocks.
            long long base = 0;
            for (int t = 0; t < tid; ++t) {
                base += slots[t].sum;
            }
            if (base != 0) {
                for (long long i = b0; i < b1; ++i) {
                    prefix[i + 1] += base;
                }
            }
        }   // implicit barrier: prefix[] is complete and visible to everyone
        return prefix[m];
    }

    const long long* prefix() const { return prefix_.get(); }

private:
    std::vector<ScanSlot> slots_;
    std::unique_ptr<long long[]> prefix_;
    long long capacity_;
};

// ----------------------------------------------------------------------------
// Adaptive policy: which strategy expands this level?
// ----------------------------------------------------------------------------
enum class Strategy { kSerial, kStatic, kGuided, kEdgeBalanced };

inline Strategy choose_strategy(long long frontier_size, long long total_edges,
                                long long max_degree, double avg_degree, double skew,
                                int threads) {
    if (frontier_size < kSerialMaxFrontier || total_edges < kSerialMaxEdges) {
        return Strategy::kSerial;           // too little work to pay for a team
    }
    /*if (total_edges >= kEdgeBalancedMinEdges && skew >= kEdgeBalancedSkew && avg_degree >= kEdgeBalancedMinAvgDegree) {
        return Strategy::kEdgeBalanced;     // large degree imbalance
    }*/
    if (total_edges >= kEdgeBalancedMinEdges && static_cast<double>(max_degree * threads) / static_cast<double>(total_edges) > kEdgeBalancedDominantRatio) {
        return Strategy::kEdgeBalanced;     // one vertex is bigger than a thread's fair share
    }
    if (avg_degree <= kStaticMaxAvgDegree && skew <= kStaticMaxSkew) {
        return Strategy::kStatic;           // low-degree, uniform work
    }
    return Strategy::kGuided;               // general irregular work
}

#ifdef BFS_ADAPTIVE_TRACE
inline const char* strategy_name(Strategy s) {
    switch (s) {
        case Strategy::kSerial:       return "serial";
        case Strategy::kStatic:       return "static";
        case Strategy::kGuided:       return "guided";
        case Strategy::kEdgeBalanced: return "edge-balanced";
    }
    return "?";
}
#endif

}  // namespace

// ============================================================================
// Adaptive: per level, measure the frontier and pick one of
//   serial / static / guided / edge-balanced   (policy: choose_strategy()).
// The edge prefix array is built only when the edge-balanced strategy is chosen.
// ============================================================================
std::vector<int> bfs_adaptive(const Graph& g, int source) {
    if (source < 0 || source >= g.num_vertices) {
        throw std::runtime_error("Invalid BFS source");
    }

    omp_set_dynamic(0);

    BfsState s(g, source);
    const int threads = omp_get_max_threads();
    FrontierScratch scratch(threads);

    const OffsetT* const offs = s.offs;
    const EdgeT* const edges = s.edges;
    std::atomic<int>* const dist = s.dist;
    int* const fq = s.fq;

    while (s.head < s.tail) {
        const long long m = s.tail - s.head;      // frontier_size
        const long long base = s.head;

        // Step 1: frontier statistics (no prefix array yet).
        const FrontierStats st = scratch.stats(offs, fq + base, m);
        const long long total_edges = st.total_edges;

        // No outgoing edges remain.
        if (total_edges == 0) {
            break;
        }

        // Step 2: workload characteristics.
        const double avg_degree =
            static_cast<double>(total_edges) / static_cast<double>(st.nonzero);
        const double skew = static_cast<double>(st.max_degree) / avg_degree;

        // Step 3: select the strategy.
        const Strategy strategy =
            choose_strategy(m, total_edges, st.max_degree, avg_degree, skew, threads);

#ifdef BFS_ADAPTIVE_TRACE
        std::fprintf(stderr,
                     "[adaptive] level=%d frontier=%lld edges=%lld avg_degree=%.2f "
                     "max_degree=%lld dominant=%.2f -> %s\n",
                     s.level, m, total_edges, avg_degree, st.max_degree, static_cast<double>(st.max_degree * threads) / static_cast<double>(total_edges),
                     strategy_name(strategy));
#endif

        const int next_level = s.level + 1;
        s.next_tail.value.store(s.tail, std::memory_order_relaxed);
        std::atomic<long long>& cursor = s.next_tail.value;

        switch (strategy) {
        case Strategy::kSerial: {
            // Small level: not worth waking the team.
            const long long new_tail = expand_serial(offs, edges, dist, fq, base, s.tail, next_level);
            s.next_tail.value.store(new_tail, std::memory_order_relaxed);
            break;
        }
        case Strategy::kEdgeBalanced: {
            // Skewed level: equal share of the *edges* for every thread.
            // The prefix array is built only here.
            scratch.build_prefix(offs, fq + base, m);
            const long long* const prefix = scratch.prefix();

            #pragma omp parallel
            {
                const int tid = omp_get_thread_num();
                const int P = omp_get_num_threads();
                const long long L = total_edges * tid / P;
                const long long R = total_edges * (tid + 1) / P;

                FrontierWriter out(fq, cursor);
                expand_edge_range(offs, edges, dist, fq + base, prefix, m, L, R, next_level, out);
                out.flush();
            }
            break;
        }
        case Strategy::kStatic: {
            // Low-degree, uniform level: static distribution of frontier
            // vertices (same policy as bfs_static: schedule(static, 1)).
            #pragma omp parallel
            {
                FrontierWriter out(fq, cursor);

                #pragma omp for schedule(static, 1) nowait
                for (long long i = 0; i < m; ++i) {
                    expand_vertex(offs, edges, dist, fq[base + i], next_level, out);
                }
                out.flush();
            }
            break;
        }
        case Strategy::kGuided: {
            // General irregular level: dynamic (guided) distribution of vertices.
            #pragma omp parallel
            {
                FrontierWriter out(fq, cursor);

                #pragma omp for schedule(guided) nowait
                for (long long i = 0; i < m; ++i) {
                    expand_vertex(offs, edges, dist, fq[base + i], next_level, out);
                }
                out.flush();
            }
            break;
        }
        }

        s.advance();
    }

    return s.result();
}

// ============================================================================
// Edge-balanced: every thread processes an equal contiguous slice of the
// frontier's edges.
// ============================================================================
std::vector<int> bfs_edge_balanced(const Graph& g, int source) {
    if (source < 0 || source >= g.num_vertices) {
        throw std::runtime_error("Invalid BFS source");
    }

    omp_set_dynamic(0);

    BfsState s(g, source);
    FrontierScratch scratch(omp_get_max_threads());

    const OffsetT* const offs = s.offs;
    const EdgeT* const edges = s.edges;
    std::atomic<int>* const dist = s.dist;
    int* const fq = s.fq;

    while (s.head < s.tail) {
        const long long m = s.tail - s.head;
        const long long base = s.head;

        // Step A: prefix sum of frontier degrees (parallel).
        const long long total_edges = scratch.build_prefix(offs, fq + base, m);

        // No outgoing edges remain.
        if (total_edges == 0) {
            break;
        }

        const int next_level = s.level + 1;
        s.next_tail.value.store(s.tail, std::memory_order_relaxed);
        std::atomic<long long>& cursor = s.next_tail.value;
        const long long* const prefix = scratch.prefix();

        // Step B/C: divide the edge positions among threads and expand them.
        #pragma omp parallel if (total_edges >= kMinParallelEdges)
        {
            const int tid = omp_get_thread_num();
            const int P = omp_get_num_threads();
            const long long L = total_edges * tid / P;
            const long long R = total_edges * (tid + 1) / P;

            FrontierWriter out(fq, cursor);
            expand_edge_range(offs, edges, dist, fq + base, prefix, m, L, R, next_level, out);
            out.flush();
        }

        // Step D (merge) is no longer needed: the threads wrote straight into fq.
        s.advance();
    }

    return s.result();
}

// ============================================================================
// Shared implementation of the static and guided versions.
// ============================================================================
static std::vector<int> bfs_parallel_impl(
    const Graph& g,
    int source,
    omp_sched_t schedule_kind
) {
    if (source < 0 || source >= g.num_vertices) {
        throw std::runtime_error("Invalid BFS source");
    }

    // Select the OpenMP scheduling policy.
    omp_set_dynamic(0);
    omp_set_schedule(schedule_kind, 1);

    BfsState s(g, source);

    const OffsetT* const offs = s.offs;
    const EdgeT* const edges = s.edges;
    std::atomic<int>* const dist = s.dist;
    int* const fq = s.fq;

    // Process one BFS level at a time.
    while (s.head < s.tail) {
        const long long m = s.tail - s.head;
        const long long base = s.head;
        const int next_level = s.level + 1;

        s.next_tail.value.store(s.tail, std::memory_order_relaxed);
        std::atomic<long long>& cursor = s.next_tail.value;

        #pragma omp parallel if (m >= kMinParallelVertices)
        {
            FrontierWriter out(fq, cursor);

            // Distribute frontier vertices among threads.
            #pragma omp for schedule(runtime) nowait
            for (long long i = 0; i < m; ++i) {
                expand_vertex(offs, edges, dist, fq[base + i], next_level, out);
            }
            out.flush();
        }

        s.advance();
    }

    return s.result();
}

// Static scheduling
std::vector<int> bfs_static(
    const Graph& g,
    int source
) {
    return bfs_parallel_impl(
        g,
        source,
        omp_sched_static
    );
}

// Guided scheduling
std::vector<int> bfs_guided(
    const Graph& g,
    int source
) {
    return bfs_parallel_impl(
        g,
        source,
        omp_sched_guided
    );
}
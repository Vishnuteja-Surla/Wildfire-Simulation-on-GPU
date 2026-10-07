// Your solution. This is the only file you submit.
// It is compiled together with the provided harness.cu:
//     nvcc -arch=sm_70 harness.cu wildfire.cu -o main
// See wildfire.h for the definitions you can use and the full contract of
// run_simulation().
#include "wildfire.h"

#define BLOCK_SIZE 256 // you can change it.

// Fire stations are marked with this extra state on the device. It is never
// equal to UNBURNT, so stations can never ignite, and it is mapped back to
// UNBURNT before the state grid is copied out.
#define STATION 4

// 2D block shape of the full-grid kernel: one warp covers 32 columns of a row
#define TILE_X 32
#define TILE_Y 8

// How each fire step is computed. 0 = automatic (worklist while fewer than
// WORKLIST_MAX_FRACTION * N^2 cells are burning, full grid otherwise).
// 1 = worklist only, 2 = full grid only, 3 = alternate every step; 1-3 are
// for testing, e.g. nvcc -DWF_FIRE_MODE=3 ...
#ifndef WF_FIRE_MODE
#define WF_FIRE_MODE 0
#endif
#ifndef WORKLIST_MAX_FRACTION
// Measured (tools/bench, N = 2048 and 4096): a worklist step costs as much
// as a full-grid step at ~3% of cells burning when the burning cells are
// scattered and ~5-6% when they form one solid fire, the same fraction for
// both N. 4% keeps the loss on either side within ~1.3x.
#define WORKLIST_MAX_FRACTION 0.04
#endif

// How crews choose their burning target. 0 = automatic (one thread per crew
// scanning the burning list while fewer than CREW_SPLIT_MIN_BURNING cells
// burn, the split search otherwise). 1 = thread per crew only, 2 = split
// search only; 1-2 are for testing.
#ifndef WF_CREW_MODE
#define WF_CREW_MODE 0
#endif
#ifndef CREW_SPLIT_MIN_BURNING
// Measured (tools/bench, N = 4096): the split search overtakes one thread
// per crew at 1000-2000 burning cells for every C from 1 to 1024.
#define CREW_SPLIT_MIN_BURNING 2048
#endif
// burning-list entries scanned by each thread of the split search
#define SPLIT_ITEMS 4
#define NO_TARGET (~0ull)

// ============================================================================
// DEVICE HELPERS
// ============================================================================

// Burning-list entries and crew targets are stored as (row << 16) | col.
__host__ __device__ __forceinline__ uint32_t pack_cell(int r, int c)
{
    return ((uint32_t)r << 16) | (uint32_t)c;
}

__device__ __forceinline__ int steps_to(int r1, int c1, int r2, int c2, int R)
{
    int d = max(abs(r1 - r2), abs(c1 - c2));
    return (d + R - 1) / R;
}

// one walking step from cur towards goal: at most R along the axis
__device__ __forceinline__ int walk(int cur, int goal, int R)
{
    return cur + min(R, max(-R, goal - cur));
}

__device__ __forceinline__ int lane_id()
{
    int lane;
    asm("mov.u32 %0, %%laneid;" : "=r"(lane));
    return lane;
}

// Appends val to list for every lane with pred set, using one atomicAdd per
// warp to reserve the slots. All 32 lanes of the warp must call it.
__device__ __forceinline__ void warp_append(uint32_t *list, int *count, bool pred, uint32_t val)
{
    unsigned mask = __ballot_sync(0xffffffffu, pred);
    if (mask == 0) return;
    int lane = lane_id();
    int leader = __ffs(mask) - 1;
    int base = 0;
    if (lane == leader) base = atomicAdd(count, __popc(mask));
    base = __shfl_sync(0xffffffffu, base, leader);
    if (pred) list[base + __popc(mask & ((1u << lane) - 1))] = val;
}

// The heat one burning source gives (Algorithm 1, lines 6-17) depends only on
// its wind class (by its offset from the target) and its slope class (by
// the elevation difference), so the nine possible values of floor(a / b)
// are computed once on the host and looked up, with no division per source.
#define WIND_DOWN 0  // the target is straight downwind of the source: a *= W
#define WIND_NONE 1
#define WIND_UP 2    // straight upwind: b *= W
struct HeatTable {
    int heat[3][3];          // [wind class][slope class] -> floor(a / b)
    signed char wind[5][5];  // [dy + 2][dx + 2] of the source relative to the target -> wind class
    int D;
};
// in constant memory: a kernel parameter indexed with run-time indices would
// be copied to every thread's local memory (72-byte stack frame, 4-12x slower)
__constant__ HeatTable c_heat;

static HeatTable make_heat_table(const Params &p)
{
    HeatTable t;
    for (int w = 0; w < 3; w++)
        for (int sl = 0; sl < 3; sl++) {
            // slope class 0: the target is higher by more than D (a *= S), 2: lower (b *= S)
            int a = p.H * (w == WIND_DOWN ? p.W : 1) * (sl == 0 ? p.S : 1);
            int b = (w == WIND_UP ? p.W : 1) * (sl == 2 ? p.S : 1);
            t.heat[w][sl] = a / b;
        }
    for (int dy = -2; dy <= 2; dy++)
        for (int dx = -2; dx <= 2; dx++) {
            int orr = -dy, oc = -dx;  // offset from the source to the target
            int w = WIND_NONE;
            if ((orr == p.dr && oc == p.dc) || (orr == 2 * p.dr && oc == 2 * p.dc))
                w = WIND_DOWN;
            else if ((orr == -p.dr && oc == -p.dc) || (orr == -2 * p.dr && oc == -2 * p.dc))
                w = WIND_UP;
            t.wind[dy + 2][dx + 2] = (signed char)w;
        }
    t.D = p.D;
    return t;
}

// heat from one burning source at offset (dy, dx) from the target;
// delta = elevation(target) - elevation(source). The offset (and so the
// wind class) is the same across a warp in the callers' loops, and the
// slope class is chosen by comparisons, so the constant reads stay uniform.
__device__ __forceinline__ int source_heat(int dy, int dx, int delta)
{
    const int *h = c_heat.heat[c_heat.wind[dy + 2][dx + 2]];
    return delta > c_heat.D ? h[0] : (delta < -c_heat.D ? h[2] : h[1]);
}

// Total heat received by cell (r, c) from the burning cells of state
// (Algorithm 1).
__device__ int cell_heat(const Params &p, const uint8_t *state, const uint8_t *elev, int r, int c)
{
    const int N = p.N;
    const int et = elev[r * N + c];
    int heat = 0;
    for (int rs = max(r - 2, 0); rs <= min(r + 2, N - 1); rs++)
        for (int cs = max(c - 2, 0); cs <= min(c + 2, N - 1); cs++)
            if (state[rs * N + cs] == BURNING)  // also skips (r, c) itself
                heat += source_heat(rs - r, cs - c, et - (int)elev[rs * N + cs]);
    return heat;
}

// ============================================================================
// CUDA KERNELS
// ============================================================================

// Sets the initial fires and builds the first burning list.
__global__ void init_fires(int N, int F, const int *fires, uint8_t *state, uint32_t *list)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= F) return;
    int r = fires[2 * i], c = fires[2 * i + 1];
    state[r * N + c] = BURNING;
    list[i] = pack_cell(r, c);
}

// Sets (to = STATION) or clears (to = UNBURNT) the station marks.
__global__ void mark_stations(int N, int K, const int *stations, uint8_t *state, uint8_t to)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= K) return;
    state[stations[2 * i] * N + stations[2 * i + 1]] = to;
}

// Crew targets are compared as (steps << 32) | (row << 16) | col: the
// smallest key is the closest target, with ties broken by the lowest row and
// then the lowest column.
__device__ __forceinline__ unsigned long long target_key(int r, int c, uint32_t cell, int R)
{
    return ((unsigned long long)steps_to(r, c, cell >> 16, cell & 0xffff, R) << 32) | cell;
}

__device__ unsigned long long closest_station(int r, int c, int K, const int *stations, int R)
{
    unsigned long long best = NO_TARGET;
    for (int j = 0; j < K; j++) {
        unsigned long long key = target_key(r, c, pack_cell(stations[2 * j], stations[2 * j + 1]), R);
        if (key < best) best = key;
    }
    return best;
}

// The rest of a crew's step once its target is known (Algorithm 2, lines
// 6-12): walk towards the target, then put out a fire or refill. Put-out
// cells are recorded in wet and turned WET by the fire kernels.
__device__ void crew_act(const Params &p, int *crew, unsigned long long target,
                         const uint8_t *state, uint8_t *wet)
{
    int r = crew[0], c = crew[1], w = crew[2];
    if (target != NO_TARGET) {
        r = walk(r, (int)((target >> 16) & 0xffff), p.R);
        c = walk(c, (int)(target & 0xffff), p.R);
    }
    int i = r * p.N + c;
    uint8_t s = state[i];
    if (s == BURNING && w > 0) {
        wet[i] = 1;  // several crews may write here; each still pays
        w--;
    }
    if (s == STATION) w = p.X;
    crew[0] = r;
    crew[1] = c;
    crew[2] = w;
}

// One step of every crew (Algorithm 2), one thread per crew scanning the
// whole burning list. Reads only the grid at the start of the step.
__global__ void crew_step(Params p, int C, int *crews, const uint8_t *state, uint8_t *wet,
                          const uint32_t *list, const int *count, int K, const int *stations)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= C) return;
    int r = crews[3 * k], c = crews[3 * k + 1], w = crews[3 * k + 2];
    unsigned long long best = NO_TARGET;
    if (w > 0) {
        int n = *count;
        for (int j = 0; j < n; j++) {
            unsigned long long key = target_key(r, c, list[j], p.R);
            if (key < best) best = key;
        }
    } else {
        best = closest_station(r, c, K, stations, p.R);
    }
    crew_act(p, crews + 3 * k, best, state, wet);
}

// Split search for the closest burning cell: block (x, y) scans chunk x of
// the burning list for crew y and folds its minimum key into best[y]. Crews
// without water target a station instead and are left to crew_finish.
__global__ void crew_search_split(int R, int nL, const uint32_t *list, const int *crews,
                                  unsigned long long *best)
{
    const int k = blockIdx.y;
    if (crews[3 * k + 2] == 0) return;  // uniform across the block
    const int r = crews[3 * k], c = crews[3 * k + 1];

    unsigned long long mine = NO_TARGET;
    const int chunk = blockIdx.x * blockDim.x * SPLIT_ITEMS;
#pragma unroll
    for (int j = 0; j < SPLIT_ITEMS; j++) {
        int i = chunk + j * blockDim.x + threadIdx.x;  // coalesced
        if (i < nL) {
            unsigned long long key = target_key(r, c, list[i], R);
            if (key < mine) mine = key;
        }
    }
    // warp minimum, then the block minimum through shared memory
    for (int off = 16; off > 0; off >>= 1)
        mine = min(mine, __shfl_down_sync(0xffffffffu, mine, off));
    __shared__ unsigned long long warp_min[BLOCK_SIZE / 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) warp_min[warp] = mine;
    __syncthreads();
    if (warp == 0) {
        mine = lane < BLOCK_SIZE / 32 ? warp_min[lane] : NO_TARGET;
        for (int off = 16; off > 0; off >>= 1)
            mine = min(mine, __shfl_down_sync(0xffffffffu, mine, off));
        if (lane == 0 && mine != NO_TARGET) atomicMin(best + k, mine);
    }
}

// Completes the crews' step after crew_search_split.
__global__ void crew_finish(Params p, int C, int *crews, const unsigned long long *best,
                            const uint8_t *state, uint8_t *wet, int K, const int *stations)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= C) return;
    unsigned long long target = crews[3 * k + 2] > 0
        ? best[k]
        : closest_station(crews[3 * k], crews[3 * k + 1], K, stations, p.R);
    crew_act(p, crews + 3 * k, target, state, wet);
}

// One fire step over the whole grid: reads cur (the grid at the start of the
// step), writes nxt, updates the fuel of burning cells in place, and appends
// every cell burning at the end of the step to next_list. Each 32x8 block
// first loads its tile of cur plus a 2-cell halo into shared memory. A block
// with no burning cell in the tile or halo only copies its states (no cell
// there can change); one that also has unburnt cells of its own loads the
// elevation tile too, so their heat is computed from shared memory.
__global__ void fire_step_full(Params p, const uint8_t *cur, uint8_t *nxt, uint8_t *fuel,
                                const uint8_t *elev, uint8_t *wet, uint32_t *next_list, int *next_count)
{
    __shared__ uint8_t tile[TILE_Y + 4][TILE_X + 4];
    __shared__ uint8_t etile[TILE_Y + 4][TILE_X + 4];
    const int N = p.N;
    const int r0 = blockIdx.y * TILE_Y, c0 = blockIdx.x * TILE_X;
    const int tid = threadIdx.y * TILE_X + threadIdx.x;
    bool any_burning = false, any_unburnt = false;
    for (int k = tid; k < (TILE_Y + 4) * (TILE_X + 4); k += TILE_X * TILE_Y) {
        int ty = k / (TILE_X + 4), tx = k % (TILE_X + 4);
        int gr = r0 + ty - 2, gc = c0 + tx - 2;
        uint8_t s = (gr >= 0 && gr < N && gc >= 0 && gc < N) ? cur[gr * N + gc] : UNBURNT;  // off-grid never burns
        tile[ty][tx] = s;
        any_burning |= (s == BURNING);
        any_unburnt |= (s == UNBURNT && ty >= 2 && ty < TILE_Y + 2 && tx >= 2 && tx < TILE_X + 2 &&
                        gr < N && gc < N);  // an unburnt cell of this block's own (not halo)
    }
    any_burning = __syncthreads_or(any_burning);
    any_unburnt = __syncthreads_or(any_unburnt);
    if (any_burning && any_unburnt) {  // uniform across the block
        for (int k = tid; k < (TILE_Y + 4) * (TILE_X + 4); k += TILE_X * TILE_Y) {
            int ty = k / (TILE_X + 4), tx = k % (TILE_X + 4);
            int gr = r0 + ty - 2, gc = c0 + tx - 2;
            etile[ty][tx] = (gr >= 0 && gr < N && gc >= 0 && gc < N) ? elev[gr * N + gc] : 0;
        }
        __syncthreads();
    }

    const int r = r0 + threadIdx.y, c = c0 + threadIdx.x;
    bool burns_next = false;
    if (r < N && c < N) {
        int i = r * N + c;
        uint8_t s = tile[threadIdx.y + 2][threadIdx.x + 2], ns = s;
        if (any_burning) {
            if (s == BURNING) {
                uint8_t f = fuel[i] - 1;
                fuel[i] = f;
                if (wet[i]) {  // put out by a crew: wet wins over burnt
                    ns = WET;
                    wet[i] = 0;
                } else if (f == 0) {
                    ns = BURNT;
                } else {
                    burns_next = true;
                }
            } else if (s == UNBURNT && fuel[i] > 0) {
                // Algorithm 1 over the shared tile
                const int et = etile[threadIdx.y + 2][threadIdx.x + 2];
                int heat = 0;
                for (int dy = -2; dy <= 2; dy++)
                    for (int dx = -2; dx <= 2; dx++)
                        if (tile[threadIdx.y + 2 + dy][threadIdx.x + 2 + dx] == BURNING)
                            heat += source_heat(dy, dx, et - (int)etile[threadIdx.y + 2 + dy][threadIdx.x + 2 + dx]);
                if (heat >= p.I) {
                    ns = BURNING;
                    burns_next = true;
                }
            }
        }
        nxt[i] = ns;
    }
    warp_append(next_list, next_count, burns_next, pack_cell(r, c));
}

// Worklist fire step, part 1 of 2 (reads the grid only). One thread per
// (burning cell, neighbour) pair: 24 threads per burning cell keep enough
// claims and heat computations in flight to hide their latency, which one
// thread looping over all 24 neighbours cannot (up to 10x slower on
// scattered fires). Each candidate cell is claimed by the first thread to
// reach it in this step (stamp == tag); that thread computes the candidate's
// full heat and appends it to next_list if it ignites. Ignited cells only
// become BURNING in part 2, so every heat computation sees the grid at the
// start of the step.
__global__ void worklist_ignite(Params p, int nL, const uint32_t *list, const uint8_t *state,
                                      const uint8_t *fuel, const uint8_t *elev, unsigned *stamp, unsigned tag,
                                      uint32_t *next_list, int *next_count)
{
    const int N = p.N;
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int i = (int)(t / 24);
    int nr = 0, nc = 0;
    bool ignites = false;
    if (i < nL) {
        int o = (int)(t % 24);
        o += (o >= 12);  // the 25 cells of the 5x5 square minus the centre (index 12)
        uint32_t e = list[i];
        nr = (int)(e >> 16) + o / 5 - 2;
        nc = (int)(e & 0xffff) + o % 5 - 2;
        if (nr >= 0 && nr < N && nc >= 0 && nc < N) {
            int n = nr * N + nc;
            if (state[n] == UNBURNT && fuel[n] > 0 && atomicExch(&stamp[n], tag) != tag)
                ignites = cell_heat(p, state, elev, nr, nc) >= p.I;
        }
    }
    warp_append(next_list, next_count, ignites, pack_cell(nr, nc));
}

// Worklist fire step, part 2 of 2 (updates the grid in place). On entry
// next_list[0, *n_ign) holds the cells ignited in part 1: they become
// BURNING. Every cell of list (burning at the start of the step) loses 1
// fuel and becomes WET (if put out), BURNT (fuel 0) or stays burning, in
// which case it is appended to next_list after the ignited cells.
__global__ void worklist_apply(int N, int nL, const uint32_t *list, const int *n_ign,
                               uint8_t *state, uint8_t *fuel, uint8_t *wet,
                               uint32_t *next_list, int *next_count)
{
    const int nI = *n_ign;
    const int total = max(nL, nI);
    // grid-stride loop with a block-uniform bound, so all lanes of a warp
    // run the same iterations and reach warp_append together
    for (int base = blockIdx.x * blockDim.x; base < total; base += gridDim.x * blockDim.x) {
        int i = base + threadIdx.x;
        bool survives = false;
        uint32_t e = 0;
        if (i < nL) {
            e = list[i];
            int idx = (int)(e >> 16) * N + (int)(e & 0xffff);
            uint8_t f = fuel[idx] - 1;
            fuel[idx] = f;
            if (wet[idx]) {  // put out by a crew: wet wins over burnt
                state[idx] = WET;
                wet[idx] = 0;
            } else if (f == 0) {
                state[idx] = BURNT;
            } else {
                survives = true;
            }
        }
        if (i < nI) {
            uint32_t g = next_list[i];
            state[(int)(g >> 16) * N + (int)(g & 0xffff)] = BURNING;
        }
        warp_append(next_list, next_count, survives, e);
    }
}

// ============================================================================
// SIMULATION DRIVER
// ============================================================================

static inline int blocks_for(long long n) { return (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE); }

void run_simulation(Params p, uint8_t *state, uint8_t *fuel, const uint8_t *elev,
                    int F, const int *fires, int K, const int *stations,
                    int C, int *crews)
{
    const int N = p.N;
    const size_t cells = (size_t)N * N;

    uint8_t *d_state[2], *d_fuel, *d_elev, *d_wet;
    uint32_t *d_list[2];
    int *d_count;  // d_count[b] = length of d_list[b]; d_count[2] = ignitions in a worklist step
    int *d_stations = nullptr, *d_crews = nullptr;

    cudaMalloc(&d_state[0], cells);
    cudaMalloc(&d_state[1], cells);
    cudaMalloc(&d_fuel, cells);
    cudaMalloc(&d_elev, cells);
    cudaMalloc(&d_wet, cells);
    cudaMalloc(&d_list[0], cells * sizeof(uint32_t));
    cudaMalloc(&d_list[1], cells * sizeof(uint32_t));
    cudaMalloc(&d_count, 3 * sizeof(int));

    cudaMemcpy(d_fuel, fuel, cells, cudaMemcpyHostToDevice);
    cudaMemcpy(d_elev, elev, cells, cudaMemcpyHostToDevice);
    cudaMemset(d_state[0], UNBURNT, cells);
    cudaMemset(d_wet, 0, cells);
    cudaMemcpy(d_count, &F, sizeof(int), cudaMemcpyHostToDevice);

    if (F > 0) {
        int *d_fires;
        cudaMalloc(&d_fires, (size_t)F * 2 * sizeof(int));
        cudaMemcpy(d_fires, fires, (size_t)F * 2 * sizeof(int), cudaMemcpyHostToDevice);
        init_fires<<<blocks_for(F), BLOCK_SIZE>>>(N, F, d_fires, d_state[0], d_list[0]);
        cudaFree(d_fires);
    }
    if (K > 0) {
        cudaMalloc(&d_stations, (size_t)K * 2 * sizeof(int));
        cudaMemcpy(d_stations, stations, (size_t)K * 2 * sizeof(int), cudaMemcpyHostToDevice);
        mark_stations<<<blocks_for(K), BLOCK_SIZE>>>(N, K, d_stations, d_state[0], STATION);
    }
    unsigned long long *d_best = nullptr;  // per-crew target key of the split search
    if (C > 0) {
        cudaMalloc(&d_crews, (size_t)C * 3 * sizeof(int));
        cudaMemcpy(d_crews, crews, (size_t)C * 3 * sizeof(int), cudaMemcpyHostToDevice);
        cudaMalloc(&d_best, (size_t)C * sizeof(unsigned long long));
    }

    // ignition-candidate claims of the worklist mode; a claim is valid only
    // in the step whose tag it holds, so the array is never cleared again
    unsigned *d_stamp = nullptr;
    if (WF_FIRE_MODE != 2) {
        cudaMalloc(&d_stamp, cells * sizeof(unsigned));
        cudaMemset(d_stamp, 0, cells * sizeof(unsigned));
    }

    const HeatTable ht = make_heat_table(p);
    cudaMemcpyToSymbol(c_heat, &ht, sizeof(ht));
    const dim3 tile(TILE_X, TILE_Y);
    const dim3 grid((N + TILE_X - 1) / TILE_X, (N + TILE_Y - 1) / TILE_Y);
    int sc = 0;   // d_state[sc] is the current grid (the worklist mode updates it in place)
    int lc = 0;   // d_list[lc] holds the nL cells burning in the current grid
    int nL = F;
    for (int step = 0; step < p.T; step++) {
        if (nL == 0) {
            // nothing burns, so the grid can never change again: only crews move
            if (C == 0) break;
            crew_step<<<blocks_for(C), BLOCK_SIZE>>>(p, C, d_crews, d_state[sc], d_wet,
                                                     d_list[lc], d_count + lc, K, d_stations);
            continue;
        }
        const int ln = lc ^ 1;
        // crews first: they read the grid before the fire kernels change it
        if (C > 0) {
            bool split;
            if (WF_CREW_MODE == 1) split = false;
            else if (WF_CREW_MODE == 2) split = true;
            else split = nL >= CREW_SPLIT_MIN_BURNING;

            if (split) {
                cudaMemsetAsync(d_best, 0xff, (size_t)C * sizeof(unsigned long long));  // NO_TARGET
                const dim3 search_grid((nL + BLOCK_SIZE * SPLIT_ITEMS - 1) / (BLOCK_SIZE * SPLIT_ITEMS), C);
                crew_search_split<<<search_grid, BLOCK_SIZE>>>(p.R, nL, d_list[lc], d_crews, d_best);
                crew_finish<<<blocks_for(C), BLOCK_SIZE>>>(p, C, d_crews, d_best, d_state[sc], d_wet,
                                                           K, d_stations);
            } else {
                crew_step<<<blocks_for(C), BLOCK_SIZE>>>(p, C, d_crews, d_state[sc], d_wet,
                                                         d_list[lc], d_count + lc, K, d_stations);
            }
        }
        cudaMemsetAsync(d_count + ln, 0, sizeof(int));

        bool use_worklist;
        if (WF_FIRE_MODE == 1) use_worklist = true;
        else if (WF_FIRE_MODE == 2) use_worklist = false;
        else if (WF_FIRE_MODE == 3) use_worklist = (step % 2 == 0);
        else use_worklist = (double)nL < WORKLIST_MAX_FRACTION * (double)cells;

        if (use_worklist) {
            worklist_ignite<<<blocks_for(24LL * nL), BLOCK_SIZE>>>(p, nL, d_list[lc], d_state[sc], d_fuel, d_elev,
                                                                   d_stamp, (unsigned)step + 1, d_list[ln], d_count + ln);
            // the cells appended so far are the ignitions; keep their count
            cudaMemcpyAsync(d_count + 2, d_count + ln, sizeof(int), cudaMemcpyDeviceToDevice);
            worklist_apply<<<blocks_for(nL), BLOCK_SIZE>>>(N, nL, d_list[lc], d_count + 2, d_state[sc], d_fuel,
                                                           d_wet, d_list[ln], d_count + ln);
        } else {
            fire_step_full<<<grid, tile>>>(p, d_state[sc], d_state[sc ^ 1], d_fuel, d_elev, d_wet,
                                           d_list[ln], d_count + ln);
            sc ^= 1;
        }
        lc = ln;
        cudaMemcpy(&nL, d_count + lc, sizeof(int), cudaMemcpyDeviceToHost);
    }

    if (K > 0)
        mark_stations<<<blocks_for(K), BLOCK_SIZE>>>(N, K, d_stations, d_state[sc], UNBURNT);
    cudaMemcpy(state, d_state[sc], cells, cudaMemcpyDeviceToHost);
    cudaMemcpy(fuel, d_fuel, cells, cudaMemcpyDeviceToHost);
    if (C > 0) cudaMemcpy(crews, d_crews, (size_t)C * 3 * sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(d_state[0]);
    cudaFree(d_state[1]);
    cudaFree(d_fuel);
    cudaFree(d_elev);
    cudaFree(d_wet);
    cudaFree(d_list[0]);
    cudaFree(d_list[1]);
    cudaFree(d_count);
    cudaFree(d_stamp);
    cudaFree(d_best);
    cudaFree(d_stations);
    cudaFree(d_crews);
}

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

// Total heat received by cell (r, c) from the burning cells of state
// (Algorithm 1). The integer division is done per source, before summing.
__device__ int cell_heat(const Params &p, const uint8_t *state, const uint8_t *elev, int r, int c)
{
    const int N = p.N;
    const int et = elev[r * N + c];
    int heat = 0;
    for (int rs = max(r - 2, 0); rs <= min(r + 2, N - 1); rs++) {
        for (int cs = max(c - 2, 0); cs <= min(c + 2, N - 1); cs++) {
            if (state[rs * N + cs] != BURNING) continue;  // also skips (r, c) itself
            int a = p.H, b = 1;
            int orr = r - rs, oc = c - cs;
            if ((orr == p.dr && oc == p.dc) || (orr == 2 * p.dr && oc == 2 * p.dc))
                a *= p.W;
            else if ((orr == -p.dr && oc == -p.dc) || (orr == -2 * p.dr && oc == -2 * p.dc))
                b *= p.W;
            int delta = et - (int)elev[rs * N + cs];
            if (delta > p.D)
                a *= p.S;
            else if (delta < -p.D)
                b *= p.S;
            heat += a / b;
        }
    }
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

// One step of every crew (Algorithm 2), one thread per crew. Reads only the
// grid at the start of the step; put-out cells are recorded in wet and turned
// WET by the fire kernel.
__global__ void crew_step(Params p, int C, int *crews, const uint8_t *state, uint8_t *wet,
                          const uint32_t *list, const int *count, int K, const int *stations)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= C) return;
    int r = crews[3 * k], c = crews[3 * k + 1], w = crews[3 * k + 2];

    // the smallest (steps, row, col) key is the closest target with the tie-break applied
    unsigned long long best = ~0ull;
    if (w > 0) {
        int n = *count;
        for (int j = 0; j < n; j++) {
            uint32_t e = list[j];
            int s = steps_to(r, c, e >> 16, e & 0xffff, p.R);
            unsigned long long key = ((unsigned long long)s << 32) | e;
            if (key < best) best = key;
        }
    } else {
        for (int j = 0; j < K; j++) {
            int sr = stations[2 * j], sc = stations[2 * j + 1];
            unsigned long long key = ((unsigned long long)steps_to(r, c, sr, sc, p.R) << 32) | pack_cell(sr, sc);
            if (key < best) best = key;
        }
    }
    if (best != ~0ull) {
        r = walk(r, (int)((best >> 16) & 0xffff), p.R);
        c = walk(c, (int)(best & 0xffff), p.R);
    }

    int i = r * p.N + c;
    uint8_t s = state[i];
    if (s == BURNING && w > 0) {
        wet[i] = 1;  // several crews may write here; each still pays
        w--;
    }
    if (s == STATION) w = p.X;
    crews[3 * k] = r;
    crews[3 * k + 1] = c;
    crews[3 * k + 2] = w;
}

// One fire step over the whole grid: reads cur (the grid at the start of the
// step), writes nxt, updates the fuel of burning cells in place, and appends
// every cell burning at the end of the step to next_list.
__global__ void fire_step_full(Params p, const uint8_t *cur, uint8_t *nxt, uint8_t *fuel,
                               const uint8_t *elev, uint8_t *wet, uint32_t *next_list, int *next_count)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    bool burns_next = false;
    if (r < p.N && c < p.N) {
        int i = r * p.N + c;
        uint8_t s = cur[i], ns = s;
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
        } else if (s == UNBURNT && fuel[i] > 0 && cell_heat(p, cur, elev, r, c) >= p.I) {
            ns = BURNING;
            burns_next = true;
        }
        nxt[i] = ns;
    }
    // no early return above: every lane must reach the warp-wide append
    warp_append(next_list, next_count, burns_next, pack_cell(r, c));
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
    int *d_count;  // d_count[b] = length of d_list[b]
    int *d_stations = nullptr, *d_crews = nullptr;

    cudaMalloc(&d_state[0], cells);
    cudaMalloc(&d_state[1], cells);
    cudaMalloc(&d_fuel, cells);
    cudaMalloc(&d_elev, cells);
    cudaMalloc(&d_wet, cells);
    cudaMalloc(&d_list[0], cells * sizeof(uint32_t));
    cudaMalloc(&d_list[1], cells * sizeof(uint32_t));
    cudaMalloc(&d_count, 2 * sizeof(int));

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
    if (C > 0) {
        cudaMalloc(&d_crews, (size_t)C * 3 * sizeof(int));
        cudaMemcpy(d_crews, crews, (size_t)C * 3 * sizeof(int), cudaMemcpyHostToDevice);
    }

    const dim3 tile(TILE_X, TILE_Y);
    const dim3 grid((N + TILE_X - 1) / TILE_X, (N + TILE_Y - 1) / TILE_Y);
    int cur = 0;
    for (int step = 0; step < p.T; step++) {
        const int nxt = cur ^ 1;
        // crews first: they read the grid before the fire kernel rewrites it
        if (C > 0)
            crew_step<<<blocks_for(C), BLOCK_SIZE>>>(p, C, d_crews, d_state[cur], d_wet,
                                                     d_list[cur], d_count + cur, K, d_stations);
        cudaMemsetAsync(d_count + nxt, 0, sizeof(int));
        fire_step_full<<<grid, tile>>>(p, d_state[cur], d_state[nxt], d_fuel, d_elev, d_wet,
                                       d_list[nxt], d_count + nxt);
        cur = nxt;
    }

    if (K > 0)
        mark_stations<<<blocks_for(K), BLOCK_SIZE>>>(N, K, d_stations, d_state[cur], UNBURNT);
    cudaMemcpy(state, d_state[cur], cells, cudaMemcpyDeviceToHost);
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
    cudaFree(d_stations);
    cudaFree(d_crews);
}

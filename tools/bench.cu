// Per-step micro-benchmarks for tuning the thresholds in wildfire.cu (local
// only). Includes wildfire.cu directly, so it times the real kernels.
//
// Build: nvcc -arch=sm_70 -O2 -o tools/bench tools/bench.cu
// Usage:
//   tools/bench fire <N> <layout> <f1> [f2 ...]
//       one fire step, full grid vs worklist, with a fraction f of the
//       cells burning; layout = blob (one solid disk) or scatter (random)
//   tools/bench crew <N> <C> <nL1> [nL2 ...]
//       one crew step, thread per crew vs split search, C crews (all with
//       water) and nL burning cells
// Each measurement restores the starting state and averages several reps.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include "../wildfire.cu"

static const int REPS = 20;

struct Grid {
    int N;
    std::vector<uint8_t> state, fuel, elev;
    std::vector<uint32_t> list;
};

// fraction f of the cells burning, either as one disk around the centre or
// scattered at random; every other cell is unburnt with random fuel
static Grid make_grid(int N, double f, bool blob, unsigned seed)
{
    Grid g;
    g.N = N;
    size_t cells = (size_t)N * N;
    std::mt19937 rng(seed);
    g.state.assign(cells, UNBURNT);
    g.fuel.resize(cells);
    g.elev.resize(cells);
    for (size_t i = 0; i < cells; i++) {
        g.fuel[i] = rng() % 10 == 0 ? 0 : 1 + rng() % 29;
        int r = i / N, c = i % N;
        g.elev[i] = (uint8_t)std::min(255.0, std::max(0.0, 128 + 60 * sin(r / 97.0) * cos(c / 131.0) + (int)(rng() % 17) - 8));
    }
    size_t want = (size_t)(f * cells);
    if (blob) {
        double rad = sqrt(want / 3.14159);
        for (int r = 0; r < N; r++)
            for (int c = 0; c < N; c++)
                if (std::hypot(r - N / 2.0, c - N / 2.0) <= rad) {
                    size_t i = (size_t)r * N + c;
                    g.state[i] = BURNING;
                    g.fuel[i] = 5 + rng() % 25;
                }
    } else {
        std::vector<size_t> idx(cells);
        for (size_t i = 0; i < cells; i++) idx[i] = i;
        std::shuffle(idx.begin(), idx.end(), rng);
        for (size_t k = 0; k < std::min(want, cells); k++) {
            g.state[idx[k]] = BURNING;
            g.fuel[idx[k]] = 5 + rng() % 25;
        }
    }
    for (size_t i = 0; i < cells; i++)
        if (g.state[i] == BURNING) g.list.push_back(pack_cell(i / N, i % N));
    return g;
}

// Keeps the GPU busy for about `ms` milliseconds so that a laptop GPU leaves
// its idle clocks (P8, 300 MHz) before anything is measured.
__global__ void spin_kernel(long long cycles)
{
    long long start = clock64();
    while (clock64() - start < cycles) {}
}
static void warm_gpu(double ms)
{
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    int khz = 0;
    cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, 0);
    for (int i = 0; i < 20; i++) spin_kernel<<<prop.multiProcessorCount * 4, 256>>>((long long)(khz * ms / 20));
    cudaDeviceSynchronize();
}

static float elapsed(cudaEvent_t a, cudaEvent_t b)
{
    float ms;
    cudaEventSynchronize(b);
    cudaEventElapsedTime(&ms, a, b);
    return ms;
}

static void bench_fire(int N, bool blob, const std::vector<double> &fracs)
{
    Params p = {N, 1, 10, 0, 1, 2, 2, 10, 25, 3, 5};
    size_t cells = (size_t)N * N;
    uint8_t *d_state[2], *d_fuel, *d_elev, *d_wet, *d_state0, *d_fuel0;
    uint32_t *d_list[2];
    int *d_count;
    unsigned *d_stamp;
    cudaMalloc(&d_state[0], cells); cudaMalloc(&d_state[1], cells); cudaMalloc(&d_fuel, cells);
    cudaMalloc(&d_elev, cells); cudaMalloc(&d_wet, cells); cudaMalloc(&d_state0, cells); cudaMalloc(&d_fuel0, cells);
    cudaMalloc(&d_list[0], cells * 4); cudaMalloc(&d_list[1], cells * 4); cudaMalloc(&d_count, 3 * sizeof(int));
    cudaMalloc(&d_stamp, cells * 4);
    cudaMemset(d_wet, 0, cells);
    cudaMemset(d_stamp, 0, cells * 4);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    const HeatTable ht = make_heat_table(p);
    cudaMemcpyToSymbol(c_heat, &ht, sizeof(ht));
    const dim3 tile(TILE_X, TILE_Y), grid((N + TILE_X - 1) / TILE_X, (N + TILE_Y - 1) / TILE_Y);

    printf("N=%d layout=%s  (ms per step, mean of %d)\n", N, blob ? "blob" : "scatter", REPS);
    printf("%10s %10s %10s %10s %8s\n", "fraction", "burning", "full", "worklist", "wl/full");
    unsigned tag = 1;
    for (double f : fracs) {
        Grid g = make_grid(N, f, blob, 7);
        warm_gpu(1500);
        int nL = (int)g.list.size();
        cudaMemcpy(d_state0, g.state.data(), cells, cudaMemcpyHostToDevice);
        cudaMemcpy(d_fuel0, g.fuel.data(), cells, cudaMemcpyHostToDevice);
        cudaMemcpy(d_elev, g.elev.data(), cells, cudaMemcpyHostToDevice);
        if (nL) cudaMemcpy(d_list[0], g.list.data(), (size_t)nL * 4, cudaMemcpyHostToDevice);
        double t_full = 0, t_wl = 0;
        for (int rep = 0; rep < REPS + 1; rep++) {  // rep 0 is a warm-up
            cudaMemcpy(d_state[0], d_state0, cells, cudaMemcpyDeviceToDevice);
            cudaMemcpy(d_fuel, d_fuel0, cells, cudaMemcpyDeviceToDevice);
            cudaEventRecord(e0);
            cudaMemsetAsync(d_count + 1, 0, sizeof(int));
            fire_step_full<<<grid, tile>>>(p, d_state[0], d_state[1], d_fuel, d_elev, d_wet, d_list[1], d_count + 1);
            cudaEventRecord(e1);
            float a = elapsed(e0, e1);


            cudaMemcpy(d_state[0], d_state0, cells, cudaMemcpyDeviceToDevice);
            cudaMemcpy(d_fuel, d_fuel0, cells, cudaMemcpyDeviceToDevice);
            cudaEventRecord(e0);
            cudaMemsetAsync(d_count + 1, 0, sizeof(int));
            if (nL) {
                worklist_ignite<<<blocks_for(24LL * nL), BLOCK_SIZE>>>(p, nL, d_list[0], d_state[0], d_fuel, d_elev, d_stamp, tag++,
                                                                d_list[1], d_count + 1);
                cudaMemcpyAsync(d_count + 2, d_count + 1, sizeof(int), cudaMemcpyDeviceToDevice);
                worklist_apply<<<blocks_for(nL), BLOCK_SIZE>>>(N, nL, d_list[0], d_count + 2, d_state[0], d_fuel, d_wet,
                                                               d_list[1], d_count + 1);
            }
            cudaEventRecord(e1);
            float b = elapsed(e0, e1);

            if (rep > 0) { t_full += a; t_wl += b; }
        }
        t_full /= REPS; t_wl /= REPS;
        printf("%10.4f %10d %10.3f %10.3f %8.2f\n", (double)nL / cells, nL, t_full, t_wl, t_wl / t_full);
    }
    cudaFree(d_state[0]); cudaFree(d_state[1]); cudaFree(d_fuel); cudaFree(d_elev); cudaFree(d_wet);
    cudaFree(d_state0); cudaFree(d_fuel0); cudaFree(d_list[0]); cudaFree(d_list[1]); cudaFree(d_count); cudaFree(d_stamp);
}

static void bench_crew(int N, int C, const std::vector<int> &nLs)
{
    Params p = {N, 1, 10, 0, 1, 2, 2, 10, 25, 3, 5};
    size_t cells = (size_t)N * N;
    std::mt19937 rng(11);
    std::vector<int> crews0(3 * C);
    for (int k = 0; k < C; k++) { crews0[3 * k] = rng() % N; crews0[3 * k + 1] = rng() % N; crews0[3 * k + 2] = p.X; }
    int stations[2] = {0, 0};
    uint8_t *d_state, *d_wet;
    uint32_t *d_list;
    int *d_count, *d_crews, *d_stations;
    unsigned long long *d_best;
    cudaMalloc(&d_state, cells); cudaMalloc(&d_wet, cells); cudaMalloc(&d_count, sizeof(int));
    cudaMalloc(&d_crews, 3 * C * sizeof(int)); cudaMalloc(&d_stations, 2 * sizeof(int)); cudaMalloc(&d_best, C * 8);
    cudaMemset(d_state, UNBURNT, cells);
    cudaMemcpy(d_stations, stations, sizeof(stations), cudaMemcpyHostToDevice);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    int maxL = *std::max_element(nLs.begin(), nLs.end());
    cudaMalloc(&d_list, (size_t)std::max(maxL, 1) * 4);

    printf("N=%d C=%d  (ms per crew step, mean of %d)\n", N, C, REPS);
    printf("%10s %12s %10s %8s\n", "burning", "per-crew", "split", "split/pc");
    for (int nL : nLs) {
        std::vector<uint32_t> list(nL);
        for (int j = 0; j < nL; j++) list[j] = pack_cell(rng() % N, rng() % N);  // duplicates don't matter here
        cudaMemcpy(d_list, list.data(), (size_t)nL * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_count, &nL, sizeof(int), cudaMemcpyHostToDevice);
        warm_gpu(1500);
        double t_pc = 0, t_split = 0;
        for (int rep = 0; rep < REPS + 1; rep++) {
            cudaMemcpy(d_crews, crews0.data(), 3 * C * sizeof(int), cudaMemcpyHostToDevice);
            cudaEventRecord(e0);
            crew_step<<<blocks_for(C), BLOCK_SIZE>>>(p, C, d_crews, d_state, d_wet, d_list, d_count, 1, d_stations);
            cudaEventRecord(e1);
            float a = elapsed(e0, e1);
            cudaMemcpy(d_crews, crews0.data(), 3 * C * sizeof(int), cudaMemcpyHostToDevice);
            cudaEventRecord(e0);
            cudaMemsetAsync(d_best, 0xff, (size_t)C * 8);
            const dim3 sg((nL + BLOCK_SIZE * SPLIT_ITEMS - 1) / (BLOCK_SIZE * SPLIT_ITEMS), C);
            crew_search_split<<<sg, BLOCK_SIZE>>>(p.R, nL, d_list, d_crews, d_best);
            crew_finish<<<blocks_for(C), BLOCK_SIZE>>>(p, C, d_crews, d_best, d_state, d_wet, 1, d_stations);
            cudaEventRecord(e1);
            float b = elapsed(e0, e1);
            if (rep > 0) { t_pc += a; t_split += b; }
        }
        t_pc /= REPS; t_split /= REPS;
        printf("%10d %12.3f %10.3f %8.2f\n", nL, t_pc, t_split, t_split / t_pc);
    }
    cudaFree(d_state); cudaFree(d_wet); cudaFree(d_list); cudaFree(d_count); cudaFree(d_crews); cudaFree(d_stations); cudaFree(d_best);
}

int main(int argc, char **argv)
{
    if (argc < 5) {
        fprintf(stderr, "Usage: %s fire <N> <blob|scatter> <f...> | crew <N> <C> <nL...>\n", argv[0]);
        return 1;
    }
    cudaFree(0);
    std::string mode = argv[1];
    int N = atoi(argv[2]);
    if (mode == "fire") {
        std::vector<double> fr;
        for (int a = 4; a < argc; a++) fr.push_back(atof(argv[a]));
        bench_fire(N, std::string(argv[3]) == "blob", fr);
    } else {
        std::vector<int> ls;
        for (int a = 4; a < argc; a++) ls.push_back(atoi(argv[a]));
        bench_crew(N, atoi(argv[3]), ls);
    }
    return 0;
}

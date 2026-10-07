// Sequential CPU reference for the wildfire simulation (local testing only).
// Follows Algorithms 1-2 and the step order of problem.pdf directly, with no
// optimisations, so its output can be trusted as the expected output.
//
// Build: g++ -O2 -std=c++17 -o tools/reference tools/reference.cpp
// Usage: tools/reference <input.bin> <output.bin>   (same file formats as ./main)
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

enum { UNBURNT = 0, BURNING = 1, BURNT = 2, WET = 3 };

static void read_or_die(void *dst, size_t bytes, FILE *f, const char *what)
{
    if (bytes > 0 && fread(dst, 1, bytes, f) != bytes) {
        fprintf(stderr, "Error: input file ended while reading %s\n", what);
        exit(1);
    }
}

static std::vector<int> read_list(FILE *f, int width, int *count, const char *what)
{
    read_or_die(count, sizeof(int), f, what);
    std::vector<int> v((size_t)*count * width);
    read_or_die(v.data(), v.size() * sizeof(int), f, what);
    return v;
}

static int steps_between(int r1, int c1, int r2, int c2, int R)
{
    int d = std::max(std::abs(r1 - r2), std::abs(c1 - c2));
    return (d + R - 1) / R;
}

// one walking step from cur towards goal: at most R along each axis
static int walk(int cur, int goal, int R)
{
    int d = goal - cur;
    if (d > R) d = R;
    if (d < -R) d = -R;
    return cur + d;
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <input_file> <output_file>\n", argv[0]);
        return 1;
    }
    FILE *in = fopen(argv[1], "rb");
    if (!in) {
        fprintf(stderr, "Error: Unable to open input file %s\n", argv[1]);
        return 1;
    }
    int hdr[11];
    read_or_die(hdr, sizeof(hdr), in, "header");
    const int N = hdr[0], T = hdr[1], H = hdr[2], dr = hdr[3], dc = hdr[4];
    const int W = hdr[5], S = hdr[6], D = hdr[7], I = hdr[8], R = hdr[9], X = hdr[10];

    const size_t cells = (size_t)N * N;
    std::vector<uint8_t> fuel(cells), elev(cells), state(cells, UNBURNT);
    read_or_die(fuel.data(), cells, in, "fuel grid");
    read_or_die(elev.data(), cells, in, "elevation grid");
    int F, K, C;
    std::vector<int> fires = read_list(in, 2, &F, "fires");
    std::vector<int> stations = read_list(in, 2, &K, "stations");
    std::vector<int> crews = read_list(in, 3, &C, "crews");
    fclose(in);

    std::vector<char> is_station(cells, 0);
    for (int k = 0; k < K; k++) is_station[(size_t)stations[2 * k] * N + stations[2 * k + 1]] = 1;
    for (int f = 0; f < F; f++) state[(size_t)fires[2 * f] * N + fires[2 * f + 1]] = BURNING;

    for (int step = 0; step < T; step++) {
        // G = the grid at the start of the step; everything below reads only G
        const std::vector<uint8_t> G_state = state, G_fuel = fuel;
        std::vector<uint8_t> new_state = G_state, new_fuel = G_fuel;

        // ---- 1. Fire (Section 3) ----
        for (int r = 0; r < N; r++) {
            for (int c = 0; c < N; c++) {
                size_t t = (size_t)r * N + c;
                if (G_state[t] == BURNING) {
                    new_fuel[t] = G_fuel[t] - 1;
                    if (new_fuel[t] == 0) new_state[t] = BURNT;
                    continue;
                }
                if (G_state[t] != UNBURNT || G_fuel[t] == 0 || is_station[t]) continue;

                // Algorithm 1
                long long heat = 0;
                for (int rs = r - 2; rs <= r + 2; rs++) {
                    for (int cs = c - 2; cs <= c + 2; cs++) {
                        if (rs < 0 || rs >= N || cs < 0 || cs >= N) continue;
                        size_t s = (size_t)rs * N + cs;
                        if (s == t || G_state[s] != BURNING) continue;
                        long long a = H, b = 1;
                        int orr = r - rs, oc = c - cs;
                        if ((orr == dr && oc == dc) || (orr == 2 * dr && oc == 2 * dc))
                            a *= W;
                        else if ((orr == -dr && oc == -dc) || (orr == -2 * dr && oc == -2 * dc))
                            b *= W;
                        int delta = (int)elev[t] - (int)elev[s];
                        if (delta > D)
                            a *= S;
                        else if (delta < -D)
                            b *= S;
                        heat += a / b;
                    }
                }
                if (heat >= I) new_state[t] = BURNING;
            }
        }

        // ---- 2. Crews (Section 4, Algorithm 2) ----
        std::vector<int> burning;  // burning cells of G in row-major order
        for (size_t i = 0; i < cells; i++)
            if (G_state[i] == BURNING) burning.push_back((int)i);

        std::vector<size_t> put_out;
        for (int k = 0; k < C; k++) {
            int &cr = crews[3 * k], &cc = crews[3 * k + 1], &w = crews[3 * k + 2];
            bool has_target = false;
            int tr = 0, tc = 0;
            if (w > 0) {
                // row-major scan + strict '<' gives the (steps, row, col) tie-break
                int best = -1;
                for (int idx : burning) {
                    int r = idx / N, c = idx % N;
                    int s = steps_between(cr, cc, r, c, R);
                    if (best < 0 || s < best) { best = s; tr = r; tc = c; has_target = true; }
                }
            } else {
                long long best_key = -1;
                for (int j = 0; j < K; j++) {
                    int r = stations[2 * j], c = stations[2 * j + 1];
                    long long key = ((long long)steps_between(cr, cc, r, c, R) << 32) | ((long long)r << 16) | c;
                    if (best_key < 0 || key < best_key) { best_key = key; tr = r; tc = c; has_target = true; }
                }
            }
            if (has_target) {
                cr = walk(cr, tr, R);
                cc = walk(cc, tc, R);
            }
            size_t here = (size_t)cr * N + cc;
            if (G_state[here] == BURNING && w > 0) {
                put_out.push_back(here);
                w -= 1;
            }
            if (is_station[here]) w = X;
        }

        // ---- 3. Combine (Section 5): wet wins over burnt; fuel was already decremented ----
        for (size_t i : put_out) new_state[i] = WET;

        state.swap(new_state);
        fuel.swap(new_fuel);
    }

    FILE *out = fopen(argv[2], "wb");
    if (!out) {
        fprintf(stderr, "Error: Unable to open output file %s\n", argv[2]);
        return 1;
    }
    fwrite(state.data(), 1, cells, out);
    fwrite(fuel.data(), 1, cells, out);
    fwrite(crews.data(), sizeof(int), (size_t)3 * C, out);
    fclose(out);
    return 0;
}

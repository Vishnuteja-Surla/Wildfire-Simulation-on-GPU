// Fast generator for large inputs (local testing and benchmarking only).
// gen.py is pure Python and too slow beyond N ~ 1000; this writes N = 8192
// inputs in seconds.
//
// Build: g++ -O2 -std=c++17 -o tools/biggen tools/biggen.cpp
// Usage: tools/biggen <out.bin> [key=value ...]
//   N T H dr dc W S D I R X   simulation parameters (defaults below)
//   F         number of initial fires              (default 3)
//   K         number of fire stations              (default 8; at least 1 if C > 0)
//   C         number of crews, water X each        (default 0)
//   layout    scatter: fires at random cells       (default)
//             blob:    fires fill a disk of F cells around the centre
//   fmin fmax fuel range of burnable cells         (default 1..29)
//   zero      fraction of cells with fuel 0        (default 0.1)
//   seed      random seed                          (default 1)
// The output satisfies the input guarantees: distinct cells, no fire on a
// station, every fire has fuel > 0.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <out.bin> [key=value ...]  (see the comment at the top of biggen.cpp)\n", argv[0]);
        return 1;
    }
    std::map<std::string, std::string> kv = {
        {"N", "1024"}, {"T", "100"}, {"H", "10"}, {"dr", "0"}, {"dc", "1"}, {"W", "2"}, {"S", "2"}, {"D", "10"},
        {"I", "25"}, {"R", "3"}, {"X", "5"}, {"F", "3"}, {"K", "8"}, {"C", "0"}, {"layout", "scatter"},
        {"fmin", "1"}, {"fmax", "29"}, {"zero", "0.1"}, {"seed", "1"}};
    for (int a = 2; a < argc; a++) {
        const char *eq = strchr(argv[a], '=');
        std::string key = eq ? std::string(argv[a], eq - argv[a]) : "";
        if (!eq || !kv.count(key)) {
            fprintf(stderr, "Unknown argument %s\n", argv[a]);
            return 1;
        }
        kv[key] = eq + 1;
    }
    auto geti = [&](const char *k) { return atoi(kv[k].c_str()); };
    const int N = geti("N"), F = geti("F"), C = geti("C"), fmin = geti("fmin"), fmax = geti("fmax");
    const int K = std::max(geti("K"), C > 0 ? 1 : 0);
    const double zero = atof(kv["zero"].c_str());
    const bool blob = kv["layout"] == "blob";
    const size_t cells = (size_t)N * N;
    std::mt19937_64 rng(std::stoull(kv["seed"]));
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    std::vector<unsigned char> fuel(cells), elev(cells);
    for (size_t i = 0; i < cells; i++) {
        fuel[i] = uni(rng) < zero ? 0 : (unsigned char)(fmin + rng() % (fmax - fmin + 1));
        int r = (int)(i / N), c = (int)(i % N);
        double e = 128 + 60 * sin(r / 97.0) * cos(c / 131.0) + (int)(rng() % 17) - 8;
        elev[i] = (unsigned char)std::min(255.0, std::max(0.0, e));
    }

    std::vector<char> used(cells, 0);
    std::vector<int> stations, fires;
    while ((int)stations.size() < 2 * K && (int)stations.size() < 2 * (int)cells) {
        size_t c = rng() % cells;
        if (!used[c]) { used[c] = 1; stations.push_back(c / N); stations.push_back(c % N); }
    }
    if (blob) {
        // cells in order of distance from the centre, until F fires are placed
        double rad = sqrt(F / 3.14159) + 2;
        std::vector<std::pair<double, size_t>> order;
        int lo_r = std::max(0, (int)(N / 2 - rad - 2)), hi_r = std::min(N - 1, (int)(N / 2 + rad + 2));
        for (int r = lo_r; r <= hi_r; r++)
            for (int c = lo_r; c <= hi_r && c < N; c++)
                order.push_back({std::hypot(r - N / 2.0, c - N / 2.0), (size_t)r * N + c});
        std::sort(order.begin(), order.end());
        for (auto &o : order) {
            if ((int)fires.size() >= 2 * F) break;
            size_t c = o.second;
            if (!used[c] && fuel[c]) { used[c] = 1; fires.push_back(c / N); fires.push_back(c % N); }
        }
    } else {
        size_t tries = 0;
        while ((int)fires.size() < 2 * F && tries++ < 50 * cells + 1000) {
            size_t c = rng() % cells;
            if (!used[c] && fuel[c]) { used[c] = 1; fires.push_back(c / N); fires.push_back(c % N); }
        }
    }

    int hdr[11] = {N, geti("T"), geti("H"), geti("dr"), geti("dc"), geti("W"), geti("S"), geti("D"), geti("I"), geti("R"), geti("X")};
    FILE *f = fopen(argv[1], "wb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", argv[1]); return 1; }
    fwrite(hdr, 4, 11, f);
    fwrite(fuel.data(), 1, cells, f);
    fwrite(elev.data(), 1, cells, f);
    int n = (int)fires.size() / 2;
    fwrite(&n, 4, 1, f); fwrite(fires.data(), 4, fires.size(), f);
    n = (int)stations.size() / 2;
    fwrite(&n, 4, 1, f); fwrite(stations.data(), 4, stations.size(), f);
    fwrite(&C, 4, 1, f);
    for (int k = 0; k < C; k++) {
        size_t c = rng() % cells;
        int t[3] = {(int)(c / N), (int)(c % N), hdr[10]};
        fwrite(t, 4, 3, f);
    }
    fclose(f);
    printf("N=%d T=%d F=%d K=%d C=%d layout=%s\n", N, hdr[1], (int)fires.size() / 2, (int)stations.size() / 2, C, blob ? "blob" : "scatter");
    return 0;
}

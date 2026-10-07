#!/usr/bin/env python3
"""Random input generator for the A4 wildfire simulation (local testing only).

  python3 tools/gen.py <out.bin> [--seed S] [--profile P] [--N N] [--T T] [--C C] ...

Every value not given on the command line is drawn at random (from --seed),
within the limits of the problem statement. Profiles mirror how the hidden
tests isolate features:
  fire    no crews (C=0); exercises spread, wind, slope, fuel, stations
  crews   frozen fire (I huge), crews only; exercises targeting, ties, refills
  single  everything random, T=1
  full    everything random
  edge    tiny grids, extreme parameters (N=1..4, R>=N, F=0 or all cells, ...)
The default picks one profile at random. The output always satisfies the
input guarantees (distinct cells, no fire on a station, fires have fuel > 0,
at least one station when there are crews).
"""
import argparse
import random
import struct

WINDS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
PROFILES = ["fire", "crews", "single", "full", "edge"]


def build(a, rng):
    prof = a.profile or rng.choice(PROFILES)

    N = a.N or (rng.randint(1, 4) if prof == "edge" else rng.choice([rng.randint(1, 16), rng.randint(8, 48), rng.randint(32, 96)]))
    T = a.T or (1 if prof == "single" else rng.choice([1, rng.randint(2, 10), rng.randint(10, 60)]))
    H = a.H or rng.choice([1, rng.randint(1, 50), rng.randint(1, 1000)])
    dr, dc = (a.dr, a.dc) if a.dr is not None else rng.choice(WINDS)
    W = a.W or rng.randint(1, 8)
    S = a.S or rng.randint(1, 8)
    D = a.D if a.D is not None else rng.choice([0, rng.randint(0, 20), 255])
    if a.I:
        I = a.I
    elif prof == "crews":
        I = 10 ** 9
    else:
        # around a few sources' worth of heat, so fires both spread and stall
        I = max(1, int(H * rng.choice([0.5, 1, 1.5, 2, 3, 5, 8, 20])))
        if rng.random() < 0.05:
            I = rng.choice([1, 10 ** 9])
    R = a.R or rng.choice([1, 1, 2, 3, rng.randint(1, 64)] + ([N, N + 5] if N <= 64 else []))
    R = max(1, min(64, R))
    X = a.X or rng.choice([1, 2, 3, rng.randint(1, 255)])

    fmax = rng.choice([1, 2, 3, 6, 20, 255])
    zero_frac = rng.choice([0, 0, 0.1, 0.4])
    fuel = [0 if rng.random() < zero_frac else rng.randint(1, fmax) for _ in range(N * N)]
    emax = rng.choice([0, 10, 40, 255])
    if rng.random() < 0.5:  # smooth slope plus noise, so uphill/downhill runs exist
        gr, gc = rng.uniform(-8, 8), rng.uniform(-8, 8)
        elev = [min(255, max(0, int(128 + gr * (i // N) + gc * (i % N) + rng.randint(-emax // 4, emax // 4 + 1))))
                for i in range(N * N)]
    else:
        elev = [rng.randint(0, emax) for _ in range(N * N)]

    cells = list(range(N * N))
    rng.shuffle(cells)

    # crews and stations
    if a.C is not None:
        C = a.C
    elif prof == "fire":
        C = 0
    else:
        C = rng.choice([0, 1, 2, rng.randint(1, 16), rng.randint(1, 64)]) if prof != "crews" else rng.randint(1, 32)
    if a.K is not None:
        K = a.K
    else:
        K = rng.randint(1 if C > 0 else 0, min(N * N, rng.choice([1, 2, 4, 8])))
    K = min(K, N * N)
    if C > 0 and K == 0:
        K = 1
    stations = cells[:K]
    rest = cells[K:]

    # initial fires (distinct, not on stations, fuel > 0)
    eligible = [i for i in rest if fuel[i] > 0]
    if a.F is not None:
        F = min(a.F, len(eligible))
    elif prof == "edge" and rng.random() < 0.5:
        F = rng.choice([0, len(eligible)])
    else:
        F = min(len(eligible), rng.choice([0, 1, 1, 2, 3, rng.randint(1, 10), rng.randint(1, max(1, N * N // 8))]))
    fires = eligible[:F]
    if prof == "crews" and F == 0 and eligible:
        fires = eligible[:1]

    crews = []
    for _ in range(C):
        pick = rng.random()
        if pick < 0.1 and stations:
            pos = rng.choice(stations)
        elif pick < 0.2 and fires:
            pos = rng.choice(fires)
        elif pick < 0.3 and crews:  # stack on an existing crew
            pos = crews[-1][0] * N + crews[-1][1]
        else:
            pos = rng.randrange(N * N)
        crews.append((pos // N, pos % N, rng.randint(0, X)))

    to_rc = lambda idx: (idx // N, idx % N)
    return prof, dict(N=N, T=T, H=H, dr=dr, dc=dc, W=W, S=S, D=D, I=I, R=R, X=X, fuel=fuel, elev=elev,
                      fires=[to_rc(i) for i in fires], stations=[to_rc(i) for i in stations], crews=crews)


def write(path, g):
    out = bytearray(struct.pack("<11i", *(g[k] for k in "N T H dr dc W S D I R X".split())))
    out += bytes(g["fuel"]) + bytes(g["elev"])
    for name in ("fires", "stations", "crews"):
        items = g[name]
        out += struct.pack("<i", len(items))
        for it in items:
            out += struct.pack("<%di" % len(it), *it)
    with open(path, "wb") as f:
        f.write(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--profile", choices=PROFILES)
    for k in "N T H W S D I R X F K C".split():
        ap.add_argument("--" + k, type=int)
    ap.add_argument("--dr", type=int)
    ap.add_argument("--dc", type=int)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    prof, g = build(a, rng)
    write(a.out, g)
    print("seed=%d profile=%s N=%d T=%d F=%d K=%d C=%d" % (a.seed, prof, g["N"], g["T"], len(g["fires"]),
                                                            len(g["stations"]), len(g["crews"])))


if __name__ == "__main__":
    main()

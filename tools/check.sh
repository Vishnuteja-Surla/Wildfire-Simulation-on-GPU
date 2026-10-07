#!/bin/bash
# Random differential test: generates inputs with tools/gen.py, runs the CPU
# reference and ./main on each, and compares the outputs byte for byte.
#
#   bash tools/check.sh [count] [first_seed] [extra gen.py args...]
#   e.g. bash tools/check.sh 500
#        bash tools/check.sh 50 1000 --profile crews --N 200
#
# Failing inputs are kept in tools/failures/ (gitignored) for debugging.
# Needs ./main (build it first); builds tools/reference if missing.
# Set SOLVER to test another binary, e.g. SOLVER=./main_wl bash tools/check.sh 100

COUNT=${1:-200}
FIRST=${2:-1}
shift $(( $# < 2 ? $# : 2 ))
EXTRA=("$@")

cd "$(dirname "$0")/.." || exit 1
SOLVER=${SOLVER:-./main}
if [ ! -x "$SOLVER" ]; then
    echo "Error: $SOLVER not found, build it first" >&2
    exit 1
fi
if [ ! -x tools/reference ] || [ tools/reference.cpp -nt tools/reference ]; then
    g++ -O2 -std=c++17 -o tools/reference tools/reference.cpp || exit 1
fi

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
mkdir -p tools/failures

PASSED=0; FAILED=0
for ((seed = FIRST; seed < FIRST + COUNT; seed++)); do
    desc=$(python3 tools/gen.py "$TMP/in.bin" --seed "$seed" "${EXTRA[@]}") || exit 1
    tools/reference "$TMP/in.bin" "$TMP/ref.bin" || { echo "reference crashed: $desc"; exit 1; }
    if "$SOLVER" "$TMP/in.bin" "$TMP/gpu.bin" 2>/dev/null && cmp -s "$TMP/ref.bin" "$TMP/gpu.bin"; then
        ((PASSED++))
    else
        ((FAILED++))
        cp "$TMP/in.bin" "tools/failures/seed_$seed.in.bin"
        cp "$TMP/ref.bin" "tools/failures/seed_$seed.out.bin"
        echo "FAIL $desc  -> tools/failures/seed_$seed.in.bin"
    fi
done
echo "check [$SOLVER]: $PASSED passed, $FAILED failed (seeds $FIRST..$((FIRST + COUNT - 1)) ${EXTRA[*]})"
[ "$FAILED" -eq 0 ]

#!/usr/bin/env bash
# Builds hhw_mc_ext (QuantLib's C++ MCHestonHullWhiteEngine for Python) next to heston_hull_white.py.
# Run it with the Python env you price with (e.g. the nautilus env), from any directory:
#     bash ql_ext/build_hhw_mc_ext.sh
# macOS: uses Homebrew's prebuilt QuantLib + Boost (brew install quantlib boost) -> a few minutes, no QuantLib compile.
# Linux: apt install libquantlib0-dev libboost-dev (or set QL_PREFIX to a QuantLib install).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="$(dirname "$HERE")"
PY="${PYTHON:-python}"

"$PY" -m pip install --quiet pybind11
EXT="$("$PY" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
PB_INC="$("$PY" -m pybind11 --includes)"

if [[ "$(uname)" == "Darwin" ]]; then
  command -v brew >/dev/null || { echo "Homebrew is required: https://brew.sh"; exit 1; }
  brew list quantlib >/dev/null 2>&1 || brew install quantlib
  brew list boost >/dev/null 2>&1 || brew install boost
  PREFIX="${QL_PREFIX:-$(brew --prefix)}"
  LINK_FLAGS=(-undefined dynamic_lookup -Wl,-rpath,"$PREFIX/lib")
else
  PREFIX="${QL_PREFIX:-/usr}"
  LINK_FLAGS=(-Wl,-rpath,"$PREFIX/lib")
fi

echo "QuantLib prefix: $PREFIX | python: $("$PY" -c 'import sys; print(sys.executable)')"
set -x
c++ -O3 -std=c++17 -shared -fPIC $PB_INC -I"$PREFIX/include" \
    "$HERE/hhw_mc_ext.cpp" -o "$OUT_DIR/hhw_mc_ext$EXT" \
    -L"$PREFIX/lib" -lQuantLib "${LINK_FLAGS[@]}"
set +x
cd "$OUT_DIR" && "$PY" -c "import hhw_mc_ext as m; print('built hhw_mc_ext against QuantLib', m.QL_VERSION)"

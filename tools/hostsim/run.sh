#!/usr/bin/env bash
#
# Test qnnkit on a Linux x86_64 PC, without a phone, against QAIRT's HTP simulator.
# It checks results and lifecycle (open/close, cache, threads). It says nothing about speed,
# FastRPC or Android permissions: those still need a device.
#
#   QNN_SDK_ROOT=... QAIRT_PY=... tools/hostsim/run.sh [big.dlc graph input.raw expected.raw]
#
# QNN_SDK_ROOT must be the SDK that tools/fetch-qnn-sdk.sh copied from. QAIRT_PY is a Python
# with the QAIRT converter's dependencies (numpy, onnx). If the system has no libc++, put one
# in LD_LIBRARY_PATH. Needs g++ and a JDK. SANITIZE=1 builds the native code with ASan.

set -euo pipefail

: "${QNN_SDK_ROOT:?set it to the QAIRT SDK that fetch-qnn-sdk.sh used}"
PY="${QAIRT_PY:-python3}"
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
CPP="$REPO/qnnkit/src/main/cpp"
JDK="$(dirname "$(dirname "$(readlink -f "$(command -v javac)")")")"
X86="$QNN_SDK_ROOT/lib/x86_64-linux-clang"
export LD_LIBRARY_PATH="$X86:${LD_LIBRARY_PATH:-}" PYTHONPATH="$QNN_SDK_ROOT/lib/python"
W="$(mktemp -d)"
trap 'rm -rf "$W"' EXIT
mkdir -p "$W"/{a,b,libs,obj,java}

echo "== models"
pids=()
"$PY" "$HERE/make_models.py" "$W"
for t in a b; do
  mv "$W/$t.onnx" "$W/$t/tiny.onnx"
  "$PY" "$QNN_SDK_ROOT/bin/x86_64-linux-clang/qairt-converter" --input_network "$W/$t/tiny.onnx" \
    --output_path "$W/$t/tiny.dlc" > "$W/$t.log" 2>&1 || { tail -20 "$W/$t.log"; exit 1; } &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done

echo "== build"
SAN=(); [ -z "${SANITIZE:-}" ] || SAN=(-fsanitize=address -g)
export CXXARGS="-std=c++17 -w -O1 -fPIC ${SAN[*]:-} -I$HERE/include -I$JDK/include -I$JDK/include/linux \
  -I$CPP/include -I$CPP/include/QNN -I$CPP/include/QNN/HTP -I$CPP/qnn -I$CPP/qnn/Log -I$CPP/qnn/Utils \
  -I$CPP/qnn/WrapperUtils -I$CPP/qnn/PAL/include" OBJ="$W/obj"
printf '%s\n' "$CPP"/*.cpp "$CPP"/qnn/{Utils,WrapperUtils,Log}/*.cpp "$CPP"/qnn/PAL/src/{linux,common}/*.cpp |
  xargs -P 8 -I{} sh -c 'g++ $CXXARGS -c "$1" -o "$OBJ/$(echo "$1" | tr / _).o"' _ {}
g++ -shared "${SAN[@]}" -o "$W/libs/libqnnkit.so" "$W"/obj/*.o -ldl -lpthread
for l in Htp System ModelDlc; do ln -s "$X86/libQnn$l.so" "$W/libs/"; done
find "$HERE/stubs" "$HERE/test" "$REPO/qnnkit/src/main/java" -name '*.java' > "$W/sources"
javac -d "$W/java" "@$W/sources"

echo "== test"
[ -z "${SANITIZE:-}" ] || export LD_PRELOAD="$(g++ -print-file-name=libasan.so)" \
  ASAN_OPTIONS="handle_segv=0:detect_leaks=0:alloc_dealloc_mismatch=0"
timeout -k 5 300 java -Xcheck:jni -Djava.library.path="$W/libs" -cp "$W/java" io.qnnkit.HostSimTest "$W" "$@" > "$W/out" 2> "$W/err" ||
  { grep -E '^(PASS|FAIL|ALL|[0-9]+ FAILED|  )' "$W/out" || true; grep -vE 'stage:|^$' "$W/err" | tail -40; exit 1; }
grep -E '^(PASS|FAIL|ALL|     )' "$W/out"

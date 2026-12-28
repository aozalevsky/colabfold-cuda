#!/bin/bash
# dev/fastbuild/selftest.sh [--full [build.sh's arguments for af3, e.g. --archs=89]]: what dev/fastbuild/ rests on,
# checked. Needs nvcc, g++ and LLVM's opt (CFW_OPT) on the PATH and no GPU. Exits 1 if a check fails.
#
# The fast part (its last line says how long it took; a fixture of two units and two headers in a temp directory,
# its own cache):
#   1. cicc's front end alone (cw_frontend.sh, the call cw_stages.sh makes) exits 0, writes bitcode and a stub.c that
#      ends with its registration call, and its .gpu, .stub.c and .c are the files `nvcc -v --keep` leaves for the
#      unit; opt reads the bitcode (cw_irkey.sh). And every way nvcc has of asking for device debug or line
#      information is seen on its cicc and ptxas lines (cw_lineinfo), and host debug and dependency options on its
#      gcc lines (cw_hostopt), so that such a compile is not cached.
#   2. the fixture through fastbuild.sh, one edit at a time, read from the tool's log. The device code has locals,
#      local enums, parameter packs, a local struct, a lambda, static tables, a string and a NaN.
#      Must HIT, with no new PTX in the device cache - and verify: the objects are the plain nvcc call's:
#        two host lines added ABOVE all of that device code
#        a host function added at the END of each unit
#      Must MISS, each with a PTX that was not in the device cache before:
#        the initialiser of a __constant__, the value of a local enum's enumerator, [[likely]] to [[unlikely]],
#        the sign of a NaN in a table, one letter of a string, __grid_constant__ taken off a kernel parameter,
#        __maxnreg__(32) to (64) on a kernel
#        --use_fast_math taken off the compile: an option of the back end, which is not in the IR (the IR hash is
#        printed for both) and is in the key as nvcc's cicc line
#      Line information: with -lineinfo a host line above the device code changes the PTX (shown with nvcc --keep,
#      beside the same edit without -lineinfo, which does not); through the tool such a compile is passed to the
#      plain nvcc call and nothing is keyed or stored, also with the option in NVCC_APPEND_FLAGS - and a verify of
#      that build, which can compare nothing, exits 3.
#      What is not on the list of arguments (cw_gate.sh; each compared with the plain build's objects):
#        a second architecture from NVCC_APPEND_FLAGS, an options file (-optf) whose content changes, an option for
#        the assembler (-Xcompiler -Xassembler,--defsym=...) with CFW_PARHOST=1: passed to the plain call, nothing
#        stored
#      And a header edited while its unit is compiled: the object stored is the one of the source that was hashed.
#      And: nothing changed (both units from the object cache); a device edit in a header only a.cu includes (a.cu
#      compiled, b.cu copied); CFW_PARHOST=1; the front end raced against cicc as in a real build (everywhere else
#      here it is waited for, the units being tiny); the front end stopped at its time limit (no key, nothing
#      stored); no opt, an opt that fails, and CFW_FE_OPTS=--device-syntax-only (no key, nothing stored, CFW_PARHOST
#      all the same); a compile that fails (nvcc's exit status and stderr, nothing stored); a verify with a unit
#      that the cache does not hold (exit 3); two compiles with other defines and one output file at once (each
#      cache entry holds the object of its own key); damaged cache entries; an output that is a symbolic link and
#      DEPENDENCIES_OUTPUT (the plain call; the tool's own calls add no rule to the file); Ctrl-C to a build
#      whose compile is a background job, as build.sh's are (nothing left, written or stored; and the stages get
#      the caller's LC_CTYPE, set or not, where cw.sh starts itself again through python3); the two other lines
#      build.sh has for one card (-arch=sm_NN, and one -gencode for a card like 90a; the fixture's line is the one
#      of build.sh --archs=NN); an nvcc that does not stand in a toolkit (the plain build, and verify exits 2); no
#      namespaces (an unshare that fails).
#      After each of the edits, verify. A host function as the FIRST line of a unit is reported, not judged: a miss
#      with CUDA 12.8 (nvcc's module id).
#      verify compiles each unit with the plain nvcc call and compares with the cached object; it stores nothing.
#      The fixture's stub.c names its own path, as a large unit's does, so verify also holds the temp directory out
#      of the object.
#      CFW_NS=none bash dev/fastbuild/selftest.sh runs all of it as on a machine without namespaces.
# --full (in THIS checkout, whose sources it edits and restores; the cache is CFW_CACHE or the default; a quarter of
# an hour, with SELFTEST_PARHOST=1 eleven minutes more, with SELFTEST_DEFINE six):
#   3. the tree as it is, and again with nothing changed (every unit from the object cache); with
#      SELFTEST_DEFINE=NAME=VALUE, a build with --define of a switch at its default value (every unit compiled
#      again, af3.cu with its device code from the cache) and one without it again (every unit from the object
#      cache; the time is build.sh's g++ parts); then a device edit at the end of a header that only one unit
#      includes (SELFTEST_HEADER, default af3/src/triout8g.cuh, which only fp8pair.cu includes): the units that
#      were compiled, from the log - that one.
#   4. a host function added at the end of af3/src/af3.cu: af3.cu is compiled with its device code from the cache.
#   5. CFW_MODE=verify on that tree: every object, the one built through the device cache too, equals the plain
#      nvcc call's - as many compared as the first build compiled, 0 mismatched, exit 0.
#   6. SELFTEST_PARHOST=1: a kernel added to af3/src/af3.cu with CFW_PARHOST=1 (host compile beside the device
#      compile), and verify again.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; top="$(cd "$here/../.." && pwd)"
command -v nvcc > /dev/null || { echo "selftest: nvcc is not on the PATH" >&2; exit 2; }
optbin=$(command -v "${CFW_OPT:-opt}" 2> /dev/null) || { echo "selftest: no opt (CFW_OPT) here: the device cache, which most of this tests, needs LLVM's opt" >&2; exit 2; }
A=${SELFTEST_ARCH:-89}; bad=0; T0=$(date +%s)
ok() { echo "  ok    $*"; }
no() { echo "  FAIL  $*"; bad=$((bad+1)); }
check() { local what=$1; shift; if "$@"; then ok "$what"; else no "$what"; fi; }
D="$(mktemp -d "${TMPDIR:-/tmp}/cfw-selftest.XXXXXX")" || exit 2
restore() { :; }
trap 'restore; rm -rf "$D"' EXIT
log=$D/log
n() { grep -c -E "^($1) " "$log" || true; }                                  # log lines of a kind
units() { grep -E "^($1) " "$log" | awk '{print $2}' | sort | tr '\n' ' ' | sed 's/ $//'; }

# ---------------------------------------------------------------- the fixture
cat > "$D/common.cuh" <<'EOF'
#pragma once
#include <cuda_runtime.h>
static __constant__ float kScale[2] = {2.0f, 0.5f};
static __constant__ float kNan[4] = { __builtin_nanf(""), 1.0f, 2.0f, 3.0f };
static __constant__ char kMsg[] = "fastbuild selftest";
struct GridP { float s[8]; int n; };
__device__ int nearGrid(int x) {
  enum { NX = 4, NY = 8 };
  enum Mode { FAST, SLOW };
  enum class Deep : int { LO = 1, HI = 2 };
  struct Cell { int a, b; };
  Cell c = { x & (NX - 1), x & (NY - 1) };
  Mode m = (c.a > 2) ? FAST : SLOW;
  auto f = [](int v) { return v * 3; };
  static const int T[4] = { 1, 2, 3, 4 };
  return f(c.a) + c.b + (m == FAST ? T[c.a] : (int)Deep::HI) + kMsg[c.a];
}
__device__ __noinline__ int pickL(int i) {
  int s = 0;
  if (i > 3) [[likely]] { for (int k = 0; k < i; k++) s += k * k; } else { s = i * 5; }
  return s;
}
template <class... M> __device__ __forceinline__ int sumAll(const M*... m) { return (0 + ... + *m); }
template <class... A> __device__ int scale(int k, A... a) { int t[] = { (a * k)... }; int s = 0; for (int v : t) s += v; return s; }
template <int S> __global__ void addK(float* a, const float* b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) a[i] += S * kScale[i & 1] * b[i] + kNan[i & 3] + nearGrid(i) + pickL(i) + sumAll(a + i, b + i) + scale(3, n, i);
}
__global__ void gridK(const __grid_constant__ GridP p, float* a) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < p.n) a[i] += p.s[i & 7];
}
EOF
cat > "$D/only_a.cuh" <<'EOF'
#pragma once
__global__ void __maxnreg__(32) onlyAK(float* a, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) a[i] = a[i] * 2.0f + 1.0f;
}
EOF
cat > "$D/a.cu" <<'EOF'
#include "common.cuh"
#include "only_a.cuh"
void launchA(float* a, const float* b, int n, GridP p) { addK<2><<<(n + 255) / 256, 256>>>(a, b, n); onlyAK<<<(n + 255) / 256, 256>>>(a, n); gridK<<<4, 64>>>(p, a); }
EOF
cat > "$D/b.cu" <<'EOF'
#include "common.cuh"
void launchB(float* a, const float* b, int n, GridP p) { addK<3><<<(n + 255) / 256, 256>>>(a, b, n); gridK<<<4, 64>>>(p, a); }
EOF
# (the fixture's build: build.sh's nvcc line. $D/arch holds what build.sh --archs=NN passes for one card - --threads 0,
#  the card's -gencode and the PTX entry of the same card -, and in two cases below what it passes when it asks the
#  machine: -arch=sm_NN, or one -gencode for a card like 90a; $D/flags holds the rest)
cat > "$D/build.sh" <<EOF
#!/bin/bash
cd "$D" || exit 1
split=(); [[ "\$(ptxas --help 2>&1)" == *--split-compile* ]] && split=(-Xptxas --split-compile=0)
for u in a b; do
  nvcc -O1 -std=c++17 \$(cat "$D/arch") "\${split[@]}" --default-stream per-thread \$(cat "$D/flags") -c "$D/\$u.cu" -o "$D/\$u.o" || exit \$?
done
EOF
archs="--threads 0 -gencode arch=compute_$A,code=sm_$A -gencode arch=compute_$A,code=compute_$A"
echo "--use_fast_math" > "$D/flags"; echo "$archs" > "$D/arch"
cache=$D/cache
# (RACE=1: the front end raced against cicc + ptxas, as in a real build; here it is waited for, the units being tiny)
fb() { CFW_CACHE="$cache" CFW_LOG="$log" CFW_BUILD="$D/build.sh" CFW_FE_RACE=${RACE:-0} bash "$here/fastbuild.sh" > "$D/fb.out" 2>&1; }
# the two objects, with the PID digits of nvcc's temp names blanked, and whether they are the plain build's (run with
# the same environment, given as NAME=value arguments)
objs() { local u; for u in a b; do LC_ALL=C sed -E 's/tmpxft_[0-9a-f]{8}_/tmpxft_00000000_/g' "$D/$u.o" | sha256sum | cut -c1-12; done | tr '\n' ' '; }
asplain() { local o; o=$(objs); rm -f "$D/a.o" "$D/b.o"; env "$@" bash "$D/build.sh" > "$D/plain.out" 2>&1 && [ "$o" = "$(objs)" ]; }
entries() { ls "$cache"/??/*.meta 2> /dev/null | wc -l; }                               # objects in the object cache
ptxs() { sed -n 's/^ptx //p' "$cache"/dev/*/*.meta 2> /dev/null | sort -u | wc -l; }      # distinct PTX files in the device cache
verify() { CFW_MODE=verify fb; check "  verify: $(n VERIFY-OK) objects equal the plain nvcc call's, $(n VERIFY-MISMATCH) mismatched" [ "$(n VERIFY-OK)" = 2 -a "$(n VERIFY-MISMATCH)" = 0 ]; }

# ---------------------------------------------------------------- 1. the front end alone
echo "1. cicc's front end alone against nvcc -v --keep (sm_$A)"
( cd "$D" && mkdir -p keep && nvcc -O1 -std=c++17 -arch=sm_$A -c a.cu -o keep.o -v --keep --keep-dir keep > v.txt 2>&1 ) || no "nvcc -v --keep failed: $(tail -n 3 "$D/v.txt")"
. "$here/cw_frontend.sh"
CICC='^#\$ ("\$CICC_PATH/cicc"|cicc) '
c=$(grep -E "$CICC" "$D/v.txt" | head -n 1 | sed 's/^#\$ //'); fe=$(cw_frontend "$c" fe.bc)
# (run in a second directory with the same relative file names, as cw_stages.sh runs it in a second temp directory:
#  the stub.c holds the names it was given)
mkdir -p "$D/fe/keep" && cp "$D"/keep/*.cpp1.ii "$D"/keep/*.module_id "$D/fe/keep/" 2> /dev/null
( cd "$D/fe" && while IFS= read -r l; do l=${l#'#$ '}; [[ $l =~ ^([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] && export "${BASH_REMATCH[1]}=${BASH_REMATCH[2]}"; done < <(grep -E '^#\$ [A-Za-z_][A-Za-z0-9_]*=' ../v.txt)
  t0=$(date +%s%N); eval "$fe" > fe.out 2>&1; echo "$? $(( ($(date +%s%N)-t0)/1000000 ))" > fe.rc )
read -r rc ms < "$D/fe/fe.rc"
check "front end alone (cicc -lgenfe --emit-llvm-bc${CFW_FE_OPTS:+ $CFW_FE_OPTS}): exit $rc in $ms ms, bitcode $(stat -c %s "$D/fe/fe.bc" 2> /dev/null || echo 0) bytes" [ "$rc" = 0 -a "$(head -c 2 "$D/fe/fe.bc" 2> /dev/null)" = BC ]
check "its stub.c ends with the registration call (and names its own path $(grep -c 'a\.cudafe1\.stub\.c"' "$D/keep/a.cudafe1.stub.c") times, as a large unit's does)" grep -q '__cudaRegisterBinary' <(tail -n 5 "$D/fe/keep/a.cudafe1.stub.c" 2> /dev/null)
for f in a.cudafe1.gpu a.cudafe1.stub.c a.cudafe1.c; do
  check "$f ($(stat -c %s "$D/fe/keep/$f" 2> /dev/null || echo 0) bytes) is the file nvcc keeps" cmp -s "$D/fe/keep/$f" "$D/keep/$f"
  cmp -s "$D/fe/keep/$f" "$D/keep/$f" || diff "$D/fe/keep/$f" "$D/keep/$f" | head -n 6 | cut -c1-200
done
ir=$(bash "$here/cw_irkey.sh" "$D/fe/fe.bc" "$optbin")
check "$optbin ($("$optbin" --version 2> /dev/null | grep -o -m 1 'LLVM version [0-9.]*')) reads that bitcode: cw_irkey.sh ${ir:0:16}" [ ${#ir} = 64 ]
# (an opt that fails, one that exits 0 and writes nothing, one that exits 0 and writes something else: no hash)
printf '#!/bin/sh\n[ "$1" = --version ] && { echo "LLVM version 0.0.0"; exit 0; }\nexit 1\n' > "$D/opt-fails"; printf '#!/bin/sh\nexit 0\n' > "$D/opt-silent"
printf '#!/bin/sh\nwhile [ $# -gt 1 ]; do [ "$1" = -o ] && echo "not bitcode" > "$2"; shift; done\nexit 0\n' > "$D/opt-other"; chmod +x "$D"/opt-*
nohash() { local h; h=$(bash "$here/cw_irkey.sh" "$@"); [ $? = 1 ] && [ -z "$h" ]; }
for o in opt-fails opt-silent opt-other; do check "cw_irkey.sh with an opt that $(case $o in opt-fails) echo "exits 1" ;; opt-silent) echo "exits 0 and writes nothing" ;; *) echo "exits 0 and writes no bitcode" ;; esac): exit 1, no hash" nohash "$D/fe/fe.bc" "$D/$o"; done
check "cw_irkey.sh on a file that is not bitcode: exit 1, no hash" nohash "$D/a.cu" "$optbin"
# (debug and line information, as nvcc puts them on its cicc and ptxas lines)
lines() { local l; l=$( cd "$D" && nvcc --dryrun -O1 -std=c++17 -arch=sm_$A "$@" -c a.cu -o x.o 2>&1 ); LC=$(grep -E "$CICC" <<< "$l" | sed 's/^#\$ //'); LP=$(grep -E '^#\$ ptxas ' <<< "$l" | sed 's/^#\$ //'); LH=$(grep -E '^#\$ gcc .* -c ' <<< "$l" | sed 's/^#\$ //'); [ -n "$LC" ] && [ -n "$LH" ]; }
nolines() { ! cw_lineinfo "$LC" "$LP"; }
hostok() { cw_safe "$LH" && cw_hostopt "$LH" > /dev/null; }
nohost() { ! cw_hostopt "$LH" > /dev/null; }
lines; check "a plain compile: no debug or line information on nvcc's cicc and ptxas lines, and a gcc line that can be cached" eval 'nolines && hostok'
for o in -G --device-debug -lineinfo --generate-line-info "-Xcicc -g" "-Xcicc -generate-line-info" "-Xptxas --generate-line-info"; do
  lines $o; check "nvcc $o: seen on its cicc or ptxas line ($(grep -o -E -- ' (-g|--debug_mode|--?generate-line-info) ' <<< "$LC  $LP " | sort -u | tr -s ' \n' ' ' | sed 's/^ //; s/ $//'))" cw_lineinfo "$LC" "$LP"
done
for o in -g "-Xcompiler -g3" "-Xcompiler -MMD" "-Xcompiler -Xassembler,-g"; do
  lines $o; check "nvcc $o: seen on its gcc line (\"$(cw_hostopt "$LH" | cut -c1-60)\")" nohost
done
lines -Xcompiler -Xassembler,--defsym=selftest_sym=1; check "nvcc -Xcompiler -Xassembler,--defsym=selftest_sym=1: a gcc line that can be cached" hostok

# ---------------------------------------------------------------- 2. the fixture through the tool
echo "2. two units through fastbuild.sh"
fb; grep -q '^fastbuild: mode use' "$D/fb.out" || { no "fastbuild.sh did not wrap the build here: $(head -n 2 "$D/fb.out" | tr '\n' ' ')"; echo "selftest: $bad failed"; exit 1; }
grep -E '^fastbuild: (namespaces|device cache)' "$D/fb.out" | cut -c1-150 | sed 's/^/        /'
check "first build: compiled [$(units MISS)], device code stored for [$(units DEV-MISS)]" [ "$(n MISS)" = 2 -a "$(n DEV-MISS)" = 2 ]
fb; check "nothing changed: from the object cache [$(units HIT)], compiled [$(units MISS)]" [ "$(n HIT)" = 2 -a "$(n MISS)" = 0 ]
sed -i 's/\* 2\.0f + 1\.0f/* 2.0f + 3.0f/' "$D/only_a.cuh"
fb; check "device edit in only_a.cuh: compiled [$(units MISS)], device miss [$(units DEV-MISS)], object cache [$(units HIT)]" [ "$(units MISS)" = a.cu -a "$(units DEV-MISS)" = a.cu -a "$(units HIT)" = b.cu ]
# --- must hit
hit() { # what was done
  fb; check "$1: compiled [$(units MISS)], device HIT [$(units DEV-HIT)], device miss [$(units 'DEV-MISS|DEV-NOKEY|DEV-NOSTORE')]; PTX files in the device cache $p1 before, $(ptxs) now" [ "$(n MISS)" = 2 -a "$(n DEV-HIT)" = 2 -a "$(n 'DEV-MISS|DEV-NOKEY|DEV-NOSTORE')" = 0 -a "$(ptxs)" = "$p1" ]
}
p1=$(ptxs)
sed -i 's|^__device__ int nearGrid|inline int selftestHostA(int x) { return x + 1; }\n// (a comment line)\n&|' "$D/common.cuh"
hit "two host lines above the device code (local enums, packs, lambda, kernels)"
verify
for u in a b; do echo "int selftestTail_$u(int x) { return x + 1; }" >> "$D/$u.cu"; done
hit "a host function at the end of each unit"
verify
# --- must miss: each a PTX that the device cache did not hold
miss() { # sed expression, file, units that must be compiled, what it is
  local p=$(ptxs) k; k=$(wc -w <<< "$3"); sed -i "$1" "$D/$2"
  fb; check "$4: compiled [$(units MISS)], device miss [$(units DEV-MISS)], device hit [$(units DEV-HIT)]; new PTX $(( $(ptxs) - p )) (PTX files $p before, $(ptxs) now)" [ "$(units MISS)" = "$3" -a "$(units DEV-MISS)" = "$3" -a "$(n DEV-HIT)" = 0 -a "$(ptxs)" = $((p + k)) ]
}
miss 's/{2\.0f, 0\.5f}/{2.0f, 0.25f}/' common.cuh "a.cu b.cu" "the initialiser of a __constant__"
miss 's/NX = 4/NX = 2/' common.cuh "a.cu b.cu" "the value of an enumerator of a local enum"
miss 's/\[\[likely\]\]/[[unlikely]]/' common.cuh "a.cu b.cu" "[[likely]] to [[unlikely]]"
miss 's/{ __builtin_nanf/{ -__builtin_nanf/' common.cuh "a.cu b.cu" "the sign of a NaN in a __constant__ table"
miss 's/fastbuild selftest"/fastbuild selfTest"/' common.cuh "a.cu b.cu" "one letter of a string"
miss 's/const __grid_constant__ GridP p/const GridP p/' common.cuh "a.cu b.cu" "__grid_constant__ taken off a kernel parameter"
miss 's/__maxnreg__(32)/__maxnreg__(64)/' only_a.cuh "a.cu" "__maxnreg__(32) to (64)"
verify
# --- line information: the PTX then holds positions, and such a compile gets no key
ptxof() { local d=$D/$1; shift; rm -rf "$d"; mkdir -p "$d" && ( cd "$D" && nvcc -O1 -std=c++17 -arch=sm_$A --use_fast_math "$@" -c a.cu -o "$d/a.o" --keep --keep-dir "$d" > "$d/out" 2>&1 ) && sha256sum < "$d/a.ptx" | cut -c1-12; }
n1=$(ptxof k1); l1=$(ptxof k2 -lineinfo)
sed -i 's|^__device__ __noinline__ int pickL|inline int selftestHostC(int x) { return x + 3; }\n&|' "$D/common.cuh"
n2=$(ptxof k3); l2=$(ptxof k4 -lineinfo)
check "a host line above device code: a.cu's PTX without -lineinfo $n1 and $n2 (the same), with -lineinfo $l1 and $l2 (another; $(grep -c '^[[:space:]]*\.loc' "$D/k4/a.ptx" 2> /dev/null) .loc lines)" [ -n "$n1" -a "$n1" = "$n2" -a -n "$l1" -a "$l1" != "$l2" ]
p=$(ptxs); echo "--use_fast_math -lineinfo" > "$D/flags"
fb; check "  through the tool with -lineinfo: by the plain nvcc call [$(units PASS)] (\"$(grep -m 1 '^PASS' "$log" | sed -E 's/^[^(]*\(//; s/\)$//')\"), cached or keyed [$(units 'MISS|HIT|DEV-MISS|DEV-HIT')], PTX files in the device cache $p before, $(ptxs) now" [ "$(n PASS)" = 2 -a "$(n 'MISS|HIT|DEV-MISS|DEV-HIT|DEV-NOKEY')" = 0 -a "$(ptxs)" = "$p" ]
# (and when the option is no argument of the call - nvcc reads NVCC_APPEND_FLAGS - the stages see it on the cicc line)
echo "--use_fast_math" > "$D/flags"
NVCC_APPEND_FLAGS=-lineinfo lines; check "  NVCC_APPEND_FLAGS=-lineinfo is seen on nvcc's cicc or ptxas line" cw_lineinfo "$LC" "$LP"
e=$(entries); NVCC_APPEND_FLAGS=-lineinfo fb; check "  through the tool with NVCC_APPEND_FLAGS=-lineinfo: by the plain nvcc call [$(units PASS)], cached or keyed [$(units 'MISS|HIT|DEV-MISS|DEV-HIT')], objects in the cache $e before, $(entries) now" [ "$(n PASS)" = 2 -a "$(n 'MISS|HIT|DEV-MISS|DEV-HIT|DEV-NOKEY')" = 0 -a "$(ptxs)" = "$p" -a "$(entries)" = "$e" ]
check "  and its objects are the plain build's" asplain NVCC_APPEND_FLAGS=-lineinfo
NVCC_APPEND_FLAGS=-lineinfo CFW_MODE=verify fb; vrc=$?; check "  a verify that can compare nothing (every unit by the plain call alone) exits $vrc and says so (\"$(grep -o -m 1 'verify compared NOTHING' "$D/fb.out")\")" [ $vrc = 3 -a "$(grep -c 'verify compared NOTHING' "$D/fb.out")" = 1 ]
# --- the back end's options: not in the IR, in the key as nvcc's cicc line
irs() { sed -n -E 's/^DEV-(HIT|MISS) ([^ ]+) .* ir=([0-9a-f]+).*/\2=\3/p' "$log" | sort | tr '\n' ' ' | sed 's/ $//'; }
echo "--use_fast_math" > "$D/flags"; p1=$(ptxs)
hit "that host line, without -lineinfo"; i1=$(irs)
p=$(ptxs); : > "$D/flags"
fb; i2=$(irs); check "--use_fast_math taken off: compiled [$(units MISS)], device miss [$(units DEV-MISS)], device hit [$(units DEV-HIT)]; new PTX $(( $(ptxs) - p )); IR hash with it [$i1], without [$i2]: $([ -n "$i1" ] && [ "$i1" = "$i2" ] && echo "the same - the key differs by the cicc line" || echo "another")" [ "$(n MISS)" = 2 -a "$(n DEV-MISS)" = 2 -a "$(n DEV-HIT)" = 0 -a "$(ptxs)" = $((p + 2)) ]
verify
echo "--use_fast_math" > "$D/flags"
sed -i '1i int selftestFirstB(int x) { return x + 1; }' "$D/b.cu"
fb; echo "        a host function as the first line of b.cu: device miss [$(units DEV-MISS)], device hit [$(units DEV-HIT)] (a miss is nvcc's module id: fastbuild.sh, limits)"
# --- what the arguments do not show, and the dry run does
B=$([ "$A" = 80 ] && echo 75 || echo 80); x="NVCC_APPEND_FLAGS=-gencode arch=compute_$B,code=sm_$B"
e=$(entries); NVCC_APPEND_FLAGS="-gencode arch=compute_$B,code=sm_$B" fb
check "a second architecture (sm_$B) from NVCC_APPEND_FLAGS: by the plain nvcc call [$(units PASS)] (\"$(grep -m 1 '^PASS' "$log" | sed -E 's/^[^(]*\(//; s/:.*//')\"), objects in the cache $e before, $(entries) now" [ "$(n PASS)" = 2 -a "$(n 'MISS|HIT')" = 0 -a "$(entries)" = "$e" ]
check "  and its objects are the plain build's (both architectures in them)" asplain "$x"
fb; check "  without it again: from the object cache [$(units HIT)], and the objects are the plain build's" eval '[ "$(n HIT)" = 2 ] && asplain'
echo "--use_fast_math" > "$D/opts"; echo "-optf $D/opts" > "$D/flags"; e=$(entries)
fb; check "an options file (-optf, with --use_fast_math in it): by the plain nvcc call [$(units PASS)] (\"$(grep -m 1 '^PASS' "$log" | sed -E 's/^[^(]*\(//; s/:.*//')\"), from the object cache [$(units HIT)]" [ "$(n PASS)" = 2 -a "$(n 'HIT|MISS')" = 0 ]
check "  and its objects are the plain build's" asplain
echo "-DSELFTEST_UNUSED=1" > "$D/opts"
fb; check "  the file changed to a -D, the arguments the same: by the plain nvcc call [$(units PASS)], from the object cache [$(units HIT)], objects in the cache $e before, $(entries) now" [ "$(n PASS)" = 2 -a "$(n 'HIT|MISS')" = 0 -a "$(entries)" = "$e" ]
check "  and its objects are the plain build's" asplain
echo "--use_fast_math" > "$D/flags"
# (a header edited while its unit is compiled: s1 is what the build starts from, s2 what a watcher puts there as soon
#  as the unit's cudafe++ has started, which is after its two preprocess runs; what is stored must be the object of
#  what was hashed, s1's)
sed -i 's/\* 2\.0f + 3\.0f/* 2.0f + 4.0f/' "$D/only_a.cuh"; cp "$D/only_a.cuh" "$D/s1.cuh"; sed 's/2\.0f + 4\.0f/2.0f + 5.0f/' "$D/s1.cuh" > "$D/s2.cuh"; mkdir -p "$D/tmp"
( for i in $(seq 1 6000); do if ls "$D"/tmp/cfw.*/w/o.1 > /dev/null 2>&1; then cp "$D/s2.cuh" "$D/only_a.cuh"; touch "$D/edited"; break; fi; sleep 0.01; done ) & w=$!
TMPDIR="$D/tmp" fb; wait $w
check "a header edited while a.cu was compiled (after its preprocess, when its cudafe++ had started): compiled [$(units MISS)]" [ -f "$D/edited" -a "$(units MISS)" = a.cu ]
cp "$D/s1.cuh" "$D/only_a.cuh"; fb; check "  the header as it was before the edit: from the object cache [$(units HIT)], compiled [$(units MISS)], and the objects are the plain build's" eval '[ "$(units HIT)" = "a.cu b.cu" ] && asplain'
cp "$D/s2.cuh" "$D/only_a.cuh"; fb; check "  the header as edited: from the object cache [$(units HIT)], compiled [$(units MISS)], and the objects are the plain build's" eval '[ "$(units MISS)" = a.cu ] && asplain'
check "  no temp directory of a compile is left ($(ls "$D/tmp" | wc -l) entries)" [ "$(ls "$D/tmp" | wc -l)" = 0 ]
# --- the other ways through the tool
sed -i 's/a\[i\] += S \*/a[i] -= S */' "$D/common.cuh"
CFW_PARHOST=1 fb; check "device edit with CFW_PARHOST=1: host compile beside the device compile for $(grep -c '^STAGED .*beside the device compile' "$log") of $(n MISS) units" [ "$(grep -c '^STAGED .*beside the device compile' "$log")" = 2 ]
verify
sed -i 's/a\[i\] -= S \*/a[i] += 2 * S */' "$D/common.cuh"; echo "--use_fast_math -Xcompiler -Xassembler,--defsym=selftest_sym=1" > "$D/flags"
e=$(entries); CFW_PARHOST=1 fb; check "CFW_PARHOST=1 with an option for the assembler (-Xcompiler -Xassembler,--defsym=selftest_sym=1): by the plain nvcc call [$(units PASS)], the symbol in $(nm "$D/a.o" "$D/b.o" 2> /dev/null | grep -c 'selftest_sym') of 2 objects, objects in the cache $e before, $(entries) now" [ "$(n PASS)" = 2 -a "$(n 'HIT|MISS')" = 0 -a "$(nm "$D/a.o" "$D/b.o" 2> /dev/null | grep -c 'selftest_sym')" = 2 -a "$(entries)" = "$e" ]
check "  and its objects are the plain build's" asplain
echo "--use_fast_math" > "$D/flags"
sed -i 's/a\[i\] += 2 \* S \*/a[i] += 3 * S */' "$D/common.cuh"
RACE=1 fb; check "the front end raced against cicc + ptxas, as in a real build: compiled [$(units MISS)], device code stored for [$(units DEV-MISS)], too late for a key [$(units DEV-NOKEY)]" [ "$(n MISS)" = 2 -a "$(n 'DEV-MISS|DEV-NOKEY')" = 2 -a "$(n 'FALLBACK|DEV-NOSTORE')" = 0 ]
check "  and its objects are the plain build's" asplain
verify
cp "$D/a.cu" "$D/a.cu.good"; echo "int selftestBroken( { return 1; }" >> "$D/a.cu"; e=$(entries)
# (the same build with and without the tool: the exit status, which the fixture's build passes on, and stderr)
CFW_CACHE="$cache" CFW_LOG="$log" CFW_BUILD="$D/build.sh" CFW_FE_RACE=0 bash "$here/fastbuild.sh" > "$D/fb.out" 2> "$D/fb.err"; frc=$?
bash "$D/build.sh" > "$D/plain.out" 2> "$D/plain.err"; prc=$?
check "a compile that fails: exit $frc, plain nvcc's $prc; its stderr is plain nvcc's ($(wc -l < "$D/plain.err") lines: $(head -n 1 "$D/plain.err" | sed "s#$D/##" | cut -c1-60)); by the plain call [$(units FALLBACK)], objects in the cache $e before, $(entries) now" \
  eval '[ $frc = $prc -a $prc != 0 -a -s "$D/plain.err" -a "$(units FALLBACK)" = a.cu -a "$(entries)" = "$e" ] && cmp -s "$D/fb.err" "$D/plain.err"'
cp "$D/a.cu.good" "$D/a.cu"
# (a verify with one unit that the cache does not hold: not a pass)
sed -i 's/2\.0f + 5\.0f/2.0f + 6.0f/' "$D/only_a.cuh"
CFW_MODE=verify fb; vrc=$?; check "verify with a unit that is not in the cache: exit $vrc, compared [$(units VERIFY-OK)], not in the cache [$(units VERIFY-NEW)] (\"$(grep -o -m 1 'verify compared only [0-9]* of [0-9]* units' "$D/fb.out")\")" [ $vrc = 3 -a "$(units VERIFY-OK)" = b.cu -a "$(units VERIFY-NEW)" = a.cu ]
sed -i 's/{2\.0f, 0\.25f}/{2.0f, 0.125f}/' "$D/common.cuh"; p2=$(ptxs)
CFW_FE_TIMEOUT=0 CFW_PARHOST=1 fb; check "front end stopped at its time limit (CFW_FE_TIMEOUT=0, CFW_PARHOST=1): compiled [$(units MISS)], no device key for [$(units DEV-NOKEY)], host compile in nvcc's order, nothing stored ($p2 PTX files before, $(ptxs) now)" \
  [ "$(n MISS)" = 2 -a "$(n DEV-NOKEY)" = 2 -a "$(grep -c '^STAGED .*beside the device compile' "$log")" = 0 -a "$(ptxs)" = "$p2" ]
verify
# (no opt: a cache of its own, since opt is part of the key base)
cache=$D/cache-noopt; noopt() { CFW_OPT="$D/no-such-opt" "$@"; }
sed -i 's/{2\.0f, 0\.125f}/{2.0f, 0.0625f}/' "$D/common.cuh"
noopt fb; check "without opt: \"$(grep -m 1 '^fastbuild: device cache' "$D/fb.out" | cut -c12-60)...\"; compiled [$(units MISS)], no device key for [$(units DEV-NOKEY)] (\"$(grep -m 1 '^DEV-NOKEY' "$log" | sed -E 's/^[^(]*\(//; s/:.*//')\"), $(ptxs) PTX files stored" [ "$(n MISS)" = 2 -a "$(n DEV-NOKEY)" = 2 -a "$(ptxs)" = 0 ]
noopt verify
sed -i 's/{2\.0f, 0\.0625f}/{2.0f, 0.03125f}/' "$D/common.cuh"
sed -i 's/{2\.0f, 0\.03125f}/{2.0f, 0.015625f}/' "$D/common.cuh"
CFW_OPT="$D/opt-fails" fb; check "with an opt that cannot read the bitcode: compiled [$(units MISS)], no device key for [$(units DEV-NOKEY)] (\"$(grep -m 1 '^DEV-NOKEY' "$log" | sed -E 's/^[^(]*\(//; s/:.*//' | sed "s#$D/##")\"), $(ptxs) PTX files stored" [ "$(n MISS)" = 2 -a "$(n DEV-NOKEY)" = 2 -a "$(ptxs)" = 0 ]
CFW_OPT="$D/opt-fails" verify
sed -i 's/{2\.0f, 0\.015625f}/{2.0f, 0.03125f}/' "$D/common.cuh"
CFW_PARHOST=1 noopt fb; check "without opt, CFW_PARHOST=1: host compile beside the device compile for $(grep -c '^STAGED .*beside the device compile' "$log") of $(n MISS) units, no device key for [$(units DEV-NOKEY)]" [ "$(grep -c '^STAGED .*beside the device compile' "$log")" = 2 -a "$(n DEV-NOKEY)" = 2 ]
noopt verify
cache=$D/cache; p2=$(ptxs)
sed -i 's/{2\.0f, 0\.03125f}/{2.0f, 0.75f}/' "$D/common.cuh"
CFW_FE_OPTS=--device-syntax-only CFW_PARHOST=1 fb; check "CFW_FE_OPTS=--device-syntax-only, CFW_PARHOST=1: host compile beside the device compile for $(grep -c '^STAGED .*beside the device compile' "$log") of $(n MISS) units, no device key for [$(units DEV-NOKEY)], nothing stored ($p2 PTX files before, $(ptxs) now)" [ "$(grep -c '^STAGED .*beside the device compile' "$log")" = 2 -a "$(n DEV-NOKEY)" = 2 -a "$(ptxs)" = "$p2" ]
verify
# (the lines build.sh has for one card when it asks the machine: -arch=sm_NN, and one -gencode for a card like 90a)
for f in "-arch=sm_$A" "-gencode arch=compute_90a,code=sm_90a"; do
  echo "$f" > "$D/arch"
  fb; check "$f in place of --threads 0 and the two -gencode: compiled [$(units MISS)], device code compiled or from the cache for [$(units 'DEV-MISS|DEV-HIT')], by the plain call [$(units PASS)]" [ "$(n MISS)" = 2 -a "$(n 'DEV-MISS|DEV-HIT')" = 2 -a "$(n PASS)" = 0 ]
  check "  and its objects are the plain build's" asplain
  fb; check "  again: from the object cache [$(units HIT)]" [ "$(n HIT)" = 2 ]
done
echo "$archs" > "$D/arch"
# (every object in the cache gets a byte more: each is found out, compiled again and stored again)
for f in "$cache"/??/*.bin; do echo >> "$f"; done
fb; check "every cached object damaged: found out for [$(units BAD)], compiled [$(units MISS)], from the object cache $(n HIT)" [ "$(units BAD)" = "a.cu b.cu" -a "$(n MISS)" = 2 -a "$(n HIT)" = 0 ]
check "  and its objects are the plain build's" asplain
fb; check "  again: from the object cache [$(units HIT)]" [ "$(n HIT)" = 2 -a "$(n BAD)" = 0 ]
# (an output that is a symbolic link: nvcc writes through it, so that compile is nvcc's)
rm -f "$D/a.o"; ln -s "$D/a-real.o" "$D/a.o"
fb; check "the output a symbolic link: by the plain call [$(units PASS)] (\"$(grep -m 1 '^PASS' "$log" | sed -E 's/^[^(]*\(//; s/:.*//')\"), from the object cache [$(units HIT)], the link still a link and its target written" [ "$(units PASS)" = a.cu -a "$(units HIT)" = b.cu -a -L "$D/a.o" -a -s "$D/a-real.o" ]
rm -f "$D/a.o" "$D/a-real.o"
# (DEPENDENCIES_OUTPUT: such a compile is nvcc's, and the tool's own nvcc and gcc calls add no rule to the file)
rm -f "$D/dep1" "$D/dep2"; DEPENDENCIES_OUTPUT="$D/dep1" fb; pu=$(units PASS); DEPENDENCIES_OUTPUT="$D/dep2" bash "$D/build.sh" > /dev/null 2>&1
rules() { grep -c '^[^ ].*:' "$1" 2> /dev/null || true; }
check "DEPENDENCIES_OUTPUT set: by the plain call [$pu]; rules in the file $(rules "$D/dep1"), in a plain build's $(rules "$D/dep2")" [ "$pu" = "a.cu b.cu" -a "$(rules "$D/dep2")" -gt 0 -a "$(rules "$D/dep1")" = "$(rules "$D/dep2")" ]
# (Ctrl-C as a compile under build.sh gets it: started as a job of a job, where bash has SIGINT ignored, and the
#  signal sent to the process group while the stages run. Three seconds later nothing of the compile is left, and
#  nothing was written or stored; the same build then compiles and stores as always. The build has LANG, LC_ALL and
#  LC_CTYPE unset the first time and LC_CTYPE=C the second: python3, through which cw.sh starts itself again where
#  env has no --default-signal, would put LC_CTYPE=C.UTF-8 into the environment both times, and the stages of the
#  compile must be started with the caller's.)
mkdir -p "$D/sig" "$D/sigtmp" && printf '%s\n' '#include <cuda_runtime.h>' '#include <map>' '#include <string>' '#include <vector>' '#include <sstream>' \
  'std::string sigHost(const std::map<std::string, std::vector<int>>& m) { std::ostringstream o; for (auto& kv : m) o << kv.first << kv.second.size(); return o.str(); }' \
  '__global__ void sigK(float* a, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) a[i] *= 2.0f; }' > "$D/sig/s.cu"
cat > "$D/sig/build.sh" <<EOF
#!/bin/bash
cd "$D/sig" || exit 1
( { grep SigIgn: /proc/self/status > sigign; exec nvcc -O1 -std=c++17 -arch=sm_$A -c s.cu -o s.o; } & wait \$! ) &
wait \$!
EOF
# (setsid: a process group of its own to signal, with the build's shell as its leader, so that $! names the group)
sigenv=(env -u LANG -u LC_ALL -u LC_CTYPE TMPDIR="$D/sigtmp" CFW_CACHE="$D/cache-sig" CFW_LOG="$D/sig/log" CFW_BUILD="$D/sig/build.sh" CFW_FE_RACE=0)
# (until the stages of the build $sp run; and the LC_CTYPE that cw_stages.sh, in process group $1, was started with)
sigwait() { for i in $(seq 1 3000); do ls "$D"/sigtmp/cfw.*/w/o.1 > /dev/null 2>&1 && break; kill -0 $sp 2> /dev/null || break; sleep 0.02; done; }
stenv() {
  local p
  for p in $(ps -e -o pgid=,pid= | awk -v g="$1" '$1 == g {print $2}'); do
    if tr '\0' ' ' < /proc/$p/cmdline 2> /dev/null | grep -q 'cw_stages\.sh'; then tr '\0' '\n' < /proc/$p/environ 2> /dev/null | grep '^LC_CTYPE=' || echo "no LC_CTYPE"; return; fi
  done; echo "no stages seen"
}
"${sigenv[@]}" setsid bash "$here/fastbuild.sh" > "$D/sig/fb.out" 2>&1 & sp=$!
sigwait; e1=$(stenv $sp); kill -INT -- -$sp 2> /dev/null; wait $sp; src=$?; sleep 3
left=$(ps -e -o pgid= | awk -v g="$sp" '$1 == g' | wc -l); ign=$(sed -n 's/^SigIgn:[[:space:]]*//p' "$D/sig/sigign" 2> /dev/null)
check "SIGINT to the group of a build whose compile has it ignored (SigIgn ...${ign: -4}): build exit $src; 3 s later $left processes of it left, output $([ -e "$D/sig/s.o" ] && echo WRITTEN || echo "not written"), $(ls "$D"/cache-sig/??/*.meta 2> /dev/null | wc -l) objects stored, $(ls "$D/sigtmp" | wc -l) temp directories left" \
  eval '[ $src != 0 -a "$left" = 0 -a ! -e "$D/sig/s.o" -a "$(ls "$D"/cache-sig/??/*.meta 2> /dev/null | wc -l)" = 0 -a "$(ls "$D/sigtmp" | wc -l)" = 0 ] && (( 16#${ign: -1} & 2 ))'
"${sigenv[@]}" LC_CTYPE=C setsid bash "$here/fastbuild.sh" > "$D/sig/fb.out" 2>&1 & sp=$!
sigwait; e2=$(stenv $sp); wait $sp; src=$?
check "  the same build again, with LC_CTYPE=C: exit $src, compiled [$(grep -c '^MISS ' "$D/sig/log")], output written" [ $src = 0 -a -s "$D/sig/s.o" -a "$(grep -c '^MISS s.cu ' "$D/sig/log")" = 1 ]
check "  the stages were started with the caller's LC_CTYPE: with LANG, LC_ALL and LC_CTYPE unset \"$e1\", with LC_CTYPE=C \"$e2\"" [ "$e1" = "no LC_CTYPE" -a "$e2" = "LC_CTYPE=C" ]
# (two compiles with other keys and ONE output file, at once, 8 rounds: every cache entry must hold the object of
#  its own key - the unit carries its two defines in a string)
mkdir -p "$D/two" && printf '%s\n' '#include <cuda_runtime.h>' '#define STR2(x) #x' '#define STR(x) STR2(x)' 'extern const char vtag[]; const char vtag[] = "TAG_" STR(VV) "_" STR(RR);' \
  '__global__ void twoK(float* a, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) a[i] += VV; }' > "$D/two/c.cu"
cat > "$D/two/build.sh" <<EOF
#!/bin/bash
cd "$D/two" || exit 1
R=\$(cat round); rc=0
nvcc -O1 -std=c++17 -arch=sm_$A -DVV=1 -DRR=\$R -c c.cu -o c.o & p1=\$!
nvcc -O1 -std=c++17 -arch=sm_$A -DVV=2 -DRR=\$R -c c.cu -o c.o & p2=\$!
wait \$p1 || rc=1; wait \$p2 || rc=1; exit \$rc
EOF
tworc=0; for i in 1 2 3 4 5 6 7 8; do echo $i > "$D/two/round"; CFW_CACHE="$D/cache-two" CFW_LOG="$D/two/log" CFW_BUILD="$D/two/build.sh" CFW_FE_RACE=0 bash "$here/fastbuild.sh" > "$D/two/fb.out" 2>&1 || tworc=1; done
right=0; wrong=0
for m in "$D"/cache-two/??/*.meta; do
  v=$(grep -o -- '-DVV=[0-9]*' "$m" | cut -d= -f2); r=$(grep -o -- '-DRR=[0-9]*' "$m" | cut -d= -f2)
  if [ "$(strings -a "${m%.meta}.bin" 2> /dev/null | grep -o -m 1 'TAG_[0-9]*_[0-9]*')" = "TAG_${v}_${r}" ]; then right=$((right+1)); else wrong=$((wrong+1)); fi
done
check "two compiles with other defines and one output file at once, 8 rounds: $right cache entries hold the object of their own key, $wrong another's; in the last round compiled $(grep -c '^MISS ' "$D/two/log"), by the plain call $(grep -c '^PASS\|^FALLBACK' "$D/two/log")" [ $tworc = 0 -a $right = 16 -a $wrong = 0 ]
# (an nvcc that is a wrapper script outside any toolkit: the plain build and a line that says so; verify refuses)
mkdir -p "$D/wrap/bin" && printf '#!/bin/sh\nexec %s "$@"\n' "$(command -v nvcc)" > "$D/wrap/bin/nvcc" && chmod +x "$D/wrap/bin/nvcc"
rm -f "$D/a.o" "$D/b.o"; : > "$log"; PATH="$D/wrap/bin:$PATH" fb; frc=$?
check "an nvcc that does not stand in a toolkit: \"$(grep -m 1 -o 'does not stand in a toolkit.*' "$D/fb.out" | sed 's/ (no .*)//')\", exit $frc, both objects built, nothing through the tool" [ $frc = 0 -a -s "$D/a.o" -a -s "$D/b.o" -a "$(grep -c 'running the plain build' "$D/fb.out")" = 1 -a ! -s "$log" ]
PATH="$D/wrap/bin:$PATH" CFW_MODE=verify fb; vrc=$?; check "  verify with it: exit $vrc (\"$(grep -m 1 -o 'nothing can be compared' "$D/fb.out")\")" [ $vrc = 2 -a "$(grep -c 'nothing can be compared' "$D/fb.out")" = 1 ]
[ $bad = 0 ] || { echo "--- the tool's log of the last step:"; cat "$log"; tail -n 5 "$D/fb.out"; }
# (no namespaces, played by an unshare that fails, with a cache of its own: the same tool, device hits included)
mkdir -p "$D/nons" && printf '#!/bin/sh\nexit 1\n' > "$D/nons/unshare" && chmod +x "$D/nons/unshare"; cache=$D/cache-nons
nons() { CFW_NS=auto PATH="$D/nons:$PATH" fb; }
nons; check "without namespaces: \"$(grep -m 1 '^fastbuild: namespaces' "$D/fb.out" | cut -c12-70)...\"; compiled [$(units MISS)], device code stored for [$(units DEV-MISS)]" [ "$(grep -c '^fastbuild: namespaces: none' "$D/fb.out")" = 1 -a "$(n MISS)" = 2 -a "$(n DEV-MISS)" = 2 ]
sed -i 's|^template <int S> __global__|inline int selftestHostB(int x) { return x + 2; }\n&|' "$D/common.cuh"
nons; check "  a host line above the kernel: compiled [$(units MISS)], device HIT [$(units DEV-HIT)]" [ "$(n MISS)" = 2 -a "$(n DEV-HIT)" = 2 ]
CFW_MODE=verify nons; check "  verify: $(n VERIFY-OK) objects equal the plain nvcc call's with the PID digits blanked ($(grep -c '^VERIFY-OK .*PID digits blanked' "$log") compared so), $(n VERIFY-MISMATCH) mismatched" [ "$(n VERIFY-OK)" = 2 -a "$(n VERIFY-MISMATCH)" = 0 -a "$(grep -c '^VERIFY-OK .*PID digits blanked' "$log")" = 2 ]
[ $bad = 0 ] || { echo "--- the tool's log of the last step:"; cat "$log"; tail -n 5 "$D/fb.out"; }

# ---------------------------------------------------------------- --full: the real tree
if [ "${1:-}" = --full ]; then
  shift
  hdr=${SELFTEST_HEADER:-af3/src/triout8g.cuh}; want=${SELFTEST_UNIT:-fp8pair.cu}; export CFW_LOG=${CFW_LOG:-$D/full.log}; log=$CFW_LOG; units0=0
  [ -f "$top/$hdr" ] && [ -f "$top/af3/src/af3.cu" ] || { echo "selftest: no $hdr or af3/src/af3.cu in $top" >&2; exit 2; }
  cp -p "$top/$hdr" "$D/hdr.orig"; cp -p "$top/af3/src/af3.cu" "$D/af3.cu.orig"
  restore() { cp -p "$D/hdr.orig" "$top/$hdr"; cp -p "$D/af3.cu.orig" "$top/af3/src/af3.cu"; }
  # (build.sh compiles nothing when cf-af3 is up to date: its stamp is removed so that every step compiles)
  # (units0: the units of the first build, which stores them all - every later step is held to that number)
  full() { rm -f "$top/cf-af3.arch"; local t0; t0=$(date +%s); bash "$here/fastbuild.sh" af3 "$@" > "$D/full.out" 2>&1; frc=$?; fs=$(( $(date +%s) - t0 )); }
  fverify() { CFW_MODE=verify full "$@"; check "$fs s; exit $frc; $(n VERIFY-OK) of the $units0 objects equal the plain nvcc call's$(grep -q -m 1 'PID digits blanked' "$log" && echo " with the PID digits blanked"), $(n VERIFY-MISMATCH) mismatched, $(n VERIFY-NEW) not in the cache, $(n PASS) by the plain call alone" [ $frc = 0 -a "$units0" -gt 0 -a "$(n VERIFY-OK)" = "$units0" -a "$(n VERIFY-MISMATCH)" = 0 -a "$(n VERIFY-NEW)" = 0 ]; }
  echo "3. cf-af3 in $top: a device edit in $hdr"
  full "$@"; units0=$(n MISS); grep -E '^fastbuild: (namespaces|device cache)' "$D/full.out" | cut -c1-150 | sed 's/^/        /'
  check "the tree as it is: build.sh exit $frc in $fs s; from the object cache $(n HIT), compiled $(n MISS) (device code stored for $(n DEV-MISS), no device key for $(n 'DEV-NOKEY|DEV-NOSTORE')), by the plain call $(n PASS), fallbacks $(n FALLBACK); $(du -sm "${CFW_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/localfold-fastbuild}" 2> /dev/null | cut -f1) MB in the cache" [ $frc = 0 -a "$units0" -gt 0 -a "$(n 'HIT|PASS|FALLBACK')" = 0 ]
  grep -E '^(DEV-NOKEY|DEV-NOSTORE|PASS)' "$log" | sed -E 's/^([A-Z-]+) [^ ]+ \(([^:)]*).*/\1: \2/' | sort | uniq -c | sed 's/^/        /'
  grep -E '^(DEV-MISS|STAGED|MISS) af3.cu' "$log" | sed -E 's/ key=[0-9a-f]+//; s/^/        /'
  full "$@"; check "nothing changed (build.sh's stamp removed): $fs s; from the object cache $(n HIT), compiled $(n MISS)" [ $frc = 0 -a "$(n HIT)" = "$units0" -a "$(n MISS)" = 0 ]
  if [ -n "${SELFTEST_DEFINE:-}" ]; then
    full "$@" --define="$SELFTEST_DEFINE"; check "--define=$SELFTEST_DEFINE (device code as before): $fs s; from the object cache $(n HIT), compiled $(n MISS), device code from the cache for $(n DEV-HIT), compiled for $(n DEV-MISS), no device key for $(n 'DEV-NOKEY|DEV-NOSTORE'), by the plain call $(n PASS)" [ $frc = 0 -a "$(n HIT)" = 0 -a "$(n MISS)" = "$units0" -a "$(grep -c '^DEV-HIT af3.cu ' "$log")" = 1 ]
    grep -E '^(DEV-HIT|STAGED) af3.cu' "$log" | sed -E 's/ key=[0-9a-f]+//; s/^/        /'
    # (build.sh compiles its g++ parts again whenever the defines change, and those are not cached here)
    full "$@"; check "and without the define again: $fs s; from the object cache $(n HIT), compiled $(n MISS)" [ $frc = 0 -a "$(n HIT)" = "$units0" -a "$(n MISS)" = 0 ]
  fi
  printf '\n#ifndef LF_FASTBUILD_SELFTEST\n#define LF_FASTBUILD_SELFTEST 1\n__global__ void lfFastbuildSelftestK(float* p) { p[0] += 1.0f; }\n#endif\n' >> "$top/$hdr"
  full "$@"; check "kernel added at the end of $hdr: $fs s; compiled [$(units MISS)] (expected $want), device miss [$(units 'DEV-MISS|DEV-NOKEY')], device hit [$(units DEV-HIT)], from the object cache $(n HIT)" [ $frc = 0 -a "$(units MISS)" = "$want" -a "$(n DEV-HIT)" = 0 ]
  cp -p "$D/hdr.orig" "$top/$hdr"
  echo "4. a host function at the end of af3/src/af3.cu"
  { cat "$D/af3.cu.orig"; echo; echo 'int lfFastbuildSelftestHost(int x) { return x + 1; }'; } > "$top/af3/src/af3.cu"
  full "$@"; check "$fs s; compiled [$(units MISS)], device code from the cache for [$(units DEV-HIT)], device miss [$(units DEV-MISS)]" [ $frc = 0 -a "$(units MISS)" = af3.cu -a "$(units DEV-HIT)" = af3.cu ]
  grep -E '^(DEV-HIT|STAGED) af3.cu' "$log" | sed -E 's/ key=[0-9a-f]+//; s/^/        /'
  echo "5. CFW_MODE=verify on that tree"
  fverify "$@"
  if [ "${SELFTEST_PARHOST:-0}" = 1 ]; then
    echo "6. a kernel added at the end of af3/src/af3.cu, CFW_PARHOST=1"
    printf '\n__global__ void lfFastbuildSelftestK2(float* p) { p[0] += 2.0f; }\n' >> "$top/af3/src/af3.cu"
    CFW_PARHOST=1 full "$@"; check "$fs s; compiled [$(units MISS)], device miss [$(units DEV-MISS)], host compile beside the device compile for $(grep -c '^STAGED af3.cu .*beside the device compile' "$log")" [ $frc = 0 -a "$(units MISS)" = af3.cu -a "$(grep -c '^STAGED af3.cu .*beside the device compile' "$log")" = 1 ]
    grep -E '^(DEV-MISS|STAGED|PARHOST-FALLBACK) af3.cu' "$log" | sed -E 's/ key=[0-9a-f]+//; s/^/        /'
    fverify "$@"
  fi
  restore; restore() { :; }
  full "$@"; check "sources restored and cf-af3 built from them again: $fs s, compiled [$(units MISS)]" [ $frc = 0 ]
fi
[ $bad = 0 ] && echo "selftest: all passed in $(( $(date +%s) - T0 )) s" || { echo "selftest: $bad FAILED"; exit 1; }

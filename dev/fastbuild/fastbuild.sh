#!/bin/bash
# dev/fastbuild/fastbuild.sh [build.sh's arguments]: build.sh for the edit-and-rebuild loop - the same build, with
# what was compiled before taken from a cache. build.sh is not changed and is run as it is; it finds
# dev/fastbuild/cw.sh as "nvcc" on its PATH. The nvcc and gcc are the ones on the PATH, as in a plain build.
#
#   bash dev/fastbuild/fastbuild.sh af3 --archs=89          every argument goes to build.sh
#   rm cf-af3.arch; CFW_MODE=verify bash dev/fastbuild/fastbuild.sh af3 --archs=89       (Modes, below)
#   bash dev/fastbuild/selftest.sh                          the checks this rests on (small units, no GPU)
#
# What it saves. cf-af3's wall time is one serial chain, af3.cu: cicc (device code to PTX, one thread), ptxas, then
# the host compile. Two caches cut it (in CFW_CACHE):
#   - the object cache (cw.sh): a unit whose preprocessed source and whose nvcc commands were compiled before, with
#     this toolkit and host compiler in this directory, is copied.
#   - the device cache (cw_stages.sh): a unit whose HOST code changed but whose device code did not - most edits of
#     af3.cu and of the headers it includes - skips cicc and ptxas; their PTX and cubin are reused and only the host
#     side is compiled. The device code is recognised by the IR that cicc's front end makes of it, read with
#     LLVM's opt (below, Limits). Without an opt the rest works as it does: there is then no device cache.
#   CFW_PARHOST=1 (opt-in): when the device code did change, the host compile runs beside cicc + ptxas, not after.
# Only the one shape of compile that this tool knows is cached (cw.sh's header says which). Every other compile is
# the plain nvcc call, not stored, with a PASS line in the log that says why.
# Measured on cf-af3 (76 units) with --archs=89, CUDA 12.8.1, g++ 13.3.1, LLVM 22.1.8, on 24 CPUs (EPYC 7543P). A
# build in which every unit is compiled by the plain nvcc call (verify) took 367 s. The first build through this
# tool, which compiles and stores all 76 units, 370 s (af3.cu: cicc 228 s, ptxas 32 s, host compile 85 s).
# After it, each with cf-af3.arch removed:
#     nothing changed                            4 s    every unit from the object cache (two preprocess runs each)
#     a header only fp8pair.cu includes         10 s    that unit compiled, 75 copied
#     a host function added to af3.cu          129 s    af3.cu 124 s: cudafe++ 9 s, front end and key 27 s, host compile 86 s
#     --define of a switch at its default      167 s    all 76 compiled again, af3.cu in 129 s with its device code from
#                                                     the cache; the rest is build.sh's g++ (Limits)
#     a device-code patch, CFW_PARHOST=1       284 s    cicc 226 s, ptxas 32 s, cc1plus beside them
#   (build.sh run again with nothing changed and its stamp in place compiles nothing, with or without this tool.)
#   After the host function and after the device patch, verify: 76 of 76 objects are the plain nvcc call's.
#   nvcc --split-compile=8|16 is NOT a way: it made cicc four times slower here (909 s) and changed 113 of 1998 kernels.
#
# The PID in the object, and the PID namespace. nvcc writes its PID into the names of its temp files, and one of
# them (tmpxft_<pid, 8 hex digits>_00000000-6_<unit>.cudafe1.cpp) becomes a FILE symbol in the object. So two plain
# builds of one source differ in those digits (one name a unit in cf-af3's .strtab; nothing else, the build id is the
# same), and a cached object could not be checked against a fresh one. That is nvcc's doing. What is done about it:
#   - A unit that is compiled and stored here is compiled stage by stage, from the commands `nvcc --dryrun` prints,
#     under temp names of this tool's choosing: those of PID 1. That needs no privilege and no namespace, and only
#     such objects are in the cache.
#   - A PID namespace is used for one thing: the plain nvcc call of verify mode, so that it is PID 1 as well and
#     whole files can be compared. This script finds out once what the machine allows and says which it uses
#     (CFW_NS to force one):
#       user   unshare -U -r -p -f works (unprivileged user namespaces)
#       root   it does not, but this is root and unshare -p -f works
#       none   neither: Ubuntu 24.04's default (AppArmor), a default Docker container (seccomp)
#     user, root: verify compares whole files - the cached object is the plain nvcc call's running as PID 1.
#     none: verify compares with the eight PID digits blanked in both files: identical up to the PID digits in the
#       temp-file symbol name, which is all a plain build can promise of itself.
#     Nothing else runs in a namespace: not build.sh, not a staged compile, not a compile that is passed on. No mount
#     namespace, no chroot, no path remapping; the checkout, the toolkit and the user are the real ones.
#   - A compile that is not cached (PASS, FALLBACK in the log) is the plain nvcc call with its own PID, in every
#     mode: what a plain build makes.
#   Each compile has a temp directory of its own, cfw.XXXXXX under TMPDIR, removed when the compile ends; an object
#   in which that name is found is not stored.
#   build.sh ITSELF runs as always, with its own pid file and log; this tool adds no lock. This tool's log is
#   CFW_LOG, by default fastbuild-<a hash of build.sh's path>.log in the cache directory: one line a unit, written
#   anew by every run and summarised when the build ends. Two builds of one checkout at the same time are not
#   supported, as without this tool: they write the same object files, and here the same log. The cache stays
#   right all the same - an object is stored from a file of the compile's own, and reaches its output by a rename.
#
# Modes (CFW_MODE):
#   use      the default: answer from the caches, compile what is not there and store it.
#   verify   takes nothing from the cache and stores nothing: every unit that build.sh compiles is compiled by the
#            plain nvcc call, and that call's object is compared with the one the cache holds for this source and
#            these commands: VERIFY-OK or VERIFY-MISMATCH in the log, VERIFY-NEW for a unit the cache does not hold
#            (not compared). It does not refresh the cache; it checks it, objects built through the device cache
#            included - this is the check on the device key. build.sh compiles nothing while its binary is up to
#            date, so its stamp (cf-<port>.arch beside build.sh) is removed first. Exit status: 0 only when the
#            build succeeded and every unit that was compiled was compared and equal; build.sh's own status when
#            the build fails (1 for a unit that does not compile: the last line then says 0 MISMATCHED); 1 on a
#            mismatch; 3 when a unit was not compared (not in the cache, or handed to plain nvcc) or none was
#            compiled; 2 when a tool or the toolkit layout that this needs is missing. The plain call has a temp
#            directory of its own, as a compile here has. The sources must not change while it runs: the key is
#            made from the preprocessed files and the plain call reads the sources again, so an edit in between
#            shows as a mismatch. Costs a full build.
#   off      the plain build.sh, nothing wrapped.
#
# Environment: CFW_CACHE (default ${XDG_CACHE_HOME:-~/.cache}/localfold-fastbuild; never trimmed here, and safe to
# delete when no build is running - a first cf-af3 build put 95 MB there), CFW_LOG, CFW_PARHOST=1, CFW_NS, CFW_OPT
# (LLVM's opt; default the opt on the PATH), CFW_FE_TIMEOUT (seconds, default 120: the front end alone and opt are
# stopped then, and whenever cicc + ptxas finish first), CFW_FE_OPTS (cw_frontend.sh).
#
# Requirements: zstd, python3, sha256sum and ps (procps) - and a python3 that runs (python3 -I -S -c pass) where env
# has no --default-signal (coreutils before 8.31) -, and an nvcc that stands in its toolkit, as its own dry run
# names it: cudafe++, fatbinary, ptxas and nvcc.profile beside it, nvvm/bin/cicc and libdevice in the toolkit, and
# no shell or compiler of the system in nvcc's directory (build.sh is shown a directory of links to the toolkit,
# with cw.sh as nvcc - not possible for a wrapper script, or for an nvcc in /usr/bin or in a conda environment's
# bin). Without one of these this says so and runs the plain build. For the device cache, LLVM's opt: a stock LLVM
# reads cicc's bitcode (LLVM 22.1.8 was tested, with CUDA 12.4, 12.8 and 13.0); an older LLVM may not read a newer
# toolkit's, and then, as without any opt, DEV-NOKEY in the log says so and every unit is compiled as always.
# util-linux's unshare only for verify's PID namespace.
#
# Limits, to be read before trusting it:
#   - Cached: a compile for ONE architecture with the arguments that build.sh itself passes (cw_gate.sh holds the
#     list). Anything else is run by plain nvcc, and the log says why (PASS).
#   - So not cached: several cards in one build (--archs="80 89"); --archs=90, 100 or 120, which build.sh makes two
#     device compiles of (compute_90a and compute_90) - a build without --archs on such a card is one, and is
#     cached (-gencode arch=compute_90a,code=sm_90a; -arch=sm_90a, which build.sh does not pass, is two again);
#     build.sh --incremental (its -MD -MF); debug or line-information builds (-g, -G, -lineinfo; with -G or
#     -lineinfo plain nvcc itself was seen not to make the same object twice).
#   - The device cache needs LLVM's opt. The object cache works without it.
#   - Checked: full builds of cf-af3 with --archs=89 and CUDA 12.8.1 (g++ 13.3.1, LLVM 22.1.8), as user and as
#     none, not as root (selftest.sh --full: the table above, and verify twice); the self-test's fast part with
#     CUDA 12.4.99 (g++ 12.2.1), 12.8.1 and 13.0.88. And by reviews that set out to break it: sources and
#     command lines that must not share an object, the source and its headers opened by the two preprocess runs
#     only (strace), one key six times at once, two keys and one output file at once, a full cache, damaged
#     entries, signals to the group and to one compile, odd paths. Not checked: another architecture in a full
#     build, a T4, another port, another distribution's toolkit layout, a cache or TMPDIR on NFS.
#   - The device key is the IR that cicc's back end compiles: the bitcode that cicc's front end writes for the unit,
#     hashed after LLVM's opt has taken the debug metadata out of it (cw_irkey.sh; nothing else is taken out, no
#     rule about names or text), with nvcc's module id, the #pragma lines of the preprocessed source, the
#     cicc/ptxas/fatbinary commands whole (the back end's options - -ftz, -fmad, -O - change the PTX and are not
#     in the IR), and the toolkit's and opt's identity. It is the IR and not the device code as text that
#     the front end also writes (.gpu), because that text does not print everything that changes the PTX:
#     __maxnreg__, [[likely]], the sign of a NaN, __cluster_dims__ leave it byte-identical. The assumption is this:
#     cicc's back end is a function of that IR, its options and the module id, and WHERE code stands in the source
#     reaches it only through the debug metadata, of which a compile without -g emits nothing (the front end marks
#     it NoDebug; with -g or line information nothing is cached here). verify is the check on it, and worth running
#     before numbers from a cached build are published. dev/fastbuild/selftest.sh holds the cases: host lines above
#     device code and a host function at the end of a unit hit; a changed enumerator, __maxnreg__, [[likely]], the
#     sign of a NaN, an initialiser, a string, __grid_constant__ miss.
#   - A device miss can be right where it surprises: a non-inline function or variable defined BEFORE the unit's
#     first one (a host function as the first line of af3.cu) changes nvcc's module id, and with it the names of
#     the unit's internal device symbols: 18127 lines of af3.cu's device code. Added at the end, it is a hit.
#   - `cicc -lgenfe --emit-llvm-bc` is not a documented interface (cw_frontend.sh). It never holds a build up: it is
#     raced, with opt, against the real cicc and killed when it loses or runs past CFW_FE_TIMEOUT, and a unit
#     without its answer is compiled as always. A unit so large that the front end alone does not end within the
#     limit (one was seen not to end in 40 minutes) has no device cache; CFW_FE_OPTS=--device-syntax-only, with
#     which the front end stops before it makes IR, still gives it CFW_PARHOST. While they run, the front end and
#     opt take a core beside the unit's cicc (af3.cu: 26 s).
#   - Beyond the list of arguments, a compile is passed on when one of these is set in the environment, even
#     empty: INCLUDES, SYSTEM_INCLUDES, LIBRARIES, CUDAFE_FLAGS, PTXAS_FLAGS, NVVM_FLAGS, OCG_FLAGS,
#     NV_NVVM_VERSION (nvcc adds their words to its stage commands), DEPENDENCIES_OUTPUT, SUNPRO_DEPENDENCIES;
#     when its dry run is anything but the seven stage commands of one architecture; when nvcc has a warning for
#     the call; when the host compiler is not called as gcc (NVCC_CCBIN), or the gcc on the PATH, its as or its
#     cc1plus is a wrapper script; when a gcc line has a debug, dependency, profile or dump option; when a stage
#     command has a $, a backquote, a single quote or a backslash in it, or a character that nvcc prints unquoted
#     and a shell would not read as it is (a path with & # ; * ...); and when the output is a symbolic link or
#     not a regular file (-o /dev/null).
#   - A compile that fails in a stage is made again by the plain nvcc call, for nvcc's own messages and exit status
#     (FALLBACK): an error costs the time of both.
#   - What a compile that succeeds prints (warnings) comes when it ends, stdout and stderr together ON STDOUT, and
#     is printed again from the cache on a hit; nvcc prints as it goes, warnings to stderr. (A compile that fails
#     is nvcc's own call, with nvcc's streams.)
#     On a device-cache hit cicc's messages are the front end's, and ptxas's are the ones printed when that
#     device code was compiled, kept up to 64 kB (a line says so when they were longer).
#   - Processes and signals: a staged compile runs cicc + ptxas, the front end with opt and, with CFW_PARHOST,
#     cc1plus side by side, all in the process group they were started from. On SIGINT (Ctrl-C), SIGQUIT, SIGTERM
#     or SIGHUP - to the group, or to one stand-in nvcc (cw.sh) alone - a compile's processes are ended at once,
#     its temp directory is removed, nothing is delivered or stored, and it exits with 128 + the signal. For
#     Ctrl-C that takes one step more: build.sh starts its compiles as background jobs, in which bash has SIGINT
#     and SIGQUIT ignored for good, so the stand-in starts itself again with the two at their default (through
#     env --default-signal where env has it, else through python3: 10 ms a compile).
#     A SIGKILL removes nothing: cfw.* directories are then left under TMPDIR (up to 1.5 GB for af3.cu), to be
#     removed by hand. After a SIGKILL of one cw.sh alone the stages it had started run to their end, as nvcc's
#     cicc does after a SIGKILL of nvcc: they write in their temp directory, which stays; no object is delivered
#     or stored, and build.sh sees that compile fail. (The device code they compiled does go to the device cache.)
#     A compile that is killed while it stores can leave a file under a temp name in the cache, never an entry.
#   - What cw_gate.sh does not see: an assembler directive that reads a file (.incbin, .include in an asm("..."))
#     hands the compile to plain nvcc when it stands written out in the preprocessed text; put together by the
#     compiler or the assembler (".inc" "bin", an octal escape, a .macro) it is not found, and the file it names
#     is not in the key. And the headers that the host compile opens after the preprocess are found with the
#     include lines that CUDA 12.8.1's generated files have; that list was compared with the files a real host
#     compile opens (test_gate.sh): the same toolkit headers, fifteen with CUDA 12.4.99 and 12.8.1, twenty-one
#     with 13.0.88.
#   - Where a build through this tool is not the plain build although its objects are: an output file that is
#     there already is replaced by a rename, so its mode becomes the umask's (plain nvcc writes into the file,
#     and a mode 600 stays) and another hard link to it keeps the old object. A header planted in the caller's
#     TMPDIR is not read: a compile here has a directory of its own, and plain nvcc's host compile looks beside
#     its temp files, in TMPDIR, first. A unit whose path has "incbin" or ".include" in it is never cached (the
#     check reads the preprocessed text, line markers included). The toolkit's programs, the host compiler, its
#     as and its cc1plus are identified by path, size and modification time, not by content.
#   - Only nvcc is wrapped. g++ (the featurisers, standalone.o, the link) runs as always, under build.sh's own
#     stamps - and build.sh compiles those parts again whenever the defines change: a build after a changed
#     --define took 165 s with every unit from the object cache within 4 s.
#   - The cache is keyed by the checkout's path too: paths are in the commands and, through __FILE__, in the binary,
#     and nvcc's module id depends on the directory a unit is compiled in. A moved checkout misses everything.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; top="$(cd "$here/../.." && pwd)"
build=${CFW_BUILD:-$top/build.sh}          # (the self-test runs its own small build script through this)
mode=${CFW_MODE:-use}
case "$mode" in use|verify) ;; off) exec bash "$build" "$@" ;; *) echo "CFW_MODE=$mode: use, verify or off" >&2; exit 2 ;; esac
# what this needs and does not find: the plain build, said aloud - and in verify mode an error, since a verify that
# compares nothing must not look like one that passed
plain() {
  local why=$1; shift
  [ "$mode" != verify ] || { echo "fastbuild: verify: $why - nothing can be compared" >&2; exit 2; }
  echo "fastbuild: $why - running the plain build" >&2; exec bash "$build" "$@"
}
nvcc_bin="$(command -v nvcc 2>/dev/null || true)"
[ -n "$nvcc_bin" ] || plain "no nvcc on the PATH" "$@"          # (build.sh says what it needs; the featurisers need no nvcc)
for t in zstd python3 sha256sum ps; do command -v "$t" > /dev/null || plain "$t not found" "$@"; done
# (cw.sh starts itself again through env --default-signal or, where env has none, through python3: with a python3
#  that does not run, every compile would fail without a word)
env --default-signal=INT,QUIT true 2> /dev/null || python3 -I -S -c pass 2> /dev/null ||
  plain "python3 does not run (python3 -I -S -c pass), and this env has no --default-signal" "$@"
ps -o pid= --ppid $$ > /dev/null 2>&1 || plain "this ps does not know --ppid" "$@"
# what the machine allows for verify's plain nvcc call (see the header); asked once, here
ns=${CFW_NS:-auto}
if [ "$ns" = auto ]; then
  if unshare -U -r -p -f --kill-child true 2> /dev/null; then ns=user
  elif [ "$(id -u)" = 0 ] && unshare -p -f --kill-child true 2> /dev/null; then ns=root
  else ns=none; fi
fi
case "$ns" in user) unshare -U -r -p -f --kill-child true ;; root) unshare -p -f --kill-child true ;; esac ||
  { echo "fastbuild: CFW_NS=$ns, but that unshare call fails here (CFW_NS=none works everywhere)" >&2; exit 2; }
case "$ns" in
  user) nsis="user: verify's plain nvcc call runs as PID 1 of its own PID namespace (unshare -U -r -p -f), and whole objects are compared" ;;
  root) nsis="root: verify's plain nvcc call runs as PID 1 of its own PID namespace (unshare -p -f), and whole objects are compared" ;;
  none) nsis="none: no PID namespace can be made here; verify compares objects with the 8 PID digits of one symbol name blanked" ;;
  *) echo "CFW_NS=$ns: auto, user, root or none" >&2; exit 2 ;;
esac
cache=${CFW_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/localfold-fastbuild}
mkdir -p "$cache" && cache="$(cd "$cache" && pwd -P)" || plain "cannot create the cache directory $cache" "$@"
# Where the toolkit is, as nvcc says it in a dry run: its own directory (_HERE_), the toolkit's (TOP) and libdevice's.
# build.sh finds the toolkit beside the nvcc on its PATH (CUPTI's header, libcudart_static.a, bin/ptxas), so the nvcc
# it finds stands in a directory that looks like the toolkit: links to everything of the real one, and cw.sh as
# bin/nvcc. Only for an nvcc that stands in a toolkit of its own - a bin directory with the system's programs in it
# is not linked to, since its programs would then come first on the PATH.
# (this script's own nvcc and gcc calls leave no rule in a DEPENDENCIES_OUTPUT file of the caller's: nvcc runs gcc
#  even for a dry run)
own() { env -u DEPENDENCIES_OUTPUT -u SUNPRO_DEPENDENCIES "$@"; }
probe="$(own nvcc --dryrun -c cfw-probe.cu -o cfw-probe.o 2>&1)"; pv() { sed -n "s/^#\\\$ $1=//p" <<< "$probe" | head -n 1; }
nh="$(pv _HERE_)"; root="$(pv TOP)"; lib="$(pv NVVMIR_LIBRARY_DIR)"; real="$(readlink -f "$nvcc_bin")"
[ -n "$nh" ] && [ -n "$lib" ] && [ -n "$root" ] && root="$(cd "$root" 2> /dev/null && pwd)" && [ "$nh/nvcc" -ef "$nvcc_bin" ] ||
  plain "$nvcc_bin does not stand in a toolkit as this tool knows it (its dry run names ${nh:-no directory} as its own)" "$@"
for f in "$nh/ptxas" "$nh/cudafe++" "$nh/fatbinary" "$nh/nvcc.profile" "$root/nvvm/bin/cicc" "$lib"; do
  [ -e "$f" ] || plain "$nvcc_bin does not stand in a toolkit as this tool knows it (no $f)" "$@"
done
for f in sh env gcc g++ cc ld as python3; do
  [ ! -e "$nh/$f" ] || plain "$nh holds more than the toolkit ($f), and cannot be stood in for" "$@"
done
shim="$cache/toolkit-$(printf '%s\0' "$root" "$nh" "$here" | sha256sum | cut -c1-16)"
mkdir -p "$shim/bin" || plain "cannot write to $cache" "$@"
# (what build.sh looks at: the directory above the nvcc it finds, and above the file that nvcc is a link to)
rroot="$(dirname "$(dirname "$real")")"; [ "$rroot" != "$root" ] || rroot=""
for e in ${rroot:+"$rroot"/*} "$root"/*; do [ "$(basename "$e")" = bin ] || ln -sfn "$e" "$shim/$(basename "$e")"; done
for e in "$nh"/*; do [ "$(basename "$e")" = nvcc ] || ln -sfn "$e" "$shim/bin/$(basename "$e")"; done
# (called by anything but this script's build, the stand-in is the real nvcc)
printf '#!/bin/bash\nCFW_REAL_NVCC=%q exec bash %q "$@"\n' "$nvcc_bin" "$here/cw.sh" > "$shim/bin/nvcc.$$" && chmod +x "$shim/bin/nvcc.$$" && mv -f "$shim/bin/nvcc.$$" "$shim/bin/nvcc" || plain "cannot write to $cache" "$@"
# the key base: everything a cached object depends on besides its own commands and source - the toolkit's and the
# host compiler's identity, the environment nvcc and gcc read, the opt that reads the device code for the device
# key, and these scripts (a change here forgets the cache). A part of it that cannot be had is no key base.
optbin="$(command -v "${CFW_OPT:-opt}" 2> /dev/null || true)"
[ -z "$optbin" ] || "$optbin" --version > /dev/null 2>&1 || { echo "fastbuild: $optbin does not run" >&2; optbin=""; }
[ -z "$optbin" ] || export CFW_OPT="$optbin"
kb() {
  echo "fastbuild 2" && echo "$real" && echo "$here" && own nvcc --version &&
  stat -L -c '%n %s %Y' "$nh"/nvcc "$nh"/ptxas "$nh"/cudafe++ "$nh"/fatbinary "$nh"/nvcc.profile "$root"/nvvm/bin/cicc "$lib"/* &&
  command -v gcc as && own gcc -v 2>&1 && as --version | head -n 1 && stat -L -c '%n %s %Y' "$(own gcc -print-prog-name=cc1plus)" &&
  { env | grep -E '^(NVCC_|CPATH=|C_INCLUDE_PATH=|CPLUS_INCLUDE_PATH=|GCC_EXEC_PREFIX=|COMPILER_PATH=|SOURCE_DATE_EPOCH=|LANG=|LC_)' | sort || true; } &&
  echo "opt $optbin" && { [ -z "$optbin" ] || "$optbin" --version; } &&
  sha256sum "$here"/cw.sh "$here"/cw_stages.sh "$here"/cw_frontend.sh "$here"/cw_splice.py "$here"/cw_irkey.sh "$here"/cw_gate.sh | cut -d' ' -f1
}
keybase="$(kb 2> /dev/null | sha256sum | cut -d' ' -f1)" || plain "the toolkit or the host compiler (gcc, as, cc1plus on the PATH) could not be identified" "$@"
export CFW_PATH="$PATH" CFW_KEYBASE="$keybase" CFW_CACHE="$cache" CFW_MODE="$mode" CFW_NS="$ns" CFW_PARHOST="${CFW_PARHOST:-0}"
export CFW_LOG="${CFW_LOG:-$cache/fastbuild-$(printf '%s' "$build" | sha256sum | cut -c1-12).log}"
: > "$CFW_LOG" || plain "cannot write $CFW_LOG" "$@"
echo "fastbuild: mode $mode, parhost $CFW_PARHOST, cache $cache, log $CFW_LOG"
echo "fastbuild: namespaces: $nsis"
echo "fastbuild: device cache: $(if [ -n "$optbin" ]; then echo "on, with $optbin ($("$optbin" --version 2> /dev/null | grep -o -m 1 'LLVM version [0-9.]*'))"; else echo "OFF - no opt (CFW_OPT) to read the front end's bitcode; the object cache works as it does"; fi)"
t0=$(date +%s)
PATH="$shim/bin:$PATH" bash "$build" "$@"; rc=$?
n() { grep -c -E "^($1) " "$CFW_LOG" || true; }
if [ "$mode" = verify ]; then
  ok=$(n VERIFY-OK); bad=$(n VERIFY-MISMATCH); new=$(n VERIFY-NEW); pass=$(n PASS); failed=$(n 'VERIFY-FAILED|FALLBACK'); all=$((ok + bad + new + pass + failed))
  echo "fastbuild: rc=$rc in $(( $(date +%s) - t0 )) s: verify: $ok objects identical to the cached ones$([ "$ns" != none ] || echo " (PID digits blanked)"), $bad MISMATCHED; not compared: $new not in the cache, $pass by the plain call alone, $failed failed"
  # exit 0 only when every unit that was compiled was compared, and equal
  if [ "$bad" != 0 ]; then grep '^VERIFY-MISMATCH' "$CFW_LOG" >&2; [ $rc != 0 ] || rc=1
  elif [ $rc = 0 ] && [ "$ok" != "$all" -o "$all" = 0 ]; then
    if [ "$all" = 0 ]; then why="build.sh compiled no unit - it compiles none while its binary is up to date: remove its stamp (cf-<port>.arch beside build.sh) and run this again"
    else p1=$(grep -m 1 '^PASS ' "$CFW_LOG" | sed -E 's/^PASS [^ ]+ \(//; s/: the plain nvcc call, nothing stored\)$//')
      why="$new units are not in the cache (build without CFW_MODE first), $pass are handed to plain nvcc and never cached${p1:+ ($p1)}, $failed failed"; fi
    echo "fastbuild: verify compared $([ "$ok" = 0 ] && echo NOTHING || echo "only $ok of $all units"): $why" >&2; rc=3
  fi
else
  echo "fastbuild: rc=$rc in $(( $(date +%s) - t0 )) s: $(n HIT) units from the object cache, $(n MISS) compiled and stored ($(n DEV-HIT) of them with the device code from the cache, $(n DEV-MISS) device code compiled and stored, $(n 'DEV-NOKEY|DEV-NOSTORE') without a device key), $(n PASS) by the plain call (not this tool's shape), $(n 'FALLBACK|PARHOST-FALLBACK|BAD|DEV-BAD') fallbacks or failures"
fi
exit $rc

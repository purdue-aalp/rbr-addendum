"""Shared plumbing for the benchmark and check scripts.

Three jobs:
  * scratch(tag)   - a private per-run directory for every intermediate file (rays, BVHs, spliced cubin, outputs).
                     No fixed names in /tmp, so concurrent runs and multiple users cannot clobber each other.
                     Deleted at exit unless KEEP_SCRATCH=1.
  * base_env(...)  - an EXPLICIT environment for the splicer and the runner. Only the variables a child needs to
                     find the interpreter, the driver and the GPU are forwarded; every knob a script wants is
                     passed by name. Nothing ambient leaks in.
  * scrub_knobs()  - build_min_bvh / build_tlas_multi / validate_bvh read ~65 research knobs from the environment
                     (some at import time, e.g. EPS_REL, MIN_BOX_THICK). The scripts call this BEFORE importing
                     them so a stray shell variable cannot silently change the BVH that gets benchmarked.
"""
import os, re, sys, atexit, shutil, subprocess, tempfile

HERE   = os.path.dirname(os.path.abspath(__file__))
RUNNER = os.path.join(HERE, "ttu_runner_link")
SPLICER = os.path.join(HERE, "splice_vk.py")
PYTHON = sys.executable

# Forwarded to children verbatim (interpreter / driver / GPU discovery). Everything else is dropped.
_FORWARD = ("PATH", "HOME", "LD_LIBRARY_PATH", "TMPDIR", "LANG", "LC_ALL")
_FORWARD_PREFIX = ("CUDA_", "NVIDIA_")

# Every environment variable read by the in-process BVH modules (grep environ.get in build_min_bvh.py,
# build_tlas_multi.py, validate_bvh.py). Scrubbed by the scripts before those modules are imported.
KNOBS = (
    "BLOCKS_PER_LEAF", "BVH_NO_VALIDATE", "CLIP_Z", "COALESCE_CENTROID", "COALESCE_COINCIDENT", "COALESCE_EPS",
    "COLOCATE", "COLOCATE_EPS", "COLOCATE_FORCE", "COLOCATE_MAX", "DRIVER_BLOCKS", "DRIVER_BLOCK_TRIS",
    "DRIVER_GROUPS", "DRIVER_LEAF", "DRIVER_LEAF_DUP", "DRIVER_LEAF_GROUPS_FILE", "DRIVER_LEAF_TRIS",
    "DRIVER_PERBLOCK", "EPS_ABS", "EPS_REL", "FORCE_TREE", "FUSED_BLOCK_TRIS", "FUSED_CARRY_CAP", "FUSED_DUP",
    "FUSED_DUP_FANOUT", "FUSED_FANOUT", "FUSED_LEAF_MAX", "FUSED_NODES", "FUSED_NODES_SRC", "FUSED_ROUTER_FIX",
    "FUSED_SLOT_TAG", "INLINE_LEAF", "INLINE_LEAF_CAP", "LEAF_GAP", "LEAF_TRIS", "LOCAL_FRAME",
    "MAX_TRIS_PER_SHARED_BLOCK", "MIN_BOX_THICK", "MULTIBLOCK_CAP", "MULTIBLOCK_LEAF", "PACK12", "PERBLOCK_LEAF",
    "SAH_BUILD", "SAH_FATLEAF", "SAH_IMPL", "SAH_LEAF_CAP", "SAH_LEAF_MAX", "SAH_WIDE", "SBVH_ALPHA",
    "SBVH_MAX_CHILDREN", "SBVH_MAX_DUP", "SHARED_LEAF_OFF", "SLIDING_EPS", "SLIDING_MIN_CLIQUE", "SLIDING_STRIDE",
    "SLIDING_TIE_PAIRS", "SLIDING_WIN", "SLIDING_WINDOW", "SPATIAL_SPLIT", "SPLIT_AXES", "TIGHT_LEAF_SA",
    "WIDE_FANOUT", "WIDE_FLAT", "WIDE_OVERLAP_W", "WIDE_SAH",
)

def scrub_knobs():
    """Remove the research knobs from this process's environment (call before importing the BVH modules)."""
    for k in KNOBS:
        os.environ.pop(k, None)

def base_env(**kw):
    """Minimal child environment plus exactly the knobs given as keyword arguments (values stringified)."""
    env = {k: os.environ[k] for k in _FORWARD if k in os.environ}
    env.update({k: v for k, v in os.environ.items() if k.startswith(_FORWARD_PREFIX)})
    env.update({k: str(v) for k, v in kw.items()})
    return env

def scratch(tag):
    """Private per-run directory; removed at exit unless KEEP_SCRATCH=1."""
    d = tempfile.mkdtemp(prefix=f"t1_{tag}_")
    if os.environ.get("KEEP_SCRATCH") == "1":
        print(f"[run_env] scratch dir kept: {d}")
    else:
        atexit.register(shutil.rmtree, d, True)
    return d

def splice(out_cubin, **knobs):
    """Patch the TTU kernel into a fresh cubin at out_cubin with exactly the given splicer knobs.
    SPLICE_EXTRA="K=V,..." (in the caller's environment) adds knobs to every splice, for experiments."""
    for kv in filter(None, os.environ.get("SPLICE_EXTRA", "").split(",")):
        k, v = kv.split("=", 1); knobs[k] = v
    subprocess.run([PYTHON, SPLICER], cwd=HERE, check=True, env=base_env(SPLICE_OUT=out_cubin, **knobs),
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

_NRUN = 0
def run_runner(cubin, env, timeout, prefix=()):
    """Launch ttu_runner_link on `cubin` with the explicit `env`. Returns the CompletedProcess (not checked).
    prefix: a profiler command line put in front of the runner (e.g. ncu ...), inside the explicit env.
    RUNNER_PREFIX="<cmd ...>" (in the caller's environment) does the same for every call that passes no prefix; "{n}"
    in it becomes <pid>_<call number>, so each runner process writes its own log (tools/ncu_cycles.py prefix/report).
    RUNNER_CMD_FILE=<path> (in the caller's environment) appends a shell line reproducing this exact invocation,
    for profiling the runner by hand (needs KEEP_SCRATCH=1 so the files survive)."""
    global _NRUN
    if not prefix and os.environ.get("RUNNER_PREFIX"):
        import shlex
        _NRUN += 1; prefix = shlex.split(os.environ["RUNNER_PREFIX"].replace("{n}", f"{os.getpid()}_{_NRUN}"))
    if os.environ.get("RUNNER_CMD_FILE"):
        import shlex
        with open(os.environ["RUNNER_CMD_FILE"], "a") as f:
            f.write("cd " + shlex.quote(HERE) + " && env -i " + " ".join(shlex.quote(f"{k}={v}") for k, v in env.items())
                    + " " + shlex.quote(RUNNER) + " 0x0 " + shlex.quote(cubin) + "\n")
    return subprocess.run([*prefix, RUNNER, "0x0", cubin], cwd=HERE, env=env, capture_output=True, text=True, timeout=timeout)

def runner_tail(r, n=3):
    lines = (r.stdout or "").strip().splitlines()
    return "\n".join(lines[-n:]) if lines else ((r.stderr or "").strip()[-300:] or f"(no output, exit {r.returncode})")

def fail(label, r):
    raise SystemExit(f"{label}: ttu_runner_link failed (exit {r.returncode}):\n{runner_tail(r)}")

def kernel_us(stdout):
    """Per-launch GPU time in microseconds from the runner's KERNEL_MS line, or None if it is missing."""
    m = re.search(r"(?m)^KERNEL_MS=([\d.]+) \(rep=(\d+)\)", stdout or "")
    return float(m.group(1)) / int(m.group(2)) * 1e3 if m else None

def runner_value(stdout, key):
    """First number printed as `key=<float>` by the runner (e.g. PERQUERY_US, WALL_US, FK_TABLE_MS), or None."""
    m = re.search(rf"(?m)^{re.escape(key)}=([\d.]+)", stdout or "")
    return float(m.group(1)) if m else None

def fmt_us(us):
    return f"{us:.1f} us" if us is not None else "n/a (no KERNEL_MS in runner output)"

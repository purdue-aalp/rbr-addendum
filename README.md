# Ray-by-Ray addendum: the RT unit allocates its resources per ray

This repository holds the microbenchmarks, measured data and plotting scripts behind the addendum to the arXiv
version of *Ray-by-Ray: Fine-Grained Resource Management for GPU Ray Tracing Units* (MICRO-59) [1, 2].

The paper's characterization concluded that NVIDIA RT cores allocate their on-chip resources per warp (Takeaway #1).
New measurements on an RTX 5090 show that the RT unit manages them per ray:

- **Allocation:** each active lane takes one slot from a pool of 256 slots, and inactive lanes take none.
- **Atomic admission:** a warp enters only when slots are free for all of its active lanes.
- **Per-ray release:** each slot is freed as soon as its ray finishes traversal, while the warp itself completes only
  when all of its rays finish.
- **Capacity:** the two SMs of a TPC share one pool of 256 slots, 128 per SM on average.

These are the allocation, admission and release rules of Ray-by-Ray, which was designed without knowledge of this
behavior. The measurements use the RT core instructions directly, which EoSS [3] made possible; the OptiX interface
used in the paper times the whole traversal call and could not expose per-ray allocation.

## Results

All figures come from `addendum/figures/plot_paper.py`, which reads the CSVs in `addendum/fig*/data/` and asserts
every number quoted below. Times are SM clock cycles from the earliest start on the SM.

### A1: only active lanes consume slots, and warps enter whole

<img src="addendum/figures/A1a_admission.png" width="620" alt="Admission time of 32 warps vs active lanes per warp">

We placed 32 warps on one SM and varied the active lanes per warp over 1, 2 and every even count up to 32. Every
active lane traces the same long ray, and we recorded when each warp was admitted to the RT unit. Each dot is one
warp. Up to 8 active lanes, all 32 warps enter in one batch. With more lanes the warps no longer fit at once and
split into batches, each waiting for the previous batch to finish traversal.

<img src="addendum/figures/A1b_admitted.png" width="620" alt="Warps admitted in the first batch vs active lanes">

The first batch holds min(32, ⌊256/n⌋) warps at every measured lane count n: 8 warps at 32 lanes, 16 at 16 lanes,
256 rays in both cases. A per-warp policy would admit 8 warps at every lane count. A warp enters only when slots are
free for all of its active lanes, and part of a warp never enters. Distinct rays (`tilt` in `admission.csv`) give the
same counts as identical rays.

### A2: each slot is freed when its ray finishes

<img src="addendum/figures/A2_release.png" width="620" alt="Per-warp timeline: waiting, in the unit, warp 8">

Warps 0 to 7 fill all 256 slots, and warp 8, made of short rays, arrives last. In (a) every ray of warps 0 to 7 is
long, and warp 8 waits until those rays finish traversal. In (b) 4 lanes of each of warps 0 to 7 trace short rays.
Warp 8 enters in the slots these short rays free while the long rays of the same warps are still in traversal, and
it finishes before any warp admitted ahead of it. The OptiX experiments below show that the warp itself still
completes only when all of its rays finish.

### A3: the two SMs of a TPC share one pool

<img src="addendum/figures/A3_capacity.png" width="620" alt="Warps admitted at once on two SMs in the same or different TPCs">

Full 32-lane warps on two SMs, in different TPCs or in the same TPC. Below each column: warps admitted at once /
warps on that SM. Blue: admitted at once; gray: waited for slots. SMs in different TPCs admit 8 warps each. On the two
SMs of one TPC, 4+4 enter at once, 4+8 admits 4 on each SM, and 8+8 admits 5 and 3, 8 warps in total.

## How the probe works

The probe (`raw/`) runs the RT core's own traversal instructions with no OptiX code in the timed region:

- We captured the 14-instruction traversal sequence that the driver generates for a Vulkan `rayQuery` kernel and
  spliced it into our own cubin (`raw/toolchain/splice_vk.py`) with our ray inputs and clock stamps.
- One 1,024-thread block at 48 registers places 32 warps on one SM. OptiX picks its own block size, which limits it
  to 16 warps per SM for this workload.
- The scene (`raw/toolchain/build_min_bvh.py`) is one triangle behind 64 near-miss triangles. Their boxes contain the
  ray but the triangles miss it, which makes every active lane walk the same long path, ~17k cycles alone. That is
  long enough that no ray finishes before the unit fills.
- A warp that finds no free slots stalls on the first store of its rays into the RT unit. The clock read right after
  that store (`st0`) is the warp's admission time. Other stamps: `start` (before the sequence, after a barrier),
  `open`, `st7`, `go`, `ld1` (the first result load, when the walk is done) and `end`.

## Reproduce

Requirements: an otherwise idle NVIDIA GPU (tested on an RTX 5090, SM120, driver 580.126.09), CUDA 12.x or 13.x,
`g++`, and Python 3 with numpy for the probe. Redrawing the figures needs only Python with plotly and kaleido.

```
make -C raw/toolchain CUDA=/usr/local/cuda-12.8     # builds the driver-API launcher
python3 addendum/fig1_admission/collect.py           # A1, ~2 min: data/admission.csv + probe logs
python3 addendum/fig2_release/collect.py             # A2, ~10 s:  data/release.csv
python3 addendum/fig3_capacity/collect.py            # A3, ~10 s:  data/capacity.csv
python3 addendum/figures/plot_paper.py               # no GPU: redraws A1a, A1b, A2, A3 (.png, .pdf)
```

Each `collect.py` checks every lane's hit result against the intended pattern and stops if any differs. Each
`fig*/plot.py` draws a quick matplotlib version of its figure from the same CSV. The checked-in `data/` folders hold
the runs used in the addendum (2026-11-30). The SM clock was not locked (about 2.6 GHz); absolute cycle counts vary
with it, and the batch structure does not.

## Repository layout

| path | what |
|---|---|
| `addendum/fig1_admission/`, `fig2_release/`, `fig3_capacity/` | one folder per figure: `collect.py` (GPU), `plot.py` (matplotlib), `data/` (CSV and probe logs) |
| `addendum/figures/` | `plot_paper.py` and the figures as they appear in the addendum |
| `raw/toolchain/` | the probe: `raw_slots.py`, the cubin splicer `splice_vk.py`, the captured traversal block, the template cubin, the scene builder and the launcher `ttu_runner_link.cpp` |
| `raw/run_raw.sh`, `raw/analyze_raw.py`, `raw/reference/` | the earlier raw-instruction experiment set and its archived outputs |
| `optix_slots.cu`, `slots_device.cu`, `slots_params.h`, `Makefile`, `run.sh`, `analyze.py`, `reference/` | the OptiX experiment set and its archived outputs |

## The OptiX experiments

The OptiX set (`run.sh`) traces through `optixTraverse` with `%clock64` stamps around the call. It covers cases the raw
scene cannot build, such as short rays that report a hit, and it reproduces the full-warp case. It cannot place more
than 16 warps on one SM, which is too few to fill the unit with narrow warps.

```
make OPTIX=$HOME/Optix/NVIDIA-OptiX-SDK-9.0.0-linux64-x86_64 SM_ARCH=sm_120
./run.sh            # ~1 minute; writes out/*.txt and prints the analysis
```

| | configuration (16 warps on SM 0, DEEP=64) | result on the RTX 5090 |
|---|---|---|
| A | one warp alone; one warp of short hits alone | 9.1-9.4k; 4.8-4.9k cycles |
| B | 32 long rays per warp (512 rays) | 8 + 8 warps: two batches |
| C | 1 long ray + 31 root misses per warp | one batch |
| D | 1 long ray + 31 short hits per warp | one batch: hits release like misses |
| E | 4 or 8 long rays per warp, one per quarter-warp vs packed into one quarter | one batch in both: release is per ray, with no groups of 8 or 16 lanes |
| F | all lanes long, 20 / 16 / 12 / 32 active lanes | 12 + 4, one, one, 8 + 8 warps: slots counted per active lane |

In C and D, all 16 warps end within one walk time of each other. If each warp held its 32 slots until it completed,
the 512 slots needed would split the warps into the two batches of B. Each warp's end stamp still follows its last
ray. Knobs (environment variables of `optix_slots`): `LANES`, `SM`, `WARPS`, `DEEP`, `MIX=<k>` (lanes k.. are root
misses), `MIXHIT=1` (short hits), `MIXMASK=<hex>` (long lanes as a bit set), `PAIR=1` (the TPC partner SM traces too),
`MODE=trace`, `PRE`, `OUT`, `CAM=1` (the SDK camera and 2-D launch).

## Caveats

- One GPU (RTX 5090) and one driver.
- The scene is synthetic: every ray visits the same BVH nodes by construction.
- The probe relies on a traversal sequence captured from the driver and on a reverse-engineered BVH format.

## References

1. J. Pan, C. Avalos Baddouh, K. Z. Ee, and T. G. Rogers, "Ray-by-Ray: Fine-Grained Resource Management for GPU Ray
   Tracing Units," in *Proceedings of the 59th IEEE/ACM International Symposium on Microarchitecture (MICRO-59)*, 2026.
2. J. Pan, C. Avalos Baddouh, K. Z. Ee, and T. G. Rogers, "Ray-by-Ray: Fine-Grained Resource Management for GPU Ray
   Tracing Units," arXiv:2610.31630, 2026. Version 2 adds the addendum. <https://arxiv.org/abs/2610.31630>
3. C. Avalos Baddouh, M. Payer, and T. G. Rogers, "EoSS: Exploring SASS – A Systematic Framework to Explore NVIDIA's
   ISA," in *Proceedings of ASPLOS '27*, 2027, pp. 317-332. <https://doi.org/10.1145/3845814.3850082>

```bibtex
@misc{pan2026raybyray,
  title         = {Ray-by-Ray: Fine-Grained Resource Management for GPU Ray Tracing Units},
  author        = {Pan, Junrui and Avalos Baddouh, Cesar and Ee, Kai Ze and Rogers, Timothy G.},
  year          = {2026},
  eprint        = {2610.31630},
  archivePrefix = {arXiv},
  note          = {Version 2 includes the addendum on RT unit resource allocation}
}
```

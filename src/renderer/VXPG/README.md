# VXPG renderer

Voxel path guiding, ported from `SIByLEngine2023`'s `Addon::VXGuiding` and revised on
2026-12-26 against `VRPG/相关资料/VXPG/VXPG-faithful-implementation.md`. The renderer code is
the source of truth. The concrete fixes, tests and remaining gaps are recorded in
[`VXPG-faithful-implementation-log.md`](VXPG-faithful-implementation-log.md).

> **Result-version notice.** Every VXPG result produced before this revision is **superseded**
> for correctness, unbiasedness, quality or timing claims. Do not mix the old hash's numbers
> with this source. The old files remain on disk as history; the authoritative notice is
> `论文/VRPG/实验结果/SUPERSEDED_VXPG_FAITHFUL.md`.
>
> **Gate 2b extension notice (2026-12-26).** The earlier Gate 2 quick test covered guided
> second bounce only. This revision extends the same global-root power one-sample MIS to every
> deeper bounce. Gate 2 "second-bounce-only" evidence is historical; use
> `_protocol_assets/vxpg_faithful_20261226/gate2b_all_deeper_bounces/` for the deeper extension.
> This is a beyond-paper experiment, not the paper's original third/fourth-bounce method.

## Implemented pipeline

| Stage | Current behaviour |
| --- | --- |
| VBuffer | primary position/normal/material/voxel; `pixelData` is explicitly zero-filled at resource creation, so frame-0 light injection sees `info.w == 0` and safely injects no VPL |
| Light injection | first-indirect-vertex VPLs from the previous-frame BSDF record with an independent stream; directional NEE + emissive; per-voxel radiance/count |
| Geometry injection | conservative triangle voxelization; does **not** depend on `voxelVplCount`; writes per-voxel surface sub-AABB |
| Compaction | all `voxelCount` entries are considered; `litVoxelList` is allocated `voxelCount`; no 8192 semantic cap |
| Light tree | perfect balanced binary tree over `N=voxelResolution^3` leaf slots (heap indices); root 0 covers every positive leaf |
| KMPP clustering | all lit voxels; deterministic farthest-first seeding + 2 assign/update rounds; 32 clusters packed into aligned `N/32` blocks |
| Cluster roots | every block is an exact subtree of the perfect tree; `clusterRange` fits inside its root; the root can contain only same-cluster positive leaves (remaining leaves in the block are zero-weight padding) |
| Fallback | KMPP degenerate/overflow or `VXPG_KMPP=0` uses Morton order; the clustered fallback rewrites `voxelCluster` to the same Morton labels, so sampler/PDF/top-level agree |
| Per-SP importance | `Tbar * cluster total power` from actual VPL/SP pairs; 32-leaf top-level heap; sampler and PDF use the same mixture/labels |
| First bounce | guide + BSDF; one-sample, balance or power MIS; exact guide density `p(cluster|pixel) * p(leaf|clusterRoot) * p(direction|voxel)`; BSDF-direction guide query gated by the same surface sub-box support |
| Second bounce (`x2 -> x3`) | **global-root power-based VXPG guide** mixed with BSDF by one-sample 50/50 MIS; no per-SP Tbar/visibility in this selection |
| Deeper vertices (`x3->x4...`) | **Gate 2b beyond-paper extension:** every deeper step repeats the same global-root power-guide / BSDF one-sample 50/50 MIS. Still reuses the single first-bounce power tree; no per-bounce injection. |

### Second-bounce definition

For a shading point `x2` inside the voxel domain with a continuous BSDF, choose exactly one
technique with probability 1/2:

- **BSDF arm**: sample `x2 -> x3`; if it hits, evaluate
  `p_g = VXPG_PdfVoxelGuidingPower(...)` only when `x3` is inside the domain, its voxel owns a
  positive leaf and the positive BSDF ray passes through that leaf's surface sub-box. The
  one-sample weight is `2 * p_b / (p_b + p_g)`, so the throughput is
  `2 * f * cos / (p_b + p_g)`. A miss has `p_g = 0` and weight 2.
- **Guide arm**: draw a leaf from `treeNodes[0]` with probability `I_leaf / I_root` (Eq. 7 power),
  sample the spherical sub-box, and accept only if the traced hit lies in the sampled voxel and
  `f * cos > 0`. The proposal density is `p_g = (I_leaf / I_root) * p_sph`; the weight is
  `2 * p_g / (p_b + p_g)`. Invalid sample/hit/BSDF gives zero contribution, never a BSDF retry.
- **Ideal delta** (`Conductor`, `Dielectric`, including TIR): only the BSDF discrete direction
  exists. The guide branch probability is zero and the BSDF weight is 1; no continuous guide
  PDF is put in a delta denominator. The same rule is applied to first-bounce A/B and all
  deeper calls.
- The second-bounce one-sample scheme is **this implementation's choice** to obtain a guided
  unbiased estimator; the paper describes power-based voxel selection but not this exact MIS
  formula. It is independent of the first-bounce `misMode` selector.
- Every vertex advances its payload RNG state; deeper vertices use independent draws rather
  than reusing the primary sample direction.

### Gate 2b: all deeper bounces (beyond-paper extension)

Gate 2b applies the **same** global-root power guide and the **same** one-sample 50/50 MIS to
each later vertex `x_k` (`k >= 2`) that has another vertex to sample:

- `extraBounces = maxDepth - 2`. Depth index `d = k - 2` means transition `x_k -> x_{k+1}`:
  `d=0` is `x2->x3`, `d=1` is `x3->x4`, `d=2` is `x4->x5`, ...
- `maxDepth=2`: no extra bounce; `3`: one guided step `x2->x3`; `4`: two steps; `5`: three steps
  (`x2->x3`, `x3->x4`, `x4->x5`).
- At every deeper vertex the active mixture chooses BSDF or power guide with independent
  probability 1/2 and traces only the chosen arm. BSDF arm uses `2*f*cos/(p_b+p_g)`; guide arm
  uses freshly sampled `p_g`, `2*f*cos/(p_b+p_g)`, and accepted-hit rules identical to second
  bounce. Delta, outside-domain or guide-off vertices use BSDF only with weight 1.
- The power distribution is **always the shared first-bounce injection tree** at root 0. This
  simplified beyond-paper extension does **not** inject `x3`, `x4`, ... radiance or build a
  per-bounce power distribution as a full paper-style generalization would. It uses no
  per-superpixel Tbar/visibility at any deeper step.
- The shared `VXPG_DirectionalLightPT` helper evaluates NEE+emissive at a hit vertex and also
  pre-samples its BSDF continuation. A deeper BSDF arm uses that current-vertex pre-sample. A
  guide arm discards it and freshly calls `VXPG_SamplePowerVoxelGuiding`; only the chosen arm
  is traced, so the path budget stays one sample, not doubled. The `isExt` state is saved
  before the helper's BSDF draw so side effects from a discarded BSDF direction cannot leak
  into the guide arm.

This is **not** the paper's original deeper-bounce algorithm and must not be described as
third/fourth-bounce paper reproduction. The only paper scope is up to second-bounce indirect
illumination (`x2->x3`); everything beyond is this implementation's experiment.

The guided steps are enabled only when `maxDepth >= 3` and guiding is enabled. `maxDepth` is the
number of path vertices: `1` direct only, `2` primary + first indirect vertex, `3` adds guided
`x2->x3`, `4` adds guided `x3->x4`, `5` adds guided `x4->x5`, etc. `<bounce>` in XML is a
**legacy ignored alias**; only `maxDepth` is effective.

## Correctness fixes in this revision

- **Initialization:** `pixelData` (and diagnostics) are zero-filled on allocation/rebuild. Frame 0
  cannot read allocator garbage, and no VPL is injected until the next frame carries real BSDF
  samples.
- **Dirty lifecycle:** `guidingDirty` is cleared after the warm-up full rebuild. `rebuildPerFrame`
  is no longer an always-true condition. With `rebuildPerFrame=false`, frame 0 and frame 1 rebuild
  (frame 1 is the first frame with previous-frame VPLs), then light/VBuffer/tree/spixel stay
  frozen. Geometry keeps its own epoch and static cache.
- **Delta MIS:** `CallablePayload.isDelta` is set by the shared `BSDF_SAMPLE` for ideal
  `Conductor`/`Dielectric`; VXPG weights those BSDF samples by 1 and skips the continuous guide.
  Rough materials and `RoughPlastic` remain continuous and keep balance/power MIS.
- **KMPP coverage:** the 8192 semantic cap is gone. The compact list, signatures, seeds,
  assignment/update/sort and debug passes all use `litVoxelCount` / `voxelCount`; each test
  dump prints `processedLit`, uniqueness, inverse-map and cluster invariant counters.
- **Fallback labels:** the clustered fallback writes both the Morton leaf order and
  `voxelCluster`; sampler, PDF, top-level weights and debugging see one consistent cluster.
- **Root alignment:** topology is now a perfect balanced heap (not the global radix/LCA), and
  each cluster occupies an aligned power-of-two block. Overflow triggers the labelled Morton
  fallback, never a silent drop.
- **Static geometry cache:** geometry injection has its own dirty/cache state; it runs once in
  the static epoch (frame 0) and every frame for period/random dynamic geometry. It no longer
  requires a lit VPL voxel. Light/VBuffer/tree/spixel remain per-frame by default.
- **Timing:** GPU timestamps bracket the geometry dispatch range and print separately as
  `VXPG TIMING: geometry_injection=startup|per_frame frame=... gpu_ms=...`. `FZB_FRAME_LOG=1`
  prints `FZB FRAME: frame=... dt_ms=...`; with a cached static domain the steady-state frame
  excludes geometry injection. Startup and per-frame geometry are never added into one number.

## Runtime controls and diagnostics

- XML: `<maxDepth>`, `<spp>`, `<maxFrames>`, `<saveFrame>`, and `<VXPG>` children
  `voxelResolution`, `spixelSize`, `misMode` (0 one-sample, 1 balance, 2 power),
  `rebuildPerFrame`.
- Defaults: Release `64^3`, Debug `32^3`; `spixelSize=32`; `misMode=1`; `rebuildPerFrame=true`;
  KMPP and fuzzy superpixel enabled.
- `VXPG_GUIDE=0` disables guiding at both bounces for guide-off energy tests.
- `VXPG_KMPP=0` selects Morton clustering; `VXPG_KMPP_FORCE_FALLBACK=1` forces the clustered
  fallback branch for testing.
- `VXPG_SECOND_DIAG=1` enables per-frame **per-depth** one-sample/PDF counters:
  8 bounce depths × 21 uint fields (`VXPGShaderio.h`), reset every frame. The dump prints
  `DIAG_DEPTH index=d transition=xk->x(k+1) reached=... total=... bsdf_chosen=... guide_chosen=...`
  with guide invalid/same/other, miss/outside/BSDF-zero, BSDF hit/miss/invalid, delta/plain,
  PDF checked/mismatch/max-error/zero-denominator. `total` counts active mixtures only:
  `total = bsdf_chosen + guide_chosen`, `reached = total + delta_only + plain_fallback`.
- `VXPG_LIFECYCLE_LOG=1` prints frame/pass/geometry epochs and dispatch counts.
- `VXPG_DUMP_FRAME=<f>`, `VXPG_DUMP_FILE=<path>` dump tree/KMPP invariants and the last frame's
  stage counters at `preRender`.
- `VXPG_DEBUG=4096` enables first-bounce MIS/PDF diagnostics; `VXPG_DEBUG=65536` outputs the
  ideal material mask (red Conductor, green Dielectric, blue `primaryDelta`).
- The unused clamped `VXPG_PdfVoxelGuidingSmooth` MIS proxy was removed. Only the exact
  sampler density is used for guide MIS.

## Remaining paper-fidelity differences (P1, intentionally not hidden)

1. **Eq. 5 injection amount:** `VXPG_DirectionalLightPT` contributes a BSDF-weighted directional
   radiance + emissive maximum RGB, not literal irradiance `E(x2)`. It is a heuristic
   importance proxy: it changes proposal quality, not sampler/PDF unbiasedness.
2. **SLIC:** 3x3 lowest-gradient initialization + three assign/update rounds (tuned variant),
   not the supplemental 32x32 tile-centre initialization + single assignment.
3. **KMPP seeding/iterations:** deterministic farthest-first + two assign/update rounds, not
   probabilistic K-means++ + one assignment.
4. **Fuzzy 4 nearest:** four candidates come from the local 3x3 superpixel-cell neighbourhood
   with deterministic pixel/position jitter, not the global four nearest by the paper's full
   specified distance.
5. **NEE/light types:** only directional lights are handled analytically by VXPG's NEE;
   `<useNEE>` is not consumed by VXPG. Point/area light generalization is not implemented.
6. **Evaluation protocol:** `spp` is an independent-sample count; `maxFrames` is progressive
   averaging (`alpha=1/(frameIndex+1)` for `>2`, rolling 0.5 for `2`, independent for `1`).
   No current config should be described as the paper's original constant-budget capture without
   restating `maxDepth`, `spp`, `maxFrames`, resolution and voxel size.
7. **Depth extension (Gate 2b, beyond paper):** all deeper vertices through `maxDepth` use the
   same one-sample 50/50 BSDF/global-power-guide MIS, but always with the shared first-bounce
   power distribution and no per-bounce injection. Only `x2 -> x3` is claimed as the paper's
   second-bounce power-guided step; do not claim the paper's third/fourth-bounce method.
8. **Tree shapes / SLIC / KMPP tuned variants** are proposal-quality differences; the automatic
   tests check the correctness invariants and quick energy/MSE behavior, not full convergence of
   every scene or same-cost parity with the paper tables.

## Verification entry points

- Debug + Release source/build hashes, backup manifest and commands live in
  `论文/VRPG/实验结果/_protocol_assets/vxpg_faithful_20261226/`.
- Gate 1 dumps (`gate1/`): pixelData/zero-frame safety, geometry-cache lifecycle, KMPP normal,
  KMPP=0, forced fallback, PDF equality and delta-material energy.
- Gate 2 dumps (`gate2/`): historical second-bounce-only counters/PDF/delta/depth-3 energy and
  quality checks (superseded as "current deeper-guide" evidence by Gate 2b).
- Gate 2b (`gate2b_all_deeper_bounces/`): per-depth counters/partitions/PDF/delta tests at
  maxDepth=2/3/4/5, Release+Debug builds, and veach-ajar-2 depth3/4/5 guide-on/off energy,
  same-depth local PT references, FLIP and MSE.
- Gate 4-limited convergence (all-deeper-guided, six canonical static scenes, 1280×720,
  maxDepth5, 2000-frame target/snapshot2001, VXPG only): see
  `论文/VRPG/实验结果/E2_unbiased/vxpg_faithful_2000/`. This is a single-seed closeness check,
  not a formal multi-seed unbiasedness or timing experiment.
- No formal E3/E4/E5/E7/E8/E9/E10 rerun was started; that is Gate 4 and needs explicit user
  confirmation.

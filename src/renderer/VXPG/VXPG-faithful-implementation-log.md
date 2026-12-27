# VXPG faithful implementation log (2026-12-26)

This is the execution record for `VRPG/相关资料/VXPG/VXPG-faithful-implementation.md`. The
backup, raw dumps, configs, logs and scripts are under
`论文/VRPG/实验结果/_protocol_assets/vxpg_faithful_20261226/`. **No commit was made, no old
formal result was overwritten, and no VRPG algorithm or PT reference source/file was changed.
A later same-day Gate 2b extension generalizes the global power guide to all deeper bounces;
its record is below. A separate Gate 4-limited six-scene 2000-frame VXPG convergence check
was then run in `E2_unbiased/vxpg_faithful_2000/` (single seed, not a formal E3/E10 rerun).**

## Gate 0 — backup and baseline

- Full pre-change source snapshot: `_protocol_assets/vxpg_faithful_20261226/source_before/`
  (359 source files, 464,972,226 bytes; file hashes in `source_before/sha256.txt`).
- Current Release exe/config backed up before editing:
  exe `551AB2B0D781A237EABED917A572320208052FE6259B113F1B7C2A24F274D9BB`;
  rendererInfo `F94C3AA9841F10CCE1870597843B990E036276A9017F446DB81781CD1E17BC8E`.
- Paper PDF/extracted text hashes were saved in `baseline_hashes.txt` and stayed unchanged:
  VXPG.pdf `5269640A…D0B7`, supplemental `BCC16E52…9E04`, extracted paper `31FF108F…F335`,
  extracted supplement `68D47B51…506D`.
- Baseline Debug incrementally built successfully (`gate0_debug_build.log`; pre-edit Debug exe
  `10C57FFD…F772`). Release was left at the pre-edit / Gate-0 baseline until edits began.
- Pre-change lit-voxel probes (`VXPG_DUMP_FRAME=2`, 64³, one sample/frame, low-resolution smoke):
  `veach-ajar-2=126`, `veach-mis=80`, `dining-room=705`, `bedroom=211`,
  `staircase_change=39`, `WhiteRoom=118`, `veach-ajar-dynamic=168`,
  `staircase-dynamic=15`. At 640x360 dining lit `1627`; at 1280x720 WhiteRoom lit `646`.
  These are baseline observations, not final-model acceptance numbers: the old implementation
  capped its compact list at 8192, so low-sample probes alone cannot prove the cap harmless.
  A post-fix stress probe at 1920x1080, 128³, `VXPG_SV_JITTER=2` produced **17,597 lit voxels**
  and covered every one (below).
- Observed environment drift: `VXPG-faithful-implementation.md` was present/read at the start;
  its baseline hash was `1D861A48…9457`, then its mtime/hash changed externally at 04:55:01 to
  `6A920569…D3D7B8` (now 258 lines). This session did not write that document. No paper PDF or
  extracted text changed.

## Gate 1 — P0 correctness (implemented and tested)

### 1. Deterministic pixelData initialization (2.1)

- `VXPG.cpp:354-355`: after allocating/before submitting the one-shot init command,
  `vkCmdFillBuffer(pixelDataBuffer, …, 0)` and the diagnostic scratch buffer are zeroed.
- `VXPG.cpp:352-...` keeps the existing `pd.info.w==0 => return` guard in
  `vxpgLightInjectMain`. Frame 0 now deterministically injects nothing.
- **Evidence:** `gate1/frame0_geometry_dump.txt` has `litVoxels=0, totalVpls=0` while
  `boundedVoxels=2911`; frame 1 rebuild normal (`probe_dump.txt`) has 59 lit VPL voxels.
  Release and Debug smoke logs have no validation errors/messages.

### 2. guidingDirty lifecycle and explicit freeze (2.2)

- `VXPG.cpp:1864-1912`: separated `structureRebuild`, geometry epoch, and light/VBuffer gating.
  Default `rebuildPerFrame=true`: light/VBuffer and tree/KMPP/spixel run every frame.
- `VXPG.cpp:1903-1912`: `guidingDirty` is cleared only after a successful full structure rebuild at
  frame index > 0. Frame 0 has no prior BSDF records, so keeping dirty through frame 1 avoids
  freezing an empty guide.
- Explicit `rebuildPerFrame=false`: frame 0/1 warm-up rebuild, then light/VBuffer/tree/spixel
  stop; geometry remains cached for a static domain.
- **Evidence:** `gate1/static_lifecycle_dump.txt` and its stderr:
  `light_frames=2, vb_frames=2, geometry_dispatches=1, structure_rebuilds=2, guiding_dirty=0`;
  no passes execute on frames 2–4; `VALIDATE processedLit=59 … all mismatch counters=0`.
  Dynamic `gate1/dynamic_lifecycle_dump.txt` (pre-final lifecycle run): geometry dispatch count=2 after two
  rendered frames, `dynamic_geometry=1`; geometry is never wrongly reused.
- Static geometry GPU timing: one startup timestamp (`gpu_ms` ≈19–26 ms on these tiny probes,
  hardware/driver-dependent); dynamic test printed separate `per_frame` ≈19.6 ms.

### 3. Delta BSDF MIS (2.3)

- `pathTracingCommon.slang:56,1414`: added `CallablePayload.isDelta`; `BSDF_SAMPLE` sets it true
  for ideal `Conductor` and `Dielectric` (TIR included), false for diffuse/rough/plastic.
- `VXPGCommon.slang:653`: `VXPG_IsDeltaMaterial`; `VXPG.slang:323-...` guide mixture active only
  for non-delta; selection probability is 1 for delta/non-guideable vertices (not a wasted half
  of a 50/50 mixture); BSDF delta weight is exactly 1; no guide PDF is evaluated in its
  denominator. First-bounce A/B and the second-bounce BSDF arm obey the same rule.
- First-bounce one-sample misses now divide by the actual BSDF selection probability; pure BSDF
  guide-off paths use c=1.
- **Evidence:** `gate1/gate1_delta_mask_bedroom_f1_linear.txt` (blue = `primaryDelta`) marks 654
  ideal-material pixels in frame 1 (603 in frame 0). Frame-1 single-frame energy:
  guide-on and guide-off are **bit-identical on all 654 delta pixels**, max RGB difference
  **0.0** (`gate1/gate1_d2_energy.json`, `bedroom_frame1_delta_check`). The 32-frame averaged image
  had 39 mask-boundary pixels whose subpixel jitter hits a different material later; this is why
  the targeted check uses the same frame's mask. All 14,400 pixels are finite.
- Balance-mode first-bounce energy smoke (32 frames): veach-ajar-2 on/off ratio 1.00825;
  bedroom (contains delta pixels) 1.000351 overall; no NaN/Inf.

### 4. KMPP without silent truncation, consistent fallback, exact roots (2.4)

- `VXPGShaderio.h`: deleted `VXPG_KMPP_MAX_VOXELS=8192`; `VXPG.cpp:330` allocates the compact list
  as `voxelCount`; `VXPG.cpp:1589,1603` assign/signature dispatch limits use `voxelCount`;
  all `litCount = litVoxelCount[0]` in `VXPGPasses.slang` (list, signatures, seeding, assignment,
  update, sort, debug) no longer truncate.
- `VXPGPasses.slang:344-...`: replaced the radix/Karras topology with a perfect heap-indexed
  balanced binary tree over all N power-of-two leaves; root 0 covers every positive leaf.
  Removed the obsolete `VXPG_DetermineRange/FindSplit` helpers.
- `VXPGPasses.slang:403-...` (`VXPG_NodeRange`) uses heap-depth block ranges; every aligned
  `N/32` cluster block is an exact subtree. `vxpgClusterSortMain` packs each cluster into its own
  block; overflow is rejected by the fallback test instead of dropping a voxel.
- `VXPGPasses.slang:1319`: fallback now also writes `voxelCluster[flat]` to the Morton label; sampler,
  PDF, top-level weights and debug read the same labels. `flags & 32768`
  (`VXPG_KMPP_FORCE_FALLBACK=1`) forces this path for tests.
- **Evidence (Gate 1):** Release 64³ veach-ajar-2 normal: 126 lit / 126 processed / 126 unique,
  `leafMapMismatch=slotInverseMismatch=clusterLabelMismatch=clusterRootMissing=clusterRootCoverage=clusterRootForeignPositive=clusterRootSumMismatch=0`.
  KMPP=0: 126 leaves mapped, all counters 0 (compact list intentionally unused).
  forced fallback: 126 processed, 262144 mapped slots, all label/root counters 0. Debug 32³:
  same three cases (59 lit) all counters 0. Final Release/Debug d3 smoke: 59 lit, all 59
  processed/unique/mapped, all counters 0.
- **Stress above old cap:** `gate1/stress_dining_1920_v128_jitter2_dump.txt`: 128³,
  `litVoxels=17597`, `processedLit=17597`, `listUnique=17597`, `listInvalid/Duplicate=0`,
  `leafMapMismatch=0`, `mappedSlots=17597`, `clusterLabelMismatch=0`, all root coverage/sum/foreign
  counters 0. With artificial SV jitter 2, 10,332 of those lit bins have no geometry sub-bounds
  and therefore zero importance (a proposal-support artifact, not a dropped list item); all
  17,597 are in the KMPP input/list and all positive leaves satisfy the root invariants.
- **Evidence (PDF):** `gate1/r64_pdftest_dump.txt`: guide samples 12,649, invalid ratio 0,
  `guide.pdf/exact` all within 1e-5, `max_rel_err=8.34e-7`. Debug 32³: 12,248 samples,
  max relative error `5.96e-7`. Every BSDF-direction support-bad count is 0.
- Limitation of this quick gate: the observed normal-scene lit counts are far below 8192; the
  128³ stress case is what actually exercises >8192. No claim is made about GPU timing parity for
  that deliberately jittered stress case.

### 5. Static geometry cache and timing separation (2.5)

- `VXPGPasses.slang:169-...`: geometry injection no longer skips `voxelVplCount==0`; bounds are
  independent of light injection. `VXPG.cpp:1479-...` splits light, geometry and structure clears;
  `VXPG.cpp:1865,1894-1900` uses a separate `geometryDirty/geometryCacheValid` epoch (header
  `VXPG.h:148-149`). Static geometry runs once; period/random geometry (`periodInstanceCount +
  randomInstanceCount > 0`) runs every frame.
- `VXPG.cpp:1526-...` records two GPU timestamps around the geometry dispatch range; `pollGeometryTiming`
  (`VXPG.cpp:418`) prints `VXPG TIMING: geometry_injection=startup|per_frame frame=… gpu_ms=…`.
  `VXPG_LIFECYCLE_LOG=1` prints dispatch counts. FZB's `FZB_FRAME_LOG=1` wall-clock frame intervals
  are the per-frame series; steady-state frames after the single static geometry dispatch do
  not include geometry injection. Startup and per-frame geometry are never summed.
- **Evidence:** static lifecycle: `geometry_dispatches=1` at frame 0, startup GPU timestamp only;
  frame 0 zero VPLs but 2911 bounded voxels (independent geometry); dynamic lifecycle: dispatch
  count grows every frame and both startup/per-frame GPU lines appear.

### P1 differences deliberately left as documented limitations

These are not claimed as paper-faithful exact reproductions (details in README):
Eq5 uses BSDF-weighted max RGB radiance/emissive proxy rather than literal irradiance; SLIC uses
3x3 low-gradient init + 3 assign/update rounds; KMPP uses deterministic farthest-first seeds + 2
iterations; fuzzy four nearest is local 3x3 with jitter rather than global four nearest; NEE only
handles directional lights and XML `<useNEE>` is ignored; `spp/maxFrames` are current code
semantics, not the paper's original constant-budget setup; paths deeper than x3 use plain BSDF +
NEE and are explicitly an extension. Doc/README comments and the obsolete Smooth MIS proxy were
cleaned up; they changed no proposal math.

## Gate 2 — second-bounce guiding (implemented and tested)

> **Historical second-bounce-only record.** The Gate 2 counters/results below describe the
> state before Gate 2b (see later section). They are preserved as history for the d3
> regression, but “only x2→x3 guided / deeper plain BSDF” is superseded for the current code by
> Gate 2b. The diagnostic schema is now per-depth; old `DIAG ...` dump lines are not the
> current format.

### Implementation

- `VXPGCommon.slang:1172-...` adds a robust positive ray/sub-box test; `:1200-...` adds
  `VXPG_SamplePowerVoxelGuiding`: traverse from global root 0 with leaf probability
  `I_leaf/I_root`, sample the same `VXPG_VoxelSurfaceBounds` spherical sub-box, return proposal
  `p_power * p_sph`; rejects current voxel / unlit leaf / zero-PDF leaves as explicit reasons.
- `VXPGCommon.slang:1257-...` adds `VXPG_PdfVoxelGuidingPower`: global-root leaf probability ×
  sub-box spherical density, nonzero only for a positive leaf and a positive ray passing through
  the surface sub-box. No Tbar/visibility term is used and no per-SP top-level tree is read.
- `VXPG.slang:500-...`: x1→x2 remains an independent BSDF sample for deeper paths; its x2
  direct/emissive contribution is owned by first-bounce A/B. A miss at x1→x2 is **not** added
  again here (the old duplicate sky path was removed). At x2:
  - `VXPG.slang:522-...`: ideal delta → plain BSDF only, weight 1.
  - non-delta in-domain/guide-on → selection probability 1/2 BSDF vs 1/2 power guide.
  - BSDF arm: evaluate guide density only in-domain/positive leaf/sub-box support
    (`VXPG.slang:565-...`); throughput `f cos * 2/(p_b+p_g)`; miss uses weight 2; failures zero.
  - guide arm: power sample, accept hit in sampled voxel and `f cos>0`; contribution uses
    `f cos * 2/(p_b+p_g)` (`:661`); invalid sample/hit/BSDF gives zero, no retry.
  - x3 gets directional NEE + emissive, then existing plain BSDF+NEE continues only for
    `maxDepth>3` (`:674-...`). Each vertex receives the advanced RNG state.
- `VXPGShaderio.h:205`, `VXPGCommon.slang:93-...`, `VXPG.cpp:338`: per-frame 64-uint diagnostic
  buffer and `VXPG_SECOND_DIAG=1` counters. `VXPG.cpp:998` prints counters.
- `<bounce>` is ignored; `maxDepth` is the single path-length control. `maxDepth=2` runs no
  second bounce; `maxDepth=3` maps to the paper's two-bounce (x1,x2,x3) test; >3 is an explicit
  plain-BSDF extension. `VXPG_GUIDE=0` disables guiding at both bounces.

### Correctness evidence

Final Release/Debug smoke (`gate2/final_Release_dump.txt`, `gate2/final_Debug_dump.txt`), veach-ajar-2
160x90, 32³, one frame with post-warmup guide:

| counter | Release | Debug |
|---|---:|---:|
| second_total | 14127 | 14127 |
| bsdf_chosen | 7020 | 7020 |
| guide_chosen | 7107 | 7107 |
| guide_accept | 4622 | 4606 |
| guide_invalid_leaf / same_voxel / other_invalid | 0 / 8 / 202 | 0 / 5 / 213 |
| guide_miss / guide_outside / guide_bsdf_zero | 222 / 2035 / 18 | 228 / 2044 / 11 |
| bsdf_hit_accept / bsdf_miss / bsdf_invalid | 6906 / 55 / 59 | same |
| delta_only / plain_fallback | 0 / 0 | 0 / 0 |
| pdf_checked / pdf_mismatch / max_err_ppm | 4622 / 0 / 2 | 4606 / 0 / 1 |

Partition checks: BSDF arm `7020=6906+55+59`; guide arm
`7107=4622+0+8+202+222+2035+18` (Release); total `14127=7020+7107`. Every accepted guide is
checked against `VXPG_PdfVoxelGuidingPower`; max relative error is 2 ppm = 2e-6 (Release),
1 ppm = 1e-6 (Debug), both < 1e-5.
`pdf_zero_denom=0`. BSDF-selected directions had positive p_g in 189 cases in each build.

Additional cases:

- `gate2/gate2_d2_regression_dump.txt`: maxDepth=2 second_total=0, all second-bounce counters 0;
  first-bounce KMPP/PDF invariants stay green.
- `gate2/gate2_bedroom_d3_dump.txt`: delta-only x2 count **287**, second_total 12905,
  BSDF+guide=6335+6283=12618, guide accept 1952, pdf_checked=1952, pdf_mismatch=0 (max 1 ppm),
  zero denominator=0; guide sum 1952+0+0+41+0+4272+18=6283.
  This proves the delta bypass is exercised at the second vertex too.
- `gate2/gate2_d4_smoke_dump.txt`: maxDepth=4 executes without compile/validation/NaN errors;
  second_total/arms unchanged, counter partition holds, output PNG is nonempty (min0 max255).
- `gate2/gate1` energy smoke uses maxDepth=3 and explicitly reports the one-sample design in
  README; no claim that the paper gave this exact MIS formula.

### Unbiased energy / MSE / FLIP check

All numbers are in `gate2/gate2_energy.json`, `gate2/gate2_energy_summary.csv`,
`gate2/flip_metrics.csv`. Scene veach-ajar-2, 160x90, 64³, spixel16, maxDepth=3, spp=1,
first-bounce balance, second-bounce one-sample, maxFrames=64. Three independent offsets per arm
(0, 100000, 200000). Fresh PT reference: same scene/resolution, maxDepth=3, NEE-off, spp=1,
**1024** accumulated frames, linear mean 0.4642343105 (the earlier 64-frame PT reference was
only used to discover that MSE was dominated by reference noise; 1024 is the reported one).

- Guide-on mean luminance: 0.465338919, 0.465639157, 0.464778406 (all finite).
- Guide-off mean luminance: 0.464879051, 0.463001252, 0.463986999 (all finite).
- On/off mean difference +0.00129639, sample SD over 3 offsets 0.00117355, **mean SE 0.00067755**;
  paired ratios 1.000989, 1.005697, 1.001706 (mean 1.002797). Each image's per-pixel diff is
  <1.6 spatial SE. The 3-seed difference is ~1.91 SE (df=2 95% interval contains 0); all values
  are far from a systematic darkening. Mean guide-on/PT=1.00279, guide-off/PT=0.99989.
- MSE vs PT1024 (linear luminance): guide-on 0.021907 / 0.025316 / 0.031355; guide-off
  0.044132 / 0.046821 / 0.045115 → **guide-on lower in all 3**.
- Offline FLIP vs the fresh PT1024 tonemapped image (same 160x90/ppd): guide-on wmedian
  0.176668 / 0.184260 / 0.179902; guide-off 0.285733 / 0.294025 / 0.286411; guide-on lower in
  **3/3**, mean also lower 3/3. (FLIP tries `build/FLIP_OFFLINE` images via ASCII copy; source
  binary/References untouched.)
- Gate 2 **passes the quick validated criteria**: counters prove the guide actually runs,
  accepted-guide PDF matches (≤2e-6), delta x2 bypass works, on/off energy is within the
  limited 3-seed error, no NaN/Inf, and MSE/FLIP are better than guide-off on all tested seeds.
  This is a small 160x90/c`64³` quick test, not a new paper-scale evaluation.

## Gate 2b — all deeper bounces, beyond-paper extension

### Scope and implementation

- **Not paper-faithful third/fourth bounce.** Paper §5.5 only implements up to second-bounce
  indirect and a full later-bounce extension would inject x3/x4 etc. This Gate 2b extension
  always reuses the **same shared first-bounce injected voxel power tree at global root 0**;
  there is no per-bounce injection, no new distribution per bounce and no per-SP Tbar/visibility.
- `VXPG.slang:686-...`: every deeper step `b=1..extraBounces-1` (x3→x4, x4→x5, ...) now runs the
  same one-sample 50/50 global-power/BSDF MIS until the `maxDepth` vertex limit. `extraBounces =
  maxDepth-2`: d2 has no extra step; d3 has x2→x3 only; d4 adds x3→x4; d5 adds x4→x5.
- Each deeper vertex enters the same mix only if in voxel domain, guide enabled and current
  material not delta. Delta/outside/guide-off falls to BSDF-only c=1 weight1
  (`VXPG.slang:692-...`).
- BSDF arm: pre-sampled current-vertex BSDF direction is the BSDF sample; with active mixture
  use p_g global power query only in-domain/positive leaf/sub-box support and throughput
  `f cos * 2/(p_b+p_g)`; miss weight2; invalid p_b or denominator gives zero.
- Guide arm: the previously pre-sampled BSDF direction is **discarded**; a fresh
  `VXPG_SamplePowerVoxelGuiding` is drawn using the advanced seed. Accepted-hit and BSDF-weight
  rules exactly match second bounce; failure/miss/outside/zero-BSDF is zero, no BSDF retry and
  no second ray trace. One-sample path budget remains one traced arm per bounce.
- `VXPG_DirectionalLightPT` still evaluates direct NEE+emissive and pre-samples BSDF at each
  vertex. `isExt` is saved before the pre-sample: guide arm uses the pre-sample medium state and
  its freshly sampled direction; BSDF arm keeps the post-chosen-BSDF state (important for rough
  dielectric). An intermediate draft used the pre-BSDF state for the BSDF arm too; it was caught
  during self-review, fixed at `VXPG.slang:754`, and partial runs from that draft were moved to
  `gate2b_all_deeper_bounces/logs/discarded_energy_before_isext_fix/` and excluded from every
  statistic. Final outputs use the fixed source.
- `VXPGShaderio.h:11-33`: 8 depths ×21 uint fields, buffer168 uint (`VXPG.cpp:338,790`);
  `VXPG.cpp:998-...` prints `DIAG_DEPTH index=d transition=xk->x(k+1) ...`. `total` counts active
  mixtures; `reached=total+delta_only+plain_fallback`; invalid total/same/other is nested.

### Build and per-depth correctness

- Release exe `B2A6E01E…3BBA36`; Debug exe `25C54AD1…7247A22`; both built incrementally with no
  compile/link error. Final Release and Debug smoke runs had no `Error compiling`, `VK_ERROR`,
  `Validation Error` or failed compile; runtime shader compile included both VXPG shaders.
- `scripts/validate_depth_counters.py` parsed all final dumps: **every partition/PDF check passed**
  (`metrics/depth_counter_validation.json`). `reached=total+delta+plain`,
  `total=bsdf_chosen+guide_chosen`, guide chosen=accept+invalid+miss+outside+BSDF-zero,
  invalid=same+other, BSDF chosen=hit+miss+invalid, pdf_checked=guide_accept, mismatch=0,
  max error≤10 ppm, zero denominator=0.
- Release d2: all depth counters zero (old regression). Release/Debug d3: only depth0 active.
  Release d4: depths0/1 active. Release/Debug d5: depths0/1/2 all have guide_chosen>0;
  depths3..7 remain zero (no mixed/overflow).
- Final Release d5 (veach-ajar-2, one-frame diagnostic smoke):

| depth | transition | reached | total | bsdf chosen | guide chosen | guide accept | guide invalid (same+other) | guide miss/outside/BSDF-zero | BSDF hit/miss/invalid | PDF checked/mismatch/max | delta/plain |
|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---|---|
| 0 | x2→x3 | 14127 | 14127 | 7020 | 7107 | 4605 | 209 (7+202) | 222 / 2055 / 16 | 6906 / 55 / 59 | 4605 / 0 / 2 ppm | 0 / 0 |
| 1 | x3→x4 | 11511 | 11511 | 5698 | 5813 | 2943 | 283 (80+203) | 700 / 1868 / 19 | 5528 / 115 / 55 | 2943 / 0 / 2 ppm | 0 / 0 |
| 2 | x4→x5 | 8471 | 8471 | 4217 | 4254 | 2375 | 192 (46+146) | 413 / 1264 / 10 | 4092 / 72 / 53 | 2375 / 0 / 2 ppm | 0 / 0 |

  Release d4(depth1) likewise closed: total11534=5714+5820, guide accept2926, invalid273,
  pdf_mismatch0 max2ppm. Debug d5 had all three depths active with pdf_mismatch0 max2ppm;
  exact values are in `logs/final_debug_d5_dump.txt` and validation CSV.
- Delta-material deeper test: bedroom maxDepth5 Release (`logs/final_bedroom_d5_dump.txt`)
  has `delta_only = [287,188,124]` at depths0/1/2. `reached-total` equals those values; delta
  vertices never enter total/BSDFchosen/guidechosen. All guide PDF checks mismatch0/max1ppm.
- maxDepth3 regression versus Gate 2: Release smoke total/arm structure unchanged
  (`14127=7020+7107`), PDF mismatch0/max2ppm. Energy on three offsets old mean0.4652521605 vs
  new0.4655516433 (relative +0.064%, within run-to-run variation; old/new SE scale ~5e-4);
  guide-off mean is exactly unchanged at0.4639557673. Old Gate2 output files are untouched but
  historical/superseded for deeper claims (`SUPERSEDED_SECOND_BOUNCE_ONLY.md`).

### Energy / quality at depth 3, 4, 5

veach-ajar-2, 160x90, voxel64, spixel16, spp1, maxFrames64, first-bounce balance, local PT
validation references generated fresh for each depth at1024 frames/NEE-off/spp1 using unchanged
PT (d3 copied from Gate2's local PT1024). On/off each3 offsets (0,100000,200000). All18 final
runs rc0,0 errors, all images finite. Full rows:
`gate2b_all_deeper_bounces/metrics/energy_quality_by_seed.csv`.

| depth | guide-on mean lum ± sample SD | guide-off mean lum ± sample SD | on−off mean ± SE | on/off | on/PT | off/PT |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 0.465551643 ±0.000746711 | 0.463955767 ±0.000939289 | +0.001595876 ±0.000411413 | 1.003441 | 1.002838 | 0.999400 |
| 4 | 0.492559024 ±0.000820868 | 0.491694770 ±0.001044006 | +0.000864254 ±0.000922690 | 1.001762 | 1.001193 | 0.999437 |
| 5 | 0.509481194 ±0.000471447 | 0.508284966 ±0.001770576 | +0.001196227 ±0.000979118 | 1.002361 | 1.002022 | 0.999670 |

The small positive on−off differences are within the three-seed uncertainty (df=2 95% t
critical 4.303; t ratios 3.88/0.94/1.22); they are not a claim of zero bias or proof of
unbiasedness. Across seeds guide-on is closer to PT in mean for d4/d5 and both are within
about 0.3% for d3–d5.

| depth | MSE_srgb on / off (avg3) | MSE_linear on / off (avg3) | FLIP wmedian on / off (avg3) | FLIP mean on / off (avg3) | on better |
|---:|---:|---:|---:|---:|---:|
| 3 | 0.011463608 / 0.059312859 | 0.005864032 / 0.018020955 | 0.180737530 / 0.288723002 | 0.142044507 / 0.228050433 | 3/3 all |
| 4 | 0.012057782 / 0.060289421 | 0.007430124 / 0.020272202 | 0.185024480 / 0.275393208 | 0.149322362 / 0.221559989 | 3/3 all |
| 5 | 0.012175180 / 0.057687232 | 0.008467952 / 0.021180490 | 0.185933068 / 0.267846177 | 0.151228215 / 0.216642719 | 3/3 all |

Guide-on is better than guide-off on all3 seeds for each depth and each of the four quality
metrics; no quality regression was observed in this small scene. This shows a variance/quality
benefit from the deeper guide in this test, not that every scene or paper-scale run improves.
FLIP used the repository's `flip_offline.exe` same evaluator on tonemapped PNGs
(`metrics/flip_metrics.csv`). MSE_srgb/MSE_linear match the built-in MSE evaluator enabled in
every energy run: final logged frame63 values vs Python recomputation differ by ≤5.4e-14
(18/18 runs; `metrics/energy_quality_summary.json` includes the crosscheck). Built-in FLIP/MSE
metrics or energy means are not official timing or a new reference standard.

## Gate 3 — docs / old-data status

- `src/renderer/VXPG/README.md` rewritten for current source: implemented/unimplemented, formulas
  and one-sample choice, maxDepth mapping, legacy `<bounce>`, static cache/timing and every P1
  limitation.
- `论文/VRPG/实验结果/SUPERSEDED_VXPG_FAITHFUL.md` and a top notice in the results README mark all
  pre-2026-12-26 VXPG evidence superseded. Old files were not deleted or overwritten.
- `_protocol_assets/vxpg_faithful_20261226/README.md` + `RESULTS.md` give the artifact map and
  compact results; raw logs/configs/dumps are kept.
- Gate 2b adds `gate2b_all_deeper_bounces/README.md`, `RESULTS.md`, `SUPERSEDED_SECOND_BOUNCE_ONLY.md`,
  per-depth raw dumps/counters, local PT depth3/4/5 validation references and energy/FLIP/MSE metrics.
  Old Gate 2 second-bounce-only files stay unchanged but are marked historical/superseded for current
  deeper-guide claims. `SUPERSEDED_VXPG_FAITHFUL.md` also records the deeper-extension status.
- No formal multi-seed E2/E3/E10 rerun was started. The separate Gate 4-limited single-seed
  2000-frame VXPG convergence check is recorded in `E2_unbiased/vxpg_faithful_2000/`.

## Final clean hashes (also `final_hashes.txt`)

- VXPG.cpp `0E96C5A5…18C67B`
- VXPG.h `DD813B87…8E2C30`
- VXPGShaderio.h `39FBFBE3…4A1F56`
- shaders/VXPG.slang `7821F98C…8E4CD`
- shaders/VXPGCommon.slang `396E53C3…360B24`
- shaders/VXPGPasses.slang `154C255C…243A5EB`
- shared pathTracingCommon.slang `3FF7CE6E…301DDB`
- Release exe `B2A6E01E5F76668FBA2F4D78B0D3EEA172A204D8B6632A0A2D795EF7FC3BBA36`
- Debug exe `25C54AD163410524C135989595B120F7C75DF7F33A4AE3891646989627247A22`
- rendererInfo restored `F94C3AA9841F10CCE1870597843B990E036276A9017F446DB81781CD1E17BC8E`

`git diff` for this task is limited to the 8 files above under `src/renderer/VXPG/` plus the
one shared delta-flag interface in `src/feature/PathTracing/shaders/pathTracingCommon.slang`
(plus added evidence/notice documents under the results protocol directory and the results-root
notice). Existing VRPG edits in the working tree predate this task and were not changed by it.
Gate 2b changed no shared BSDF code; VXPGPasses shader bytes are unchanged from Gate 2.
Gate 2b final file hashes are also in
`_protocol_assets/vxpg_faithful_20261226/gate2b_all_deeper_bounces/hashes/after_hashes.txt`.

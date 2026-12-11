#ifndef RESTIR_PT_SPATIAL_SLANG
#define RESTIR_PT_SPATIAL_SLANG

// M2 spatial pass (DEPTH3_CONTRACT §8): reconnection-based reuse with the Eq 52 shift Jacobian and
// the *spatial* MIS -- the defensive generalized pairwise weights of ReSTIR PT (paper Eq 38,
// doc01.txt:1512-1532) with |R| = 1 and M = 1 + k slots (rejected slots still occupy a slot).  The
// temporal c/(1+c) "confidence" semantics must NOT appear here: those weights do not sum to 1 over
// the slots and bias the estimate (RESTIR_PT_SPATIAL_MIS=1 reproduces that mistake as the negative
// control).  The neighbour's suffix (x2, omega2, Le(x3)) is reconnected to OUR receiver; J converts
// the source density into ours and goes into the candidate weight, never into the target.
//
// Buffer roles are mirrored on purpose: the host binds the *other* parity set for this pass, so
//   reservoirDst (binding 1) = the slot that is free this frame (it was "prev" for temporal), and
//   reservoirSrc (binding 2) = this frame's temporal output (it was "cur").
// That is why spatial can gather this frame's neighbours without a third buffer, and why shade must
// read the slot this pass writes (the host's "final buffer index").
//
// =============================================================================================
// TEST-ONLY T1 SWITCH: SPATIAL_TECH_MIS (pushConst.spatialTechMis, default 0)
//
// Purpose: validate the T1 hypothesis that the spatial reconnection target is systematically
// OVERESTIMATED.  The legacy reconnection target below is BARE (f = bsdf1*cos1*bsdf2*cos2Out*L_k)
// while the quantities it is compared/merged with are NOT: nb.pHat and candPj were produced by
// initialMain WITH the last segment's technical MIS factor m_t (Course Notes Eq 6.16-6.18).  The
// candidate target is therefore high by ~1/m_t, i.e. the bias is positive.
//
// With spatialTechMis == 1 the SAME m_t is restored on the legacy reconnection branch:
//   pLight = nb.rcLightPdf   -- copied, never recomputed: the reconnection keeps x2 and the light
//                               point fixed, so the light density does not move.  <= 0 means the
//                               segment is not on light[0]: tech BSDF -> m_t = 1, tech NEE -> 0.
//   pBsdf  = bsdfPdfPT(mat2, nb.rcWi, n2, wy, TBN2) -- MUST be re-evaluated on the NEW incoming
//                               direction at x2 (wy = y1 -> x2), not reused from the base path.
//   m_t    = tech == NEE  ? pLight / (pBsdf + pLight)
//                          : (pLight > 0 ? pBsdf / (pBsdf + pLight) : 1)
// It multiplies the target numerator only (f itself is unchanged; candPhat = luminancePT(f*m_t))
// and the m_c pull's phatPre target (the pulled-back target lives in the candidate's domain, so it
// carries the candidate's m_t).  candPj is NOT touched: it comes from nb.pHat, which already has
// m_t.  It does NOT alter Eq 38, J, m_j or m_c, and it does NOT change the meaning of any
// spatialMis arm (1 = temporal c/(1+c), 5 = J:=1, 6 = canonical-only, 7 = 1/J are untouched).
//
// spatialTechMis == 0 is byte-for-byte the legacy path: the extra factor is exactly 1.0f and the
// m_t computation is behind `if (pushConst.spatialTechMis != 0)`.  The hybrid arm (hybridShift != 0)
// is NOT touched: its evalPathTarget() target already contains m_t.
// =============================================================================================
#include "feature/PathTracing/shaders/pathTracingCommon.slang"
#include "renderer/ReSTIRPT/shaders/ReSTIR_PT_common.slang"

// pushConst is declared by ReSTIR_PT_common.slang (included above); do not redeclare it here.

[[vk::binding(ReSTIR_PTSet1BindingPoints::eReservoir_ReSTIR_PT, 1)]] RWStructuredBuffer<PTReservoir, ScalarDataLayout> reservoirDst;
[[vk::binding(ReSTIR_PTSet1BindingPoints::eReservoirPrev_ReSTIR_PT, 1)]] RWStructuredBuffer<PTReservoir, ScalarDataLayout> reservoirSrc;
[[vk::binding(ReSTIR_PTSet1BindingPoints::eNeighborOffsets, 1)]] StructuredBuffer<uint> neighborOffsetBuffer;
[[vk::binding(ReSTIR_PTSet1BindingPoints::eDebug_ReSTIR_PT, 1)]] RWStructuredBuffer<PTDebugPixel, ScalarDataLayout> debugBuffer;

// int8 pairs, two per 32 bit word: bits 0..7 = dx(2i), 8..15 = dy(2i), 16..23 = dx(2i+1), 24..31 = dy(2i+1).
int2 getNeighborOffset(uint index) {
    const uint word = neighborOffsetBuffer[index >> 1];
    const uint shift = (index & 1u) * 16u;
    const int dx = int(int8_t((word >> shift) & 0xFFu));
    const int dy = int(int8_t((word >> (shift + 8u)) & 0xFFu));
    return int2(dx, dy);
}

[numthreads(ReSTIR_PT_GroupSize, ReSTIR_PT_GroupSize, 1)]
[shader("compute")]
void spatialMain(uint2 threadIndex : SV_DispatchThreadID) {
    if (threadIndex.x >= uint(pushConst.screenWidth) || threadIndex.y >= uint(pushConst.screenHeight))
        return;

    const uint index = threadIndex.y * uint(pushConst.screenWidth) + threadIndex.x;
    PTReservoir canonical = reservoirSrc[index];
    PTDebugPixel dbg = debugBuffer[index];  // cumulative counters (route B / reconnection rejects)
    // Step 0 per-frame decomposition diagnostics (dump cols 23-28) + Step 1 pull diagnostics (cols
    // 29-32).  They are NOT cumulative: clear them here, after the read and before every early-out
    // below, so the k<=0 passthrough, a failed receiver trace and a full rejection all write 0
    // instead of the previous frame's values.  The existing cumulative counters above are
    // deliberately untouched.
    dbg.wC        = 0.0f;
    dbg.sumWj     = 0.0f;
    dbg.Jsel      = 0.0f;
    dbg.wSel      = 0.0f;
    dbg.candPjSel = 0.0f;
    dbg.candWSel  = 0.0f;
    // Step 1 diagnostics (dump cols 29-32): same per-frame clear, before the write below.
    dbg.mC_spatial  = 0.0f;
    dbg.pullNonZero = 0.0f;
    dbg.acceptedCnt = 0.0f;
    dbg.pullSumDbg  = 0.0f;
    // ORACLE APPEND (dump cols 37-48): self-contained record of the SELECTED candidate.  Same
    // per-frame clear so a passthrough / no-selection row reports 0 (Jsel == 0) instead of the
    // previous frame's candidate.  Diagnostics only: nothing here feeds a weight.
    dbg.candPhatSel   = 0.0f;
    dbg.pjPullSel     = 0.0f;
    dbg.candPjDump    = 0.0f;
    dbg.candWDump     = 0.0f;
    dbg.JselDump      = 0.0f;
    dbg.mJSel         = 0.0f;
    dbg.wSelDump      = 0.0f;
    dbg.techSel       = 0.0f;
    dbg.nbPHatSel     = 0.0f;
    dbg.nbPSourceSel  = 0.0f;
    dbg.techMtSel     = 0.0f;
    dbg.rcLightPdfSel = 0.0f;
    debugBuffer[index] = dbg;  // Step 0: persist the cleared decomposition fields before any early-out
    const int k = pushConst.spatialNeighbors;
    if (k <= 0) {
        reservoirDst[index] = canonical;  // no spatial reuse: pass the frame's reservoir through
        return;
    }

    // Rebuild this pixel's receiver so every candidate is evaluated on the SAME target as the canonical
    // (direction identity: the reused variable is the neighbour's world direction, measured on our x1).
    RayDesc primary = makeStaticPrimaryRayPT(threadIndex);
    CallablePayload surface;
    surface.randomSeed = canonical.rngState;
    surface.outgoing = -primary.Direction;
    surface.isExt = true;
    int mat = -1;
    if (!traceSurfacePT(primary, surface, mat)) {
        // Step 0: a passthrough is the degenerate decomposition wC = weightSum, Sum w_j = 0.
        // Without this the dump reports wC = Sum w_j = 0 while the reservoir keeps its weightSum,
        // and the `col9*col10 == col23+col24` gate fails on these pixels (16/921600 on MB_k4).
        dbg.wC    = canonical.weightSum;
        dbg.sumWj = 0.0f;
        // Step 1 (col 29): the reservoir is forwarded unchanged, so the canonical takes the WHOLE
        // share -- m_c = 1 makes col29 defined (= 1) on these pixels instead of 0.  Counts stay 0.
        dbg.mC_spatial  = 1.0f;
        dbg.pullNonZero = 0.0f;
        dbg.acceptedCnt = 0.0f;
        dbg.pullSumDbg  = 0.0f;
        debugBuffer[index] = dbg;
        reservoirDst[index] = canonical;
        return;
    }

    // Defensive pairwise MIS (paper Eq 38), |R| = 1, C = 1 + k, and **r = number of REJECTED slots**:
    //   each valid slot's term   p_hat/(p_hat + k*p_hat) = 1/C
    //   each rejected slot's term p_hat/(p_hat + 0)      = 1   <- the share goes back to the canonical
    //   m_c = 1/C + (1/C)*[r*1 + (k-r)/C] = (1+r)/C + (k-r)/C^2 ,  m_j = k/C^2 for each valid slot
    // (unit-checked for k=1..8 x r=0..k by build/logs/restir_pt/spatial_mis_check.py; all-valid reduces to
    // (2k+1)/(1+k)^2 and all-rejected to 1).
    //
    // TWO PHASES on purpose: gather first, count r, then weight.  Computing m_c while accumulating would
    // weight early candidates with a different C-effective and bias the RIS selection order.
    const int kMax = ReSTIR_PT_MaxSpatialNeighbors;
    PTReservoir cand[ReSTIR_PT_MaxSpatialNeighbors];
    float candPhat[ReSTIR_PT_MaxSpatialNeighbors];
    float candW[ReSTIR_PT_MaxSpatialNeighbors];
    float candJ[ReSTIR_PT_MaxSpatialNeighbors];
    float candPj[ReSTIR_PT_MaxSpatialNeighbors];
    // T1 test-only: the candidate's last-segment technical MIS factor m_t (1.0 on every path that
    // does not opt in, so the legacy target/pull are unchanged).  The m_c pull loop needs the same
    // m_t: the pulled-back target lives in the candidate's domain and initialMain's nb.pHat there
    // already carries it.
    float candMt[ReSTIR_PT_MaxSpatialNeighbors];
    // The accepted candidate's pixel: the m_c pull needs the neighbour's receiver, which is rebuilt
    // from that pixel's own primary ray (the reservoir does not store a receiver).
    int2  candNp[ReSTIR_PT_MaxSpatialNeighbors];
    int pullNonZeroDbg = 0;
    int accepted = 0;
    int rejected = 0;

    uint seed = canonical.rngState;
    const uint start = min(uint(rand(seed) * float(ReSTIR_PT_NeighborOffsetCount)),
                           uint(ReSTIR_PT_NeighborOffsetCount - 1));
    for (int j = 0; j < k && accepted < kMax; ++j) {
        const int2 off = getNeighborOffset((start + uint(j)) % uint(ReSTIR_PT_NeighborOffsetCount));
        const int2 np = int2(threadIndex) + off;
        if (np.x < 0 || np.y < 0 || np.x >= pushConst.screenWidth || np.y >= pushConst.screenHeight) {
            ++rejected;
            continue;
        }
        const PTReservoir nb = reservoirSrc[uint(np.y) * uint(pushConst.screenWidth) + uint(np.x)];

        // ---- M5 hybrid shift (pushConst.hybridShift != 0): same-frame static suffix --------------
        // The neighbour's stored base path (prefix seed + reconnection vertex + copied omega_k /
        // L_k) is shifted onto OUR receiver y1.  allowSuffixReplay is false BY CONTRACT: a
        // same-frame neighbour always sees the same suffix geometry, so only the temporal pass may
        // replay it.  This pass never reads pushConst.hybridDynamic.
        if (pushConst.hybridShift != 0) {
            const uint nbRcId = (nb.pathFlags >> ReSTIR_PT_RcIdShift) & 0xFFu;
            if (nbRcId == ReSTIR_PT_RcIdNone || !(nb.pHat > 0.0f) || !(nb.pSource > 0.0f)) {
                dbg.rejNoSuffix += 1u;
                ++rejected;
                continue;
            }
            // TODO(debug): only k == 2 is handled on this arm.  The Eq 52 Jacobian needs the BASE
            // vertex x_{k-1}, and the reservoir stores only x_k (rcId >= 2): x_{k-1} == nb.hitPos is
            // exact only for k == 2.  With maxPathLength = 3 (default) initialMain writes rcId = 2
            // for every connectable sample, so k >= 3 is unreachable today; a longer path needs the
            // base x_{k-1} (or rcJ plus the offset-side term) before this arm can accept it.
            // First check: dump the rcId histogram ((pathFlags >> 12) & 0xFF) of a D = 4 run.
            if (nbRcId != 2u) {
                dbg.rejNoSuffix += 1u;
                ++rejected;
                continue;
            }
            const float3 y1h = surface.hitPos;
            const float3 x1bh = nb.hitPos;  // the receiver that generated the neighbour's x_k
            float3 x2h, n2h;
            int rcMath = -1;
            if (!reconnectionVertex(nb, x2h, n2h, rcMath)) {
                dbg.rejNoSuffix += 1u;
                ++rejected;
                continue;
            }
            const float3 toCurH = x2h - y1h;
            const float3 toBaseH = x2h - x1bh;
            const float dCurH2 = dot(toCurH, toCurH);
            const float dBaseH2 = dot(toBaseH, toBaseH);
            dbg.jEvalFrames += 1u;
            if (!(dCurH2 > 0.0f) || !(dBaseH2 > 0.0f)
                || min(dCurH2, dBaseH2) < ReSTIR_PT_DMin * ReSTIR_PT_DMin) {
                dbg.jRejectFrames += 1u;
                dbg.rejDmin += 1u;
                ++rejected;
                continue;
            }
            const float3 wyH = toCurH * rsqrt(dCurH2);
            const float cos1H = dot(surface.hitNormal, wyH);
            float cos2yH, cos2xH;
            const float Jh = eq52Jacobian(y1h, x1bh, x2h, n2h, cos2yH, cos2xH);
            const float cos2OutH = dot(n2h, nb.rcWi);
            if (!(cos1H > 0.0f) || !(cos2yH > 0.0f) || !(cos2xH > 0.0f) || !(cos2OutH > 0.0f)) {
                dbg.jRejectFrames += 1u;
                dbg.rejCos += 1u;
                ++rejected;
                continue;
            }
            if (dot(-wyH, nb.rcWi) > 1.0f || dot(-wyH, nb.rcWi) < ReSTIR_PT_AlphaMinCos) {
                dbg.jRejectFrames += 1u;
                dbg.rejAlpha += 1u;
                ++rejected;
                continue;
            }
            // J = Eq 52 (shared helper; source distance on top, signed cosines).  This is the hybrid
            // reconnection Jacobian for k == 2 under PSS: the replayed prefix contributes J = 1 and
            // the static suffix contributes none.
            // TODO(debug): J 缺 pdf 比 -- Eq 6.17/6.18 also carry (p^y_{k-1}/p^x_{k-1}) and
            // (p^y_k/p^x_k); the reservoir has no per-hop pdf product, so only the geometric term is
            // applied.  First check candW / candJ / wSel (dump cols 28/25/26) against the CPU oracle.
            if (!(Jh > 0.0f) || !isfinite(Jh) || Jh < ReSTIR_PT_JMin || Jh > ReSTIR_PT_JMax) {
                dbg.jRejectFrames += 1u;
                dbg.rejJ += 1u;
                ++rejected;
                continue;
            }
            if (pushConst.visibility != 0 && !visibleToSample(y1h, x2h)) {
                dbg.jRejectFrames += 1u;
                dbg.rejVis += 1u;
                ++rejected;
                continue;
            }
            // The shifted target: the SAME evalPathTarget the temporal pass uses, static-suffix
            // branch.  candPhat = p_hat_cur(y_j); ev.f already contains the y_k BSDF re-evaluated
            // with the new incoming direction and the technical MIS factor m_t.
            const PTPathEval ev = evalPathTarget(surface, nb, uint(pushConst.maxPathLength), false);
            if (!ev.valid || !(ev.pHat > 0.0f) || !isfinite(ev.pHat)) {
                dbg.rejNoSuffix += 1u;
                ++rejected;
                continue;
            }
            candW[accepted] = (nb.pHat > 0.0f) ? nb.weightSum / nb.pHat : 0.0f;
            candPj[accepted] = nb.pHat;   // pulled-back target: the neighbour at its OWN sample
            candNp[accepted] = np;
            cand[accepted] = nb;
            cand[accepted].radiance = ev.f;
            cand[accepted].pHat = ev.pHat;
            cand[accepted].omega = nb.rcWi;
            candPhat[accepted] = ev.pHat;
            candMt[accepted] = 1.0f;  // T1: the hybrid target already contains m_t (no double count)
            candJ[accepted] = (pushConst.spatialMis == 5) ? 1.0f
                            : (pushConst.spatialMis == 7) ? (1.0f / Jh)
                                                          : Jh;
            ++accepted;
            continue;
        }

        // RECONNECTION (paper 5.3): the neighbour's suffix path x2 -> omega2 -> Le(x3) is attached to OUR
        // receiver y1; the shift Jacobian J converts the source density to ours.  This replaces the
        // direction-carry version (which multiplied f by a neighbour-half-space density and came out
        // +40% on the analytic fixture -- frozen as a control arm in git commit c3a9da1).
        if ((nb.pathFlags & ReSTIR_PT_RcHasSecond) == 0u || !(nb.pHat > 0.0f) || !(nb.pSource > 0.0f)) {
            dbg.rejNoSuffix += 1u;
            ++rejected;
            continue;
        }
        const float3 y1 = surface.hitPos;
        const float3 x1b = nb.hitPos;   // the receiver that generated the suffix = its base point
        // S1a: x2/n2/mat come from the stored (instance, primitive, bary) instead of stored floats.
        float3 x2, n2;
        int rcMat = -1;
        if (!reconnectionVertex(nb, x2, n2, rcMat)) {
            dbg.rejNoSuffix += 1u;
            ++rejected;
            continue;
        }
        const float3 toCur = x2 - y1;
        const float3 toBase = x2 - x1b;
        const float dCur2 = dot(toCur, toCur);
        const float dBase2 = dot(toBase, toBase);
        dbg.jEvalFrames += 1u;
        // d_min (paper 5.3): a degenerate reconnection vertex would explode J.
        if (!(dCur2 > 0.0f) || !(dBase2 > 0.0f)
            || min(dCur2, dBase2) < ReSTIR_PT_DMin * ReSTIR_PT_DMin) {
            dbg.jRejectFrames += 1u;
            dbg.rejDmin += 1u;
            ++rejected;
            continue;
        }
        const float3 wy = toCur * rsqrt(dCur2);
        const float3 wb = toBase * rsqrt(dBase2);
        const float cos1 = dot(surface.hitNormal, wy);
        float cos2y, cos2x;
        const float J = eq52Jacobian(y1, x1b, x2, n2, cos2y, cos2x);  // Eq 52, shared with temporal
        const float cos2Out = dot(n2, nb.rcWi);
        if (!(cos1 > 0.0f) || !(cos2y > 0.0f) || !(cos2x > 0.0f) || !(cos2Out > 0.0f)) {
            dbg.jRejectFrames += 1u;
            dbg.rejCos += 1u;
            ++rejected;
            continue;
        }
        // alpha_min: the bend at x2 must stay below 60 deg (cos >= 0.5), else the reconnection is grazing.
        if (dot(-wy, nb.rcWi) > 1.0f || dot(-wy, nb.rcWi) < ReSTIR_PT_AlphaMinCos) {
            dbg.jRejectFrames += 1u;
            dbg.rejAlpha += 1u;
            ++rejected;
            continue;
        }
        // J comes from the shared eq52Jacobian (source distance on top; FD-validated to 1e-8).
        if (!(J > 0.0f) || !isfinite(J) || J < ReSTIR_PT_JMin || J > ReSTIR_PT_JMax) {
            dbg.jRejectFrames += 1u;
            dbg.rejJ += 1u;
            ++rejected;
            continue;
        }
        if (pushConst.visibility != 0 && !visibleToSample(y1, x2)) {
            dbg.jRejectFrames += 1u;
            dbg.rejVis += 1u;
            ++rejected;
            continue;
        }
        float3 t2, b2;
        orthonormalBasis(n2, t2, b2);
        const float3x3 tbn2 = float3x3(t2, b2, n2);
        const BSDFMaterial mat2 = pushConst.sceneInfoAddress[0].materials[rcMat];
        const float3 bsdf1 = getBSDF(surface.material, wy, surface.hitNormal, surface.outgoing, surface.TBN, true);
        const float3 bsdf2 = getBSDF(mat2, nb.rcWi, n2, -wy, tbn2, true);
        // T1 test-only technical MIS (see the file header).  Default 0: techMt == 1.0f and the
        // whole pBsdf/pLight evaluation is skipped, so the legacy target is bit-identical.
        float techMt = 1.0f;
        if (pushConst.spatialTechMis != 0) {
            const uint tech = (nb.pathFlags >> ReSTIR_PT_RcTechShift) & 0xFu;
            const float pLight = nb.rcLightPdf;  // copied: the x2 -> light segment does not move
            // The new incoming direction at x2 is wy (y1 -> x2): bsdfPdfPT's `incoming` is the ray
            // direction ARRIVING at the vertex (its `outgoing` = -incoming), exactly like
            // evalPathTargetStatic's `incoming -> bsdfPdfPT` call (common.slang:935).  Re-evaluated
            // here because the segment origin moved from x1 to y1.
            const float pBsdf = bsdfPdfPT(mat2, nb.rcWi, n2, wy, tbn2);
            if (tech == ReSTIR_PT_TechNee) {
                // NEE can only generate a segment that ends on light[0]; rcLightPdf <= 0 means the
                // stored segment is not on light[0], so the NEE technique could not have produced it.
                techMt = (pLight > 0.0f) ? (pLight / (pBsdf + pLight)) : 0.0f;
            } else {
                // BSDF hit: pLight <= 0 = not on light[0] -> the BSDF hit takes the full weight.
                techMt = (pLight > 0.0f) ? (pBsdf / (pBsdf + pLight)) : 1.0f;
            }
        }
        const float3 f = bsdf1 * cos1 * bsdf2 * cos2Out * nb.rcRadiance * techMt;  // J goes into the weight
        const float pHat = luminancePT(f);
        if (!(pHat > 0.0f)) {
            ++rejected;
            continue;
        }
        // The source reservoir's weight must use ITS OWN p_hat (nb.pHat before the overwrite below):
        // W_j = weightSum_j / p_hat_old.  Using the re-evaluated p_hat here scaled w by
        // p_hat_old/p_hat_new and also polluted the RIS selection (+1.6% on the multibounce arm).
        candW[accepted] = (nb.pHat > 0.0f) ? nb.weightSum / nb.pHat : 0.0f;
        candPj[accepted] = nb.pHat;  // the neighbour's target at its own sample (Eq 35 pull-back)
        candNp[accepted] = np;       // the pull-back receiver is rebuilt from this pixel
        cand[accepted] = nb;
        cand[accepted].radiance = f;
        cand[accepted].pHat = pHat;
        cand[accepted].omega = nb.rcWi;
        candPhat[accepted] = pHat;
        candMt[accepted] = techMt;   // T1: the same m_t is applied to the m_c pull target below
        // test-only J probes: 5 = J:=1, 7 = 1/J (the direction test); production keeps J.
        // The [Jmin, JMax] acceptance window above (:156) is applied to the RAW J, before this
        // assignment, so arm 7 accepts exactly the same candidate set: 1/J maps [0.5, 2] onto itself.
        // Do NOT move/duplicate the window onto the arm value.
        candJ[accepted] = (pushConst.spatialMis == 5) ? 1.0f
                         : (pushConst.spatialMis == 7) ? (1.0f / J)
                                                       : J;
        ++accepted;
    }

    // Eq 38 with the Eq 35 pull-back, evaluated per term at a SINGLE y (audit rule §9.1):
    //   p_hat_{<-j}(y) = p_hat_j(T_j^{-1}(y)) * |dT_j^{-1}/dY_j|, 0 outside T_j(supp X_j).
    //
    // m_j  at y = y_j:   p_hat(y_j) = candPhat[j]            (our target at the candidate's sample)
    //                    p_hat_{<-j}(y_j) = candPj[j] / J      (neighbour target pulled back, x 1/J)
    // m_c  at y = y_c:   p_hat(y_c) = canonical.pHat
    //                    p_hat_{<-j}(y_c) = 0  (conservative support test: y_c is not in T_j(supp X_j);
    //                                        the term becomes p_c/(p_c + 0) = 1, i.e. the share returns
    //                                        to the canonical -- that is what the defensive variant wants)
    // => m_c = (1 + accepted)/C = 1 and m_j = (k/C)*(p_hat_j/J)/(p_hat_c(y_j) + k*(p_hat_j/J)).
    // Paper L1468/L1478: M = 1 + k, and every formula uses M-1 = k (ALL non-canonical slots, rejected
    // ones included: their p_hat_{<-j} = 0 makes m_j = 0 and their m_c term = 1).  Using `accepted`
    // here (the old code) was wrong whenever accepted < k.
    const float kEff = float(k);
    const float C = 1.0f + float(k);   // paper L1468/L1478: M = 1 + k, rejected slots still occupy slots

    // Eq 38 normalization needs p_hat_{<-j}(y_c): the canonical's sample evaluated in candidate j's domain
    // (Eq 35 / L983; same target function, different y).  A slot whose pull cannot be computed
    // contributes the L234/L993 zero => term 1 (share back to the canonical).
    //
    // PULL-BACK RECEIVER (this round's change): p_hat_{<-j}(y_c) lives in candidate j's domain, so its
    // prefix BSDF must be the NEIGHBOUR's, not ours.  The neighbour receiver is rebuilt from its own
    // pixel's primary ray (geometry only, no RNG) to get material / hitNormal / TBN / outgoing; the old
    // code used OUR `surface`, which is only exact on a planar fixture with a constant BSDF.
    float pullSum = float(k - accepted);   // rejected slots: term = 1 each
    float3 x2c, n2c;
    int matCIdx = -1;
    if ((canonical.pathFlags & ReSTIR_PT_RcHasSecond) != 0u
        && reconnectionVertex(canonical, x2c, n2c, matCIdx)) {
        for (int i = 0; i < accepted; ++i) {
            // Rebuild the neighbour's receiver from its own pixel (no RNG).  A failed reconstruction
            // leaves the pull undefined => term 1 (share back to the canonical); it is counted in
            // rejNoSuffix (counter reuse only, no new dump column).
            RayDesc nbPrimary = makeStaticPrimaryRayPT(uint2(candNp[i]));
            CallablePayload nbSurf;
            nbSurf.randomSeed = canonical.rngState;  // never advanced: no RNG is consumed here
            nbSurf.outgoing = -nbPrimary.Direction;
            nbSurf.isExt = true;
            int nbMatIdx = -1;
            if (!traceSurfacePT(nbPrimary, nbSurf, nbMatIdx)) {
                dbg.rejNoSuffix += 1u;
                pullSum += 1.0f;
                continue;
            }
            const float3 nbPos = nbSurf.hitPos;
            const float3 toC = x2c - surface.hitPos;
            const float3 toB = x2c - nbPos;
            const float dC2 = dot(toC, toC);
            const float dB2 = dot(toB, toB);
            float term = 1.0f;
            if (dC2 > 1e-8f && dB2 > 1e-8f) {
                const float3 wy = toC * rsqrt(dC2);
                const float3 wb = toB * rsqrt(dB2);
                const float cT = dot(n2c, -wy);
                const float cB = dot(n2c, -wb);
                const float cOutC = dot(n2c, canonical.rcWi);
                const bool visOk = (pushConst.visibility == 0) || visibleToSample(nbPos, x2c);
                if (cT > 0.0f && cB > 0.0f && cOutC > 0.0f && visOk) {
                    const float3 dirPre = wb;
                    const float cos1Pre = dot(nbSurf.hitNormal, dirPre);
                    if (cos1Pre > 0.0f) {
                        float3 t2c, b2c;
                        orthonormalBasis(n2c, t2c, b2c);
                        const BSDFMaterial matC = pushConst.sceneInfoAddress[0].materials[matCIdx];
                        const float3 bsdf1Pre = getBSDF(nbSurf.material, dirPre, nbSurf.hitNormal,
                                                        nbSurf.outgoing, nbSurf.TBN, true);
                        const float3 bsdf2Pre = getBSDF(matC, canonical.rcWi, n2c, -dirPre,
                                                        float3x3(t2c, b2c, n2c), true);
                        const float phatPre = luminancePT(bsdf1Pre * cos1Pre * bsdf2Pre * cOutC
                                                          * canonical.rcRadiance)
                                              * candMt[i];  // T1: candidate's last-segment m_t (1.0 by default)
                        const float Jp = cT * dB2 / (cB * dC2);
                        if (Jp > 0.0f && isfinite(Jp)) {
                            const float pull = phatPre / Jp;
                            const float denP = canonical.pHat + kEff * pull;
                            if (pull > 0.0f && isfinite(pull) && denP > 0.0f) {
                                term = canonical.pHat / denP;
                                ++pullNonZeroDbg;
                            }
                        }
                    }
                }
            }
            pullSum += term;
        }
    }
    else {
        pullSum += float(accepted);   // no second segment on the canonical: every pull is 0 => term 1
    }
    float mCanonical = (1.0f + pullSum) / C;
    if (pushConst.spatialMis == 1) {
        const float c = min(canonical.M, float(pushConst.mCap));
        mCanonical = 1.0f / (1.0f + c);
    }

    PTReservoir outRes = canonical;
    float weightSum = 0.0f;
    // Step 0 decomposition (dump cols 23-28): diagnostics only, never read by any weight formula.
    float wCanonical = 0.0f;   // col 23: the canonical term of weightSum
    float sumWj      = 0.0f;   // col 24: the candidate terms of weightSum (wC excluded)
    float selJ = 0.0f, selW = 0.0f, selPj = 0.0f, selCW = 0.0f;  // cols 25-28: the selected candidate
    // The canonical term must use the reservoir's ACCUMULATED unbiased weight, exactly like the
    // candidates (candW = weightSum/pHat): m_c * p_hat_c * W_c = m_c * (p_hat_c * weightSum_c/pHat_c)
    // = m_c * weightSum_c.  Using p_hat_c/pSource_c is a SINGLE-SAMPLE weight; it is identical only while
    // the reservoir holds one sample (temporal off), and explodes (1/pSource at grazing / GGX) once the
    // temporal pass has accumulated thousands of frames -- that was the 11.5x veach-ajar blow-up.
    if (canonical.weightSum > 0.0f) {
        wCanonical = mCanonical * canonical.weightSum;
        weightSum  = wCanonical;
    }
    for (int i = 0; i < accepted; ++i) {
        const float pjPull = (candJ[i] > 0.0f) ? candPj[i] / candJ[i] : 0.0f;
        const float den = candPhat[i] + kEff * pjPull;
        float mJ = (den > 0.0f) ? (kEff / C) * pjPull / den : 0.0f;
        if (pushConst.spatialMis == 6) mJ = 0.0f;  // D arm: canonical only
        if (pushConst.spatialMis == 1) {
            const float c = min(canonical.M, float(pushConst.mCap));
            mJ = c / (1.0f + c);
        }
        const float w = mJ * candPhat[i] * candW[i] * candJ[i];
        weightSum += w;
        sumWj += w;  // Step 0: col 24, diagnostic accumulation only (same term, same order)
        if (rand(seed) * weightSum < w) {
            outRes = cand[i];
            outRes.pSource = (candJ[i] > 0.0f) ? cand[i].pSource / candJ[i] : cand[i].pSource;
            dbg.jSaveBits = asuint(candJ[i]);
            // Step 0: remember the selected slot's own factors for the CPU oracle (cols 25-28).
            selJ  = candJ[i];
            selW  = w;
            selPj = candPj[i];
            selCW = candW[i];
            // ORACLE APPEND (dump cols 37-48): the same factors plus the ones the old columns do not
            // carry (candPhat / pjPull / mJ / tech / nb.pHat / nb.pSource / m_t / rcLightPdf), all
            // taken from the SAME candidate and the SAME intermediate values the weight used.
            dbg.candPhatSel   = candPhat[i];
            dbg.pjPullSel     = pjPull;
            dbg.candPjDump    = candPj[i];
            dbg.candWDump     = candW[i];
            dbg.JselDump      = candJ[i];
            dbg.mJSel         = mJ;
            dbg.wSelDump      = w;
            dbg.techSel       = float((cand[i].pathFlags >> ReSTIR_PT_RcTechShift) & 0xFu);
            dbg.nbPHatSel     = candPj[i];         // == nb.pHat (cand[i].pHat is the NEW target)
            dbg.nbPSourceSel  = cand[i].pSource;   // BEFORE outRes.pSource /= candJ below
            dbg.techMtSel     = candMt[i];
            dbg.rcLightPdfSel = cand[i].rcLightPdf;
        }
    }

    outRes.weightSum = weightSum;
    outRes.M = C;  // slot count (diagnostic); never the temporal confidence
    // Step 0 decomposition (dump cols 23-28).  Written for the save frame only; the cumulative
    // counters (jEvalFrames / jRejectFrames / rej* / rSave) keep their old meaning.
    dbg.wC        = wCanonical;
    dbg.sumWj     = sumWj;
    dbg.Jsel      = selJ;
    dbg.wSel      = selW;
    dbg.candPjSel = selPj;
    dbg.candWSel  = selCW;
    // Step 1 diagnostics (dump cols 29-32): the spatial pass's OWN mCanonical (not temporal's dbg.mC)
    // and the pull bookkeeping of the m_c loop.  No formula reads these back.
    dbg.mC_spatial  = mCanonical;
    dbg.pullNonZero = float(pullNonZeroDbg);
    dbg.acceptedCnt = float(accepted);
    dbg.pullSumDbg  = pullSum;
    outRes.rngState = seed;
    // M5: the hybrid arm can overflow the candidate weight (see the J TODO in the gather loop);
    // a non-finite weight is cleared exactly like an empty one.  On the legacy path this cannot
    // fire (verified: the hybrid=0 16-frame dump is byte-identical).
    if (!(outRes.weightSum > 0.0f) || !(outRes.pHat > 0.0f) || !isfinite(outRes.weightSum)
        || !isfinite(outRes.pHat)) {
        outRes.weightSum = 0.0f;
        outRes.pHat = 0.0f;
        outRes.radiance = float3(0.0f);
        outRes.omega = float3(0.0f);
        outRes.pSource = 0.0f;
        outRes.pathFlags = 0u;
        outRes.rcWi = float3(0.0f);
        outRes.rcRadiance = float3(0.0f);
        outRes.rcSeed = 0u;
        outRes.rcInstanceID = 0xFFFFFFFFu;
        outRes.rcPrimIndex = 0xFFFFFFFFu;
        outRes.rcBary = float2(0.0f);
        outRes.rcCached = float3(0.0f);
    }
    dbg.rSave = uint(rejected);
    debugBuffer[index] = dbg;
    reservoirDst[index] = outRes;
}

#endif

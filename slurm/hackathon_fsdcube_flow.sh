#!/bin/bash -l
# =============================================================================
# slurm/hackathon_fsdcube_flow.sh  --  STAGE 3 (FLOW) of the new-production study.
#
# Runs ndlar_flow (h5flow, fsdcube_flow workflow) on the LARND files produced by
# slurm/hackathon_fsdcube_run.sh (stage 2), so the new hackathon_2026 production is
# reconstructed with the EXACT SAME charge chain as the real data (Reflow_FSDCube_v3)
# and mkramer's sim. Only then is the 3-way overlay in tests/fsdcube_hitq_datamc.py
# --prod apples-to-apples. The FLOW recipe is identical to the bi207_fsd leg of
# tests/bi207/bi207_sim.sh (same container, same 5 workflow yamls, same shims).
#
# HOW (mirrors bi207_fsd): the ndlar011 SHIFTER container's h5flow (via `incont` from
# ~/dune_sim.sh), but with a CURRENT ndlar_flow clone PREPENDED on PYTHONPATH -- the
# container's bundled ndlar_flow is too old (no yamls/fsdcube_flow). Two shims the
# develop clone needs under the container's numpy 1.x:
#   - dbscan1d (raw_event_generator imports it)  -> pip --no-deps --target=$ND_WORK/pydeps
#   - npcompat (restores np.bool etc the clone uses) -> $ND_SRC/tests/bi207/npcompat
#
# NO GPU: ndlar_flow charge reco is pure CPU -- this runs on a shared CPU node, NOT the
# GPU queue stage 2 used (saves GPU allocation + schedules faster).
#
# ARRAY job, mirroring stage 2: task k processes the k-th LARND *stem* (e.g. showers.07)
# for EVERY prc, writing $OUTBASE/prc<P>/flow/<stem>.FLOW.hdf5. Crash-safe: writes a
# .partial and promotes with mv only on full success, so a FLOW file exists iff it
# completed (an h5flow crash otherwise leaves a non-empty partial that `-s` calls "done").
#
# PRECONDITION (do ONCE before submitting -- NOT in the array, to avoid 24-way races):
#   A current ndlar_flow clone with yamls/fsdcube_flow, pointed to by ND_FLOW
#   (default $ND_WORK/ndlar_flow):
#       git clone --depth 1 https://github.com/DUNE/ndlar_flow $ND_WORK/ndlar_flow
#   (The dbscan1d shim install IS done by this script, once, under an flock.)
#
# REQUIRED env vars: none beyond ~/dune_sim.sh (provides ND_WORK, ND_SRC, incont).
# Optional env vars:
#   OUTBASE   dir stage 2 wrote (default $ND_WORK/hackathon_fsdcube); reads prc<P>/*.LARND.hdf5
#   PRCS      reset windows to FLOW (default "2 16")
#   ND_FLOW   ndlar_flow clone with yamls/fsdcube_flow (default $ND_WORK/ndlar_flow)
#
# Submit (24 stems -> --array=0-23; each task FLOWs one stem for all prcs):
#   OUTBASE=$ND_WORK/hackathon_fsdcube_mkinput \
#     sbatch --array=0-23 $ND_SRC/slurm/hackathon_fsdcube_flow.sh
#   # rerun only some stems:  sbatch --array=7,20 ...
#   # different CPU repo:      sbatch -A <acct> ...
#
# STAGE 4 (plot): overlay the new production as a 3rd series on every plot:
#   python tests/fsdcube_hitq_datamc.py --prc 2 16 --sim-r 4 \
#     --prod 2=$OUTBASE/prc2/flow/'*.FLOW.hdf5' 16=$OUTBASE/prc16/flow/'*.FLOW.hdf5' \
#     --prod-label "hackathon r4" --norm single shower density --drift-slices --outdir $ND_WORK/hitq_prod
# =============================================================================
#SBATCH -A dune
#SBATCH -C cpu
#SBATCH -q shared
#SBATCH -c 32 -N 1
#SBATCH -t 4:00:00
#SBATCH -J fsdcube_flow
#SBATCH --array=0-23
#SBATCH -o hackathon_fsdcube_flow_%A_%a.log

set -o pipefail
source ~/dune_sim.sh 2>/dev/null || true          # ND_WORK + ND_SRC + incont

command -v incont >/dev/null 2>&1 || { echo "!! incont not defined -- did 'source ~/dune_sim.sh' work?"; exit 1; }

OUTBASE="${OUTBASE:-$ND_WORK/hackathon_fsdcube}"
PRCS="${PRCS:-2 16}"
ndflow="${ND_FLOW:-$ND_WORK/ndlar_flow}"
pydeps="$ND_WORK/pydeps"
npcompat="$ND_SRC/tests/bi207/npcompat"
k="${SLURM_ARRAY_TASK_ID:-0}"

[ -d "$OUTBASE" ] || { echo "!! OUTBASE=$OUTBASE does not exist (run stage 2 first)"; exit 1; }
[ -d "${ndflow}/yamls/fsdcube_flow" ] || { echo "!! no ndlar_flow with yamls/fsdcube_flow at ${ndflow}"; echo "   set ND_FLOW, or: git clone --depth 1 https://github.com/DUNE/ndlar_flow ${ndflow}"; exit 1; }
[ -d "$npcompat" ] || { echo "!! npcompat shim missing at $npcompat (git -C \$ND_SRC pull)"; exit 1; }

# Canonical stem list = union of LARND stems across all PRCS, sorted; task k takes stem k.
mapfile -t STEMS < <(for prc in $PRCS; do ls -1 "$OUTBASE/prc${prc}"/*.LARND.hdf5 2>/dev/null; done \
                     | xargs -r -n1 basename | sed 's/\.LARND\.hdf5$//' | sort -u)
[ "${#STEMS[@]}" -gt 0 ] || { echo "!! no *.LARND.hdf5 under $OUTBASE/prc{$PRCS} -- run stage 2 first"; exit 1; }
[ "$k" -lt "${#STEMS[@]}" ] || { echo "task $k >= ${#STEMS[@]} stems; nothing to do"; exit 0; }
stem="${STEMS[$k]}"
echo "task $k: stem=$stem  prcs=[$PRCS]  out=$OUTBASE  flow=$ndflow"

# One-time dbscan1d shim install (develop clone's raw_event_generator needs it). flock so
# only ONE array task installs while the rest wait; --no-deps keeps the container's numpy 1.x
# (a shadowing numpy 2.x would break the container's compiled h5py/scipy/sklearn).
mkdir -p "$pydeps"
(
  flock 9
  if [ ! -d "${pydeps}/dbscan1d" ]; then
    echo "    (installing dbscan1d into ${pydeps})"
    incont "pip install --no-cache-dir --no-deps --target='${pydeps}' dbscan1d==0.2.3" \
      || { echo "!! dbscan1d install failed"; exit 1; }
  fi
) 9>"${pydeps}/.dbscan1d.lock" || exit 1

rc_all=0
for prc in $PRCS; do
  LARND="$OUTBASE/prc${prc}/${stem}.LARND.hdf5"
  [ -s "$LARND" ] || { echo "prc$prc task$k: no $LARND -- skipping this prc"; continue; }
  FLOWDIR="$OUTBASE/prc${prc}/flow"; mkdir -p "$FLOWDIR"
  FLOW="$FLOWDIR/${stem}.FLOW.hdf5"
  FLOW_TMP="$FLOWDIR/${stem}.FLOW.hdf5.partial"
  if [ -s "$FLOW" ]; then echo "prc$prc task$k: $FLOW exists, skipping"; continue; fi
  rm -f "$FLOW_TMP"      # discard a crashed prior attempt
  echo "=== prc$prc task$k: FLOW $LARND -> $FLOW ==="
  if incont "cd '${ndflow}' && PYTHONPATH='${pydeps}':'${npcompat}':'${ndflow}/src':\${PYTHONPATH:-} \
       h5flow -i '${LARND}' -o '${FLOW_TMP}' -c \
         yamls/fsdcube_flow/workflows/charge/charge_event_building_mc.yaml \
         yamls/fsdcube_flow/workflows/charge/charge_event_reconstruction_mc.yaml \
         yamls/fsdcube_flow/workflows/combined/combined_reconstruction_mc.yaml \
         yamls/fsdcube_flow/workflows/charge/prompt_calibration_mc.yaml \
         yamls/fsdcube_flow/workflows/charge/filtered_calibration_mc.yaml"; then
    if [ -s "$FLOW_TMP" ]; then mv -f "$FLOW_TMP" "$FLOW"; echo "prc$prc task$k DONE -> $FLOW";
    else echo "!! prc$prc task$k: h5flow exit 0 but no $FLOW_TMP"; rm -f "$FLOW_TMP"; rc_all=1; fi
  else
    rc=$?; echo "!! prc$prc task$k FLOW FAILED (exit $rc) -- discarding partial"; rm -f "$FLOW_TMP"; rc_all=$rc
  fi
done

if [ "$rc_all" = "0" ]; then
  echo "task $k ALL prc FLOW DONE ($stem)."
  echo "  After the array finishes, plot with fsdcube_hitq_datamc.py --prod (see header)."
else
  echo "!! task $k had FLOW failures (rc=$rc_all) -- see log."
fi
exit "$rc_all"

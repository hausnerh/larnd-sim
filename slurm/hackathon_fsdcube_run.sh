#!/bin/bash -l
# =============================================================================
# slurm/hackathon_fsdcube_run.sh  --  run the NEW DUNE larnd-sim production
# (branch `hackathon_2026`) on an FSD Cube cosmic sample, per prc (reset window),
# to compare against mkramer's `segFFE3` sim and the real data in the SAME plots.
#
# WHY a separate worktree: hackathon_2026 is 89 commits past our merge-base while
# our study branch (testing/hhausner) is ~190 commits ahead on different work, so
# we do NOT merge it in. Check it out in its own worktree/clone and point HACK_SRC
# at it; the analysis (tests/fsdcube_hitq_datamc.py) stays on our branch and just
# READS the resulting FLOW files via --prod (plain h5py, no larnd env).
#
# hackathon_2026's `fsd_cube` config is self-contained (unlike mkramer's dirty-tree
# recipe): SIM_PROPERTIES=cosmic_sim_FFE.yaml (far-field ON), ff_fsdcube.yaml,
# the 9x9 response, thresholds_fsdcube.npz, charge_neighbor_radius=4, ADC busy
# delay 8. The ONLY per-prc knob is `periodic_reset_cycles` in the detector yaml
# (nominal 512 = prc8); this script derives a per-prc detector yaml with
# periodic_reset_cycles = 64*prc (prc2 -> 128, prc16 -> 1024) and overrides it on
# the CLI (consts.set_detector_properties open()s the path directly, so an absolute
# path is used as-is -- no package-dir basename resolution needed).
#
# STAGE 2 of 4. UPSTREAM (stage 1, generate the fresh sample "the mkramer way"): DUNE/2x2_cosmics,
# DET=0 (Bern/Module-0) -- CORSIKA -> corsikaConverter -> rootracker -> `edep-sim -C -g Module0.gdml`
# -> convert_edepsim_roottoh5.py -> edep.<seed>.h5 (segments, module0 geometry). Runs in mkramer's
# `shifter --image=mjkramer/sim2x2:ndlar011`. Submit e.g.:
#   sbatch --array=1-N -q shared -A dune -t 300 -C cpu run_everything_cosmics_NERSC.sh 0 2000000
# (fix the repo's hard-coded ehinkle INPUTDIR/OUTDIR + run_edep-sim.sh ROOTRACKER_FILE). See the
# memory `fsdcube-cosmic-generation` for the full recipe + gotchas. That edep.<seed>.h5 is SAMPLE below.
#
# REQUIRED env vars:
#   HACK_SRC   path to the hackathon_2026 worktree/checkout (has cli/, larndsim/)
#   SAMPLE     the fresh module0-cosmic edep 'segments' h5 from stage 1 (cosmic_sim_FFE.yaml's
#              tracks_dset_name is 'segments'). A file or glob.
# Optional:
#   PRCS       reset windows to simulate (default "2 16")
#   OUTBASE    output dir (default $ND_WORK/hackathon_fsdcube)
#   SEED       --rand_seed (default 1)
#   NEVENTS    cap events per run (default: all)
#   HACK_ENV   a line to `source`/run to activate the hackathon GPU env BEFORE the
#              run (e.g. "conda activate larnd_hack"). The $SCRATCH larnd env was
#              purged; rebuild it for THIS branch's deps and set HACK_ENV to it.
#
# Submit (one GPU task; each prc runs in series within the job):
#   HACK_SRC=$ND_WORK/hackathon_2026 SAMPLE=/path/fsdcube_cosmics.EDEPSIM.h5 \
#     HACK_ENV="conda activate larnd_hack" sbatch slurm/hackathon_fsdcube_run.sh
#
# STAGE 3 (FLOW): FLOW each LARND output with the SAME ndlar_flow FSDCube workflow used for the data
# (Reflow_FSDCube_v3, made by lbl-neutrino/ndlar_reflow) + mkramer's sim, so the reco is identical. The
# EXACT recipe is in tests/bi207/bi207_sim.sh `bi207_fsd` (clone current DUNE/ndlar_flow for
# yamls/fsdcube_flow; run h5flow in the ndlar011 container with the dbscan1d + npcompat shims), chaining
# charge_event_building_mc -> charge_event_reconstruction_mc -> combined_reconstruction_mc ->
# prompt_calibration_mc -> filtered_calibration_mc (yamls/fsdcube_flow/workflows/...).
#
# STAGE 4 (plot): overlay the new production as a 3rd series on every plot:
#   python tests/fsdcube_hitq_datamc.py --prc 2 16 --sim-r 4 \
#     --prod 2=<flowdir>/prc2/'*.FLOW.hdf5' 16=<flowdir>/prc16/'*.FLOW.hdf5' \
#     --prod-label "hackathon r4" --norm single shower density --drift-slices \
#     --outdir $ND_WORK/hitq_prod
# =============================================================================
#SBATCH -A dune_g
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH --gpus 1 -c 32 -N 1
#SBATCH -t 6:00:00
#SBATCH -J fsdcube_hack
#SBATCH -o hackathon_fsdcube_%j.log

set -o pipefail

: "${HACK_SRC:?set HACK_SRC to the hackathon_2026 worktree (cli/ + larndsim/)}"
: "${SAMPLE:?set SAMPLE to the fresh FSD Cube cosmic edep 'segments' input (file or glob)}"
PRCS="${PRCS:-2 16}"
OUTBASE="${OUTBASE:-$ND_WORK/hackathon_fsdcube}"
SEED="${SEED:-1}"

[ -d "$HACK_SRC/larndsim" ] || { echo "!! HACK_SRC=$HACK_SRC has no larndsim/ -- point it at the hackathon_2026 checkout"; exit 1; }
DET_SRC="$HACK_SRC/larndsim/detector_properties/fsd_cube.yaml"
[ -f "$DET_SRC" ] || { echo "!! no $DET_SRC -- is HACK_SRC really on hackathon_2026?"; exit 1; }
# SAMPLE may be a file or a glob; accept either.
case "$SAMPLE" in
  *[*?[]*) compgen -G "$SAMPLE" >/dev/null || { echo "!! SAMPLE glob matched nothing: $SAMPLE"; exit 1; } ;;
  *) [ -e "$SAMPLE" ] || { echo "!! no SAMPLE at $SAMPLE"; exit 1; } ;;
esac

# Activate the hackathon GPU env (its deps may differ from our branch's).
if [ -n "${HACK_ENV:-}" ]; then
  echo "activating hackathon env: $HACK_ENV"
  eval "$HACK_ENV" || { echo "!! HACK_ENV activation failed"; exit 1; }
else
  echo "!! HACK_ENV not set -- assuming the hackathon larndsim is already importable in this shell"
fi

mkdir -p "$OUTBASE"
cd "$HACK_SRC" || exit 1
echo "hackathon tree: $(git -C "$HACK_SRC" rev-parse --short HEAD 2>/dev/null) ($(git -C "$HACK_SRC" rev-parse --abbrev-ref HEAD 2>/dev/null))"
echo "sample=$SAMPLE  prcs=[$PRCS]  out=$OUTBASE  seed=$SEED"

rc_all=0
for prc in $PRCS; do
  RESET=$(( 64 * prc ))                       # 1 prc step = 64 periodic-reset cycles (ts=0.1us)
  PRCDET="$OUTBASE/fsd_cube_prc${prc}.yaml"   # per-prc detector yaml: fsd_cube.yaml + this reset
  sed "s/^periodic_reset_cycles:.*/periodic_reset_cycles: ${RESET} # prc${prc} = 64*${prc} (overridden by hackathon_fsdcube_run.sh)/" \
      "$DET_SRC" > "$PRCDET"
  grep -q "periodic_reset_cycles: ${RESET} " "$PRCDET" || { echo "!! prc$prc: reset override did not apply to $PRCDET"; rc_all=1; continue; }

  OUT="$OUTBASE/showers.fsdcube_hackathon.prc${prc}.LARND.hdf5"
  echo "=== prc$prc: reset=${RESET} cyc -> $OUT ==="
  if python -u cli/simulate_pixels.py fsd_cube \
       --input_filename "$SAMPLE" \
       --output_filename "$OUT" \
       --detector_properties "$PRCDET" \
       --rand_seed "$SEED" ${NEVENTS:+--n_events "$NEVENTS"}; then
    [ -s "$OUT" ] && echo "prc$prc DONE -> $OUT" || { echo "!! prc$prc: exit 0 but no $OUT"; rc_all=1; }
  else
    rc=$?; echo "!! prc$prc FAILED (exit $rc)"; rc_all=$rc
  fi
done

if [ "$rc_all" = "0" ]; then
  echo "ALL prc DONE. Next: FLOW each $OUTBASE/*.LARND.hdf5 with the FSDCube ndlar_flow workflow,"
  echo "then plot with tests/fsdcube_hitq_datamc.py --prod (see header)."
else
  echo "!! one or more prc runs failed (rc=$rc_all) -- see log above."
fi
exit "$rc_all"

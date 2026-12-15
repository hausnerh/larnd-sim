#!/bin/bash -l
# =============================================================================
# slurm/hackathon_fsdcube_run.sh  --  run the NEW DUNE larnd-sim production
# (branch `hackathon_2026`) on FSD-Cube cosmic input, per prc (reset window), as a
# JOB ARRAY over input edep files, to compare the new production against mkramer's
# `segFFE3` sim and the real data in the SAME plots (tests/fsdcube_hitq_datamc.py --prod).
#
# WHY a separate checkout + env: hackathon_2026 diverges from our study branch
# (testing/hhausner) and needs numpy 2.x; keep it isolated. HACK_SRC = a standalone
# clone of DUNE/larnd-sim @ hackathon_2026; HACK_ENV_PREFIX = the fresh conda env
# built there (`pip install -e .`). The analysis stays on OUR branch and just READS
# the resulting FLOW files via --prod (plain h5py, no larnd env).
#
# INPUT = the SHARED module0 cosmic production (same one mkramer's showers came from):
#   /global/cfs/cdirs/dune/www/data/cosmics/single_module/h5/edep.<seed>.h5
# These are edep-sim 'segments' files (cosmic_sim_FFE.yaml tracks_dset_name='segments').
# A FRESH sample = a subset of these we pick (new seeds) -- NO CORSIKA generation.
# See the memory `fsdcube-cosmic-generation` for the provenance + full pipeline.
#
# This is an ARRAY job: task k processes the k-th selected input file, for every prc,
# writing $OUTBASE/prc<P>/<stem>.LARND.hdf5. Set --array to match NFILES.
#
# hackathon_2026's `fsd_cube` config is self-contained (cosmic_sim_FFE.yaml far-field,
# ff_fsdcube.yaml, 9x9 response, thresholds_fsdcube.npz, charge_neighbor_radius=4,
# adc_busy_delay=8). The ONLY per-prc knob is periodic_reset_cycles in the detector yaml
# (nominal 512 = prc8); this script derives a per-prc detector yaml with
# periodic_reset_cycles = 64*prc (prc2->128, prc16->1024, matching mkramer's fsd_cube_prc2.yaml)
# and overrides it on the CLI as an absolute path (consts open()s it directly).
#
# REQUIRED env vars:
#   HACK_SRC          standalone clone of DUNE/larnd-sim @ hackathon_2026 (cli/ + larndsim/)
# Optional env vars:
#   HACK_ENV_PREFIX   conda env prefix to activate (default /global/common/software/dune/$USER/larnd_hack)
#   EDEP_GLOB         input edep 'segments' files (default the shared single_module h5 set)
#   NFILES            how many input files to use, FROM THE START of the sorted glob (default 24)
#   FILE_OFFSET       skip this many files first, to pick a FRESH (non-overlapping) subset (default 0)
#   PRCS              reset windows to simulate (default "2 16")
#   OUTBASE           output dir (default $ND_WORK/hackathon_fsdcube)
#   SEED              --rand_seed (default 1)
#   NEVENTS           cap events per file (default: all)
#   EVT_BATCH         event_batch_size (TPCs/batch; default 1) -- OOM control, physics-neutral
#   SEG_BATCH         segment_batch_size (default 2000)        -- OOM control, physics-neutral
#   MAX_TPP           max_tracks_per_pixel (default 20)        -- OOM control, trims truth only
#   SIM_SRC           base sim-properties to patch (default the FFE one in HACK_SRC)
#
# Submit (24 input files -> --array=0-23; each task does all prcs for one file):
#   HACK_SRC=$ND_WORK/hackathon_2026 NFILES=24 \
#     sbatch --array=0-23 slurm/hackathon_fsdcube_run.sh
#   # fresh subset not overlapping an earlier run: add FILE_OFFSET=24 and --array=0-23
#
# STAGE 3 (FLOW): FLOW each $OUTBASE/prc<P>/*.LARND.hdf5 with the SAME ndlar_flow FSDCube workflow used
# for the data (Reflow_FSDCube_v3) + mkramer's sim -- EXACT recipe in tests/bi207/bi207_sim.sh `bi207_fsd`
# (ndlar011 container; chain charge_event_building_mc -> charge_event_reconstruction_mc ->
# combined_reconstruction_mc -> prompt_calibration_mc -> filtered_calibration_mc from yamls/fsdcube_flow).
#
# STAGE 4 (plot): overlay the new production as a 3rd series on every plot:
#   python tests/fsdcube_hitq_datamc.py --prc 2 16 --sim-r 4 \
#     --prod 2=$OUTBASE/prc2/flow/'*.FLOW.hdf5' 16=$OUTBASE/prc16/flow/'*.FLOW.hdf5' \
#     --prod-label "hackathon r4" --norm single shower density --drift-slices --outdir $ND_WORK/hitq_prod
# =============================================================================
#SBATCH -A dune_g
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH --gpus 1 -c 32 -N 1
#SBATCH -t 6:00:00
#SBATCH -J fsdcube_hack
#SBATCH --array=0-23
#SBATCH -o hackathon_fsdcube_%A_%a.log

set -o pipefail
source ~/dune_sim.sh 2>/dev/null || true          # ND_WORK + the conda hook
command -v _nd_conda_hook >/dev/null 2>&1 && _nd_conda_hook

: "${HACK_SRC:?set HACK_SRC to the hackathon_2026 clone (cli/ + larndsim/)}"
HACK_ENV_PREFIX="${HACK_ENV_PREFIX:-/global/common/software/dune/$USER/larnd_hack}"
EDEP_GLOB="${EDEP_GLOB:-/global/cfs/cdirs/dune/www/data/cosmics/single_module/h5/edep.*.h5}"
NFILES="${NFILES:-24}"
FILE_OFFSET="${FILE_OFFSET:-0}"
PRCS="${PRCS:-2 16}"
OUTBASE="${OUTBASE:-$ND_WORK/hackathon_fsdcube}"
SEED="${SEED:-1}"
# --- OOM controls. The hackathon ADC rewrite (do_digitize_and_update) + FSD-Cube's
#     long drift (~47.75 cm / 0.107 cm/us ~= 4500 ticks) + far-field (many induction
#     pixels) overflow a 40 GB A100 at the stock batch sizes (seen: CUDA_ERROR_OUT_OF_
#     MEMORY in do_digitize_and_update). event/segment batch size are PHYSICS-NEUTRAL
#     (identical output, just chunked smaller); MAX_TPP only trims truth back-tracking
#     depth, NOT the ADC/hit-multiplicity the study uses. Tune down further if it recurs.
EVT_BATCH="${EVT_BATCH:-1}"        # event_batch_size (TPCs/batch); 1 = one event at a time
SEG_BATCH="${SEG_BATCH:-2000}"     # segment_batch_size (segments per induction sub-batch)
MAX_TPP="${MAX_TPP:-20}"           # max_tracks_per_pixel (truth back-tracking depth, was 50)
SIM_SRC="${SIM_SRC:-$HACK_SRC/larndsim/simulation_properties/cosmic_sim_FFE.yaml}"
k="${SLURM_ARRAY_TASK_ID:-0}"

[ -d "$HACK_SRC/larndsim" ] || { echo "!! HACK_SRC=$HACK_SRC has no larndsim/"; exit 1; }
DET_SRC="$HACK_SRC/larndsim/detector_properties/fsd_cube.yaml"
[ -f "$DET_SRC" ] || { echo "!! no $DET_SRC -- is HACK_SRC on hackathon_2026?"; exit 1; }

echo "activating hackathon env: $HACK_ENV_PREFIX"
conda activate "$HACK_ENV_PREFIX" || { echo "!! conda activate $HACK_ENV_PREFIX failed"; exit 1; }
python -c "import larndsim" 2>/dev/null || { echo "!! larndsim not importable in $HACK_ENV_PREFIX"; exit 1; }

# Select the input-file subset: sort the glob, skip FILE_OFFSET, take NFILES; this task uses index k.
mapfile -t ALL < <(ls -1 $EDEP_GLOB 2>/dev/null | sort)
[ "${#ALL[@]}" -gt 0 ] || { echo "!! EDEP_GLOB matched nothing: $EDEP_GLOB"; exit 1; }
FILES=( "${ALL[@]:$FILE_OFFSET:$NFILES}" )
[ "$k" -lt "${#FILES[@]}" ] || { echo "task $k >= NFILES=${#FILES[@]} selected (offset $FILE_OFFSET of ${#ALL[@]}); nothing to do"; exit 0; }
IN="${FILES[$k]}"
stem="$(basename "$IN")"; stem="${stem%.h5}"; stem="${stem%.hdf5}"
echo "task $k: in=$IN  stem=$stem  prcs=[$PRCS]  out=$OUTBASE  (subset ${FILE_OFFSET}:+${NFILES} of ${#ALL[@]})"
echo "hackathon tree: $(git -C "$HACK_SRC" rev-parse --short HEAD 2>/dev/null) ($(git -C "$HACK_SRC" rev-parse --abbrev-ref HEAD 2>/dev/null))"

cd "$HACK_SRC" || exit 1

# Per-task sim-properties = the FFE one (far-field + all other settings preserved) with
# the batch sizes overridden for memory. Strip any existing batch/truth keys, append ours.
SIMPROP_ARG=()
if [ -f "$SIM_SRC" ]; then
  PRCSIM="$OUTBASE/.sim/cosmic_sim_FFE.task${k}.yaml"; mkdir -p "$(dirname "$PRCSIM")"
  grep -vE '^(segment_batch_size|event_batch_size|max_tracks_per_pixel):' "$SIM_SRC" > "$PRCSIM"
  { echo "segment_batch_size: ${SEG_BATCH}";
    echo "event_batch_size: ${EVT_BATCH}";
    echo "max_tracks_per_pixel: ${MAX_TPP}"; } >> "$PRCSIM"
  SIMPROP_ARG=(--simulation_properties="$PRCSIM")
  echo "sim-properties override -> event_batch=${EVT_BATCH} segment_batch=${SEG_BATCH} max_tracks_per_pixel=${MAX_TPP}  ($PRCSIM)"
else
  echo "!! SIM_SRC=$SIM_SRC not found; using --config sim-properties (no OOM override) -- OOM may recur"
fi

rc_all=0
for prc in $PRCS; do
  RESET=$(( 64 * prc ))                        # 1 prc step = 64 periodic-reset cycles (ts=0.1us)
  OUT="$OUTBASE/prc${prc}"; mkdir -p "$OUT"
  # per-prc detector yaml (fsd_cube.yaml + this reset), written per-task to avoid array races.
  PRCDET="$OUT/.det/fsd_cube_prc${prc}.task${k}.yaml"; mkdir -p "$(dirname "$PRCDET")"
  sed "s/^periodic_reset_cycles:.*/periodic_reset_cycles: ${RESET} # prc${prc} = 64*${prc} (hackathon_fsdcube_run.sh)/" \
      "$DET_SRC" > "$PRCDET"
  grep -q "periodic_reset_cycles: ${RESET} " "$PRCDET" || { echo "!! prc$prc: reset override failed in $PRCDET"; rc_all=1; continue; }

  # Crash-safe output: simulate_pixels creates the HDF5 at START, so a crash (e.g. OOM)
  # leaves a NON-EMPTY partial that `-s` would wrongly treat as done. Write to a .partial
  # name and promote with mv only on full success, so $LARND exists iff a run completed.
  LARND="$OUT/${stem}.LARND.hdf5"
  LARND_TMP="$OUT/${stem}.LARND.hdf5.partial"
  if [ -s "$LARND" ]; then echo "prc$prc task$k: $LARND exists, skipping"; continue; fi
  rm -f "$LARND_TMP"      # discard a crashed prior attempt (simulate_pixels refuses to overwrite)
  echo "=== prc$prc task$k: reset=${RESET} cyc  $IN -> $LARND ==="
  if python -u cli/simulate_pixels.py \
       --config=fsd_cube \
       --input_filename="$IN" \
       --output_filename="$LARND_TMP" \
       --detector_properties="$PRCDET" \
       "${SIMPROP_ARG[@]}" \
       --rand_seed="$SEED" ${NEVENTS:+--n_events="$NEVENTS"}; then
    if [ -s "$LARND_TMP" ]; then mv -f "$LARND_TMP" "$LARND"; echo "prc$prc task$k DONE -> $LARND";
    else echo "!! prc$prc task$k: exit 0 but no $LARND_TMP"; rc_all=1; fi
  else
    rc=$?; echo "!! prc$prc task$k FAILED (exit $rc) -- discarding partial"; rm -f "$LARND_TMP"; rc_all=$rc
  fi
done

if [ "$rc_all" = "0" ]; then
  echo "task $k ALL prc DONE ($stem). After the array finishes: FLOW each $OUTBASE/prc*/*.LARND.hdf5"
  echo "  (bi207_fsd recipe), then plot with fsdcube_hitq_datamc.py --prod (see header)."
else
  echo "!! task $k had failures (rc=$rc_all) -- see log."
fi
exit "$rc_all"

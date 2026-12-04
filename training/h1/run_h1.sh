#!/usr/bin/env bash
# The 1H loop of SI S7.1-S7.3, end to end: round-1 labels (SGNN 2022) -> round-1 stores -> round-1 models and ablations
# -> each round-1 model relabels the corpus -> round-2 stores -> round-2 models (h1_dedicated_r2 = Simply2D-1H).
# Every step is skipped when its output exists, so the script can be re-run after an interruption.
#
# Inputs (environment variables):
#   RECS      curated 1H records (curation/h1/apply_patches_1h.py)        RECS_ASMINED  as-mined NMRexp 1H records
#   SGNN_1H   1H_sparsified_proposed_proposed_set2set_1.pt (SGNN 2022)    ANCHORS       dir with anchors_h1.csv +
#   HOLD_KEYS connectivity keys that keep their 80/10/10 fold (build_store)              anchor_spectra_h1.csv
#   MODELS    dir with the Simply2D 13C checkpoint simply2d_13c_round2.pt; trained 1H models are written here
#   STORES    dir for the graph stores (must contain c13_round2, the 13C store of the trunk, for replay)
#   WORK      dir for predictions, assignments and labels                  PROCS (default 4)
# GPU training of one run takes 2-6 h on a 32 GB GPU; training is not bit-reproducible.
# usage: RECS=... RECS_ASMINED=... SGNN_1H=... ANCHORS=... HOLD_KEYS=... MODELS=... STORES=... WORK=... bash run_h1.sh
set -euo pipefail
H="$(cd "$(dirname "$0")" && pwd)"; S="$H/../../simply2d"; PY="${PY:-python}"; P="${PROCS:-4}"
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
log() { echo "$(date -Is) $*"; }

labels_round1() {   # name records
  local d="$WORK/$1"; mkdir -p "$d"
  [ -s "$d/labels.csv" ] && return
  $PY "$H/sgnn1h_predict.py" --records "$2" --ckpt "$SGNN_1H" --out "$d/preds.csv" --procs "$P"
  $PY "$H/assign_1h.py" --records "$2" --preds "$d/preds.csv" --out "$d/assignments.csv" --procs "$P"
  $PY "$H/gate_labels.py" --assignments "$d/assignments.csv" --anchors "$ANCHORS/anchors_h1.csv" --out "$d/labels.csv" \
      --source sgnn_round1
}
store() {           # name labels records
  local st="$STORES/$1"
  [ -f "$st/STORE_DONE" ] && return
  (cd "$S" && $PY build_store.py --nucleus h1 --split 98 --hold_keys "$HOLD_KEYS" --labels "$2" --records "$3" \
      --anchors "$ANCHORS" --exe rdkit_cip_dump_canonical.py --procs "$P" --threads "$P" --store "$st")
  $PY "$S/build_pe_sidecar.py" --store "$st"
  $PY "$H/store_stats.py" "$st"
  touch "$st/STORE_DONE"
}
train() {           # config
  [ -s "$MODELS/$1.pt" ] && [ -f "$MODELS/$1.done" ] && return
  log "train $1"
  $PY "$H/train_h1.py" "$H/configs/$1.yaml" --stores "$STORES" --models "$MODELS" --out "$MODELS/$1" && touch "$MODELS/$1.done"
}
relabel() {         # name round-1 model
  local d="$WORK/$1"
  [ -s "$d/labels.csv" ] && return
  $PY "$H/relabel_1h.py" --records "$RECS" --store "$STORES/h1_round1" --ckpt "$MODELS/$2.pt" \
      --anchors "$ANCHORS/anchors_h1.csv" --out "$d" --procs "$P"
}

log "round 1: SGNN 2022 labels"
labels_round1 r1 "$RECS"
labels_round1 r1_asmined "$RECS_ASMINED"
store h1_round1 "$WORK/r1/labels.csv" "$RECS"
store h1_round1_asmined "$WORK/r1_asmined/labels.csv" "$RECS_ASMINED"
for c in h1_shared_r1 h1_dedicated_r1 h1_abl_noset h1_abl_noreplay h1_abl_asmined; do train $c; done
log "round 2: the round-1 models relabel the corpus"
relabel r2_shared h1_shared_r1
relabel r2_dedicated h1_dedicated_r1
store h1_round2_shared "$WORK/r2_shared/labels.csv" "$RECS"
store h1_round2_dedicated "$WORK/r2_dedicated/labels.csv" "$RECS"
for c in h1_shared_r2 h1_shared_r2_noreplay h1_dedicated_r2; do train $c; done
log "done: $MODELS/h1_dedicated_r2.pt is Simply2D-1H"

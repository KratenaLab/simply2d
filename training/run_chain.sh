#!/usr/bin/env bash
# The Simply2D 13C training chain (SI S4.5-S4.6): round 0 labels -> model -> relabel + gate -> model -> relabel + gate ->
# final model. Every step skips when its output exists, so the chain can be resumed.
#   round 0  SGNN 2022 (nmrshiftdb2 only) assigns the training corpus; gate dev <= 2.0 ppm, pair margin >= 0.5 ppm
#   round k  the round-(k-1) model re-assigns the corpus (r1_reassign.py), same gate, new store, retrain
# Stores: split 98/1/1 with the benchmark keys held in their own fold (simply2d/build_store.py --split 98 --hold_keys).
#
#   bash run_chain.sh <records.csv> <anchors dir> <benchmark_keys.txt> <sgnn2022 checkpoint> <work dir>
#   records = the training corpus (curation/apply_patches.py --corpus training); anchors = make_anchors_13c.py output
set -euo pipefail
REC=$1; ANC=$2; HOLD=$3; SGNN=$4; W=$5
PY=${PY:-python}; NP=${NP:-$(nproc)}
H="$(cd "$(dirname "$0")" && pwd)"; S2D="$H/../simply2d"
mkdir -p "$W/models" "$W/logs"

store() {  # $1 labels csv  $2 store dir
  [ -s "$2/node_feat.npy" ] || $PY -u "$S2D/build_store.py" --labels "$1" --records "$REC" --anchors "$ANC" --store "$2" \
    --exe "$S2D/rdkit_cip_dump_canonical.py" --threads "$NP" --procs "$NP" --split 98 --hold_keys "$HOLD" > "$W/logs/store_$(basename "$2").log" 2>&1
  [ -s "$2/$3" ] || $PY -u "$H/prepare_set_supervision.py" --store "$2" --records "$2/records_train.csv" --kinds all \
    --out-name "$3" --procs "$NP" > "$W/logs/setsup_$(basename "$2").log" 2>&1
  [ -s "$2/pe/rwse.npy" ] || $PY -u "$S2D/build_pe_sidecar.py" --store "$2" > "$W/logs/pe_$(basename "$2").log" 2>&1
}

gate() {  # $1 dir holding c13_assignments_r0.csv (the gate's input name) -> $1/c13_dataset_v1.csv
  [ -s "$1/c13_dataset_v1.csv" ] || $PY -u "$H/r0_assign_gate.py" gate --dir "$1" > "$1/gate.log" 2>&1
}

train() {  # $1 config name  $2 checkpoint
  [ -s "$2" ] || $PY -u "$H/train_from_config.py" "$H/configs/c13/$1.json" --stores "$W" --out "$2" \
    > "$W/logs/train_$1.log" 2>&1
}

# round 0
mkdir -p "$W/round0"
[ -s "$W/round0/preds_sgnn2022.csv" ] || $PY -u "$H/r0_sgnn_predict.py" --records "$REC" --ckpt "$SGNN" \
  --out "$W/round0/preds_sgnn2022.csv" --procs "$NP" > "$W/logs/r0_predict.log" 2>&1
[ -s "$W/round0/c13_assignments_r0.csv" ] || $PY -u "$H/r0_assign_gate.py" assign --records "$REC" \
  --preds "$W/round0/preds_sgnn2022.csv" --dir "$W/round0" > "$W/logs/r0_assign.log" 2>&1
gate "$W/round0"
store "$W/round0/c13_dataset_v1.csv" "$W/store_round0_s98" setsup_r0.npz
train simply2d_round0 "$W/models/simply2d_round0.pt"

# rounds 1 and 2
prev=store_round0_s98
for K in 1 2; do
  R="$W/round$K"; mkdir -p "$R"
  [ -s "$R/c13_assign.csv" ] || $PY -u "$H/r1_reassign.py" --store "$W/$prev" --ckpt "$W/models/simply2d_round$((K-1)).pt" \
    --records "$REC" --out "$R/c13_assign.csv" --procs "$NP" > "$W/logs/reassign_r$K.log" 2>&1
  [ -s "$R/c13_assignments_r0.csv" ] || $PY - "$R/c13_assign.csv" "$R/c13_assignments_r0.csv" <<'PYX'
import sys, pyarrow.csv as pv
t = pv.read_csv(sys.argv[1])
pv.write_csv(t.rename_columns(["pair_margin" if c == "margin" else c for c in t.column_names]), sys.argv[2])
PYX
  gate "$R"
  store "$R/c13_dataset_v1.csv" "$W/store_round${K}_s98" "setsup_r$K.npz"
  train "simply2d_round$K" "$W/models/simply2d_round$K.pt"
  prev="store_round${K}_s98"
done
echo "chain done: $W/models/simply2d_round2.pt"

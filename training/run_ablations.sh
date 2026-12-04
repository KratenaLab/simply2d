#!/usr/bin/env bash
# The 13C ablation arms and the data-scaling curves (SI S5, Tables S5.1-S5.4; main-text Table 1). All arms are the
# PAGTN 256/5 control recipe (configs/c13/ablation_control_pagtn.json) with one change each, trained on round-0 labels
# in 90/5/5 stores (benchmark keys held in their own fold). Every step skips when its output exists.
#   store_round0_s90          round-0 labels of the training corpus (gated)
#   store_round0_asmined_s90  round-0 labels of the as-mined corpus (gated)
#   store_round0_nogate_s90   round-0 labels of the training corpus without the gate (collapse_ungated.py)
#
#   bash run_ablations.sh <training corpus.csv> <as-mined corpus.csv> <anchors dir> <benchmark_keys.txt>
#                         <sgnn2022 checkpoint> <work dir>
set -euo pipefail
REC=$1; ASM=$2; ANC=$3; HOLD=$4; SGNN=$5; W=$6
PY=${PY:-python}; NP=${NP:-$(nproc)}
H="$(cd "$(dirname "$0")" && pwd)"; S2D="$H/../simply2d"
mkdir -p "$W/models" "$W/logs"

round0() {  # $1 records  $2 dir: SGNN 2022 assignment + gate
  mkdir -p "$2"
  [ -s "$2/preds_sgnn2022.csv" ] || $PY -u "$H/r0_sgnn_predict.py" --records "$1" --ckpt "$SGNN" --out "$2/preds_sgnn2022.csv" \
    --procs "$NP" > "$2/predict.log" 2>&1
  [ -s "$2/c13_assignments_r0.csv" ] || $PY -u "$H/r0_assign_gate.py" assign --records "$1" --preds "$2/preds_sgnn2022.csv" \
    --dir "$2" > "$2/assign.log" 2>&1
  [ -s "$2/c13_dataset_v1.csv" ] || $PY -u "$H/r0_assign_gate.py" gate --dir "$2" > "$2/gate.log" 2>&1
}

store() {  # $1 labels  $2 records  $3 store dir
  [ -s "$3/node_feat.npy" ] || $PY -u "$S2D/build_store.py" --labels "$1" --records "$2" --anchors "$ANC" --store "$3" \
    --exe "$S2D/rdkit_cip_dump_canonical.py" --threads "$NP" --procs "$NP" --split 90 --hold_keys "$HOLD" > "$3.log" 2>&1
  [ -s "$3/setsup_r0.npz" ] || $PY -u "$H/prepare_set_supervision.py" --store "$3" --records "$3/records_train.csv" \
    --kinds all --out-name setsup_r0.npz --procs "$NP" > "$3.setsup.log" 2>&1
  [ -s "$3/pe/rwse.npy" ] || $PY -u "$S2D/build_pe_sidecar.py" --store "$3" > "$3.pe.log" 2>&1
}

round0 "$REC" "$W/round0_training"
round0 "$ASM" "$W/round0_asmined"
store "$W/round0_training/c13_dataset_v1.csv" "$REC" "$W/store_round0_s90"
store "$W/round0_asmined/c13_dataset_v1.csv" "$ASM" "$W/store_round0_asmined_s90"
if [ ! -s "$W/round0_training/c13_dataset_nogate.csv" ]; then
  $PY -c "import pandas as pd, sys; d = pd.read_csv(sys.argv[1]); d['kind'] = 0; d.to_csv(sys.argv[2], index=False)" \
    "$W/round0_training/c13_assignments_r0.csv" "$W/round0_training/assign_kind.csv"
  $PY -u "$H/collapse_ungated.py" --assign "$W/round0_training/assign_kind.csv" --out "$W/round0_training/c13_dataset_nogate.csv"
  rm -f "$W/round0_training/assign_kind.csv"
fi
store "$W/round0_training/c13_dataset_nogate.csv" "$REC" "$W/store_round0_nogate_s90"
$PY -u "$H/make_scaling_splits.py" "$W/store_round0_s90" "$W/store_round0_asmined_s90"

# the parent of the "old recipe" arm first (ablation_oldrecipe starts from it)
for cfg in ablation_parent_nosolv $(cd "$H/configs/c13" && ls ablation_*.json scaling_*.json | sed 's/\.json$//' | grep -v '^ablation_parent_nosolv$'); do
  out="$W/models/$cfg.pt"
  [ -s "$out" ] || $PY -u "$H/train_from_config.py" "$H/configs/c13/$cfg.json" --stores "$W" --out "$out" --models "$W/models" \
    > "$W/logs/train_$cfg.log" 2>&1
done
echo "ablations done: $W/models"

#!/usr/bin/env bash
# PACT v3 closed-loop zero-shot skill transfer evaluation across all embodiments.
#
# Runs a PACT v3 policy paired with a single-expert 43D Flow Matching generator
# (Z = [z_phys (27D), z_free (D_free)]) on every registered body via zero_shot_ladder.sh
# (L4 autonomous reference + kinematic state estimator, identical harness to pact_held_out.sh).
#
# Usage:
#   bash transfer/scripts/pact_v3_held_out.sh <pact_model.pt> <v3_gen.pt> <tag> [task] [zero_free] [bodies]
#
#   task      : sidestep (default) | backward | flat | jog | rough
#   zero_free : 0 (full 43D Z=[z_phys, z_free], default) | 1 (ablation zeroing z_free plan)
#   bodies    : space-separated body list (default: all registered bodies)
set -uo pipefail
root="${PACT_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
cd "$root"

model="$1"
v3_gen="$2"
tag="$3"
task_kind="${4:-sidestep}"
zero_free="${5:-0}"
python="${PYTHON:-C:/Users/USER/miniconda3/envs/env_isaaclab/python.exe}"
bodies="${6:-$("$python" transfer/scripts/body_conditions.py --bodies)}"
teacher="${PACT_HELD_OUT_TEACHER:-teacher}"
clean_npz="${PACT_V3_CLEAN_NPZ:-1}"
log_dir="${PACT_V3_LOG_DIR:-logs/pact_v3/logs}"
mkdir -p "$log_dir"

conditions() {
  export HUMANOID_SYMMETRY=loss HUMANOID_HEADS=0 HUMANOID_PLAN_TRUST=0 HUMANOID_PROCEDURAL=0.7
  unset HUMANOID_TASKS HUMANOID_TASK_WEIGHTS HUMANOID_PLAN_CONTACT HUMANOID_OBSERVE_UNITS \
    HUMANOID_PROCEDURAL_DUTY
  eval "$("$python" transfer/scripts/body_conditions.py "$1" --prefix teacher_)"
}

teacher_args() {
  ( eval "$("$python" transfer/scripts/body_conditions.py "$1" --prefix t_ --check)" \
      && echo "$t_run $t_checkpoint" )
}

case "$task_kind" in
  sidestep)
    zs_task="base_sidestep"
    zs_gen="logs/contract/mt18_no_sidestep/generator.pt"
    zs_cmds="left 0 0.25 0
left_fast 0 0.45 0
right 0 -0.35 0"
    last_cmd="right"
    ;;
  backward)
    zs_task="base_backward"
    zs_gen="logs/contract/mt18_no_sidestep/generator.pt"
    zs_cmds="back_slow -0.25 0 0
back_fast -0.50 0 0"
    last_cmd="back_fast"
    ;;
  flat)
    zs_task="flat"
    zs_gen="logs/contract/flat_dagger2/generator.pt"
    zs_cmds="forward 0.25 0 0
fast 0.6 0 0
turning 0.3 0.2 0.3"
    last_cmd="turning"
    ;;
  jog)
    zs_task="base_jog"
    zs_gen="logs/contract/base_jog_b4/generator.pt"
    zs_cmds="mid 1.25 0 0"
    last_cmd="mid"
    ;;
  rough)
    zs_task="rough"
    zs_gen="logs/contract/mt18_no_sidestep/generator.pt"
    zs_cmds="rough_fwd 0.60 0 0
rough_turn_l 0.50 0 0.80
rough_turn_r 0.50 0 -0.80"
    last_cmd="rough_turn_r"
    ;;
  *)
    echo "Unknown task_kind: $task_kind (expected sidestep|backward|flat|jog|rough)" >&2
    exit 2
    ;;
esac

gen_stem="$(basename "$(dirname "$zs_gen")")"

for body in $bodies; do
  b_tag="${tag}_${body}"
  final_json="transfer/results/zero_shot_${body}_${b_tag}_${gen_stem}_own_auto_kin_l4_${last_cmd}.json"
  if [ "$task_kind" != "backward" ] && [ "$task_kind" != "rough" ] && [ -f "$final_json" ]; then
    echo "[skip] $b_tag ($task_kind) already evaluated"
    continue
  fi
  args="$(teacher_args "$body")" || { echo "[warn] $body: no teacher"; continue; }
  read -r run checkpoint <<< "$args"

  if [ "$task_kind" = "backward" ] || [ "$task_kind" = "rough" ]; then
    # Backward and rough use their G1 dart captures directly as the teacher reference.
    if [ "$task_kind" = "rough" ]; then
      ref_npz="g1/rollouts/rough_dart.npz"
      [ ! -f "$ref_npz" ] && ref_npz="g1/rollouts/flat_dart.npz"
      file_mid="v3rough"
    else
      ref_npz="g1/rollouts/base_backward_dart.npz"
      file_mid="v3back"
    fi
    ( conditions "$body"
      export HUMANOID_CONTRACT="$root/logs/contract/${gen_stem}_zs_${body}_${teacher}_${body}/generator.pt"
      if [ ! -f "$HUMANOID_CONTRACT" ]; then
        "$python" transfer/scripts/body_encoder.py "$zs_gen" \
          "logs/contract/walk_zs_${body}_${teacher}_${body}/generator.pt" \
          --output "$HUMANOID_CONTRACT"
      fi
      export HUMANOID_OBSERVE_UNITS="$root/$teacher_contract"
      "$python" transfer/scripts/export_actor.py "$run/$checkpoint.pt" > /dev/null
      pol="$run/exported/$checkpoint.pt"
      pact_flags=(--pact-model "$model" --pact-body "$body" --pact-v3-generator "$v3_gen")
      [ "$teacher_symmetrised" = 1 ] && pact_flags+=(--pact-symmetrize)
      [ "$zero_free" = 1 ] && pact_flags+=(--pact-v3-zero-free)
      [ "$zero_free" = 2 ] && pact_flags+=(--pact-v3-zero-perp)
      if [ -n "${ZS_PUSH:-}" ]; then
        read -r push_spd push_int <<< "${ZS_PUSH}"
        pact_flags+=(--push "$push_spd" "$push_int")
      fi
      ref_mode="${ZS_REFERENCE:-autonomous}"
      while read -r cname vx vy wz; do
        svx=$("$python" -c "print($vx * $teacher_speed_scale)")
        svy=$("$python" -c "print($vy * $teacher_speed_scale)")
        swz=$("$python" -c "print($wz * $teacher_turn_scale)")
        out_npz="$teacher_rollouts/zs_${b_tag}_${file_mid}_${cname}.npz"
        out_json="transfer/results/zero_shot_${body}_${b_tag}_${file_mid}_l4_${cname}.json"
        [ -f "$out_json" ] && continue
        "$python" -u transfer/scripts/capture_contract.py --headless \
          --task-id "$teacher_play_task" --driver-policy "$pol" \
          --steps "${ZS_STEPS:-900}" --settle-steps "${ZS_SETTLE:-100}" \
          --num-envs 32 --reference "$ref_mode" --estimator kinematic \
          --command "$svx" "$svy" "$swz" "${pact_flags[@]}" \
          --output "$out_npz"
        "$python" transfer/scripts/evaluate_contract.py \
          --run "teacher=$ref_npz" \
          --run "encoder=$out_npz" \
          --output "$out_json"
        [ "$clean_npz" = 1 ] && rm -f "$out_npz"
      done <<< "$zs_cmds"
    ) < /dev/null > "$log_dir/v3_${b_tag}_${task_kind}.log" 2>&1 \
      || echo "[fail] $b_tag $task_kind (see $log_dir/v3_${b_tag}_${task_kind}.log)"
  else
    ( conditions "$body"
      export ZS_OBSERVE=own
      [ "$teacher_symmetrised" = 1 ] && export ZS_SYMMETRIZE=1
      export ZS_PACT_MODEL="$model"
      export ZS_PACT_V3_GENERATOR="$v3_gen"
      if [ "$zero_free" = 2 ]; then
        export ZS_PACT_V3_ZERO_FREE=0
        export ZS_PACT_V3_ZERO_PERP=1
      else
        export ZS_PACT_V3_ZERO_FREE="$zero_free"
        export ZS_PACT_V3_ZERO_PERP=0
      fi
      ZS_REFERENCE=autonomous ZS_ESTIMATOR=kinematic ZS_TASK_ID="$teacher_play_task" \
        ZS_TASK="$zs_task" ZS_GENERATOR="$zs_gen" \
        ZS_COMMANDS="$zs_cmds" ZS_TEACHER_ROLLOUT=play ZS_ENCODER_TAG="${teacher}_${body}" \
        bash transfer/scripts/zero_shot_ladder.sh "$body" "$run" "$checkpoint" "$b_tag" l4
      if [ "$clean_npz" = 1 ]; then
        rm -f "$teacher_rollouts/zs_${b_tag}_"*.npz || true
      fi
    ) < /dev/null > "$log_dir/v3_${b_tag}_${task_kind}.log" 2>&1 \
      || echo "[fail] $b_tag $task_kind (see $log_dir/v3_${b_tag}_${task_kind}.log)"
  fi
  echo "[done] $b_tag ($task_kind, zero_free=$zero_free)"
done

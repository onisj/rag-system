#!/usr/bin/env bash
# Export one weight format, run both context modes, record hashes, delete the IR (plan v1.0, section 11).
# Usage: bash run_precision.sh PRECISION   (int4 | int8 | fp16)
set -uo pipefail
P="$1"
ROOT="$HOME/rag-precision"
cd "$ROOT"
. .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN || true

case "$P" in
  int4) EXPORT_ARGS="--weight-format int4 --group-size 64 --ratio 0.8 --awq" ;;
  int8) EXPORT_ARGS="--weight-format int8" ;;
  fp16) EXPORT_ARGS="--weight-format fp16" ;;
  *) echo "unknown precision $P"; exit 2 ;;
esac

dryrun_busy() {
  ps -eo pid,args | grep dryrun-006-008 | grep -v grep | grep -q python && return 0
  for p in $(pgrep -f python 2>/dev/null); do
    [[ "$(readlink /proc/$p/cwd 2>/dev/null)" == *dryrun-006-008* ]] && return 0
  done
  return 1
}
wait_free() {
  while dryrun_busy; do echo "$(date -Is) dryrun-006-008 python running; waiting"; sleep 180; done
  echo "$(date -Is) VM free of dryrun-006-008 python processes"
}
free_gb() { df -BG --output=avail "$HOME" | tail -1 | tr -dc 0-9; }

# Keep the VM's idle power-off away while this job lives (ere-check's ci-vm run registry).
RUN_ID="rag-precision-$P-$$"
sudo -n /usr/local/bin/ci-vm register "$RUN_ID" $$ || { echo "could not register run with ci-vm"; exit 3; }
trap 'sudo -n /usr/local/bin/ci-vm done "$RUN_ID"' EXIT

echo "$(date -Is) START $P free_disk=$(free_gb)G"
wait_free
IR="ir/$P"
if [[ ! -f "$IR/openvino_model.xml" ]]; then
  echo "$(date -Is) export $P: optimum-cli export openvino -m hf/Llama-3.1-8B-Instruct --task text-generation-with-past $EXPORT_ARGS $IR"
  /usr/bin/time -v optimum-cli export openvino -m hf/Llama-3.1-8B-Instruct --task text-generation-with-past $EXPORT_ARGS "$IR" \
    > "logs/export_$P.log" 2>&1
  rc=$?
  echo "$(date -Is) export rc=$rc"; grep -E "Maximum resident|Elapsed" "logs/export_$P.log"
  [[ $rc -ne 0 ]] && exit 1
fi
(cd "$IR" && ls -la && sha256sum openvino_model.xml openvino_model.bin) > "results/ir_${P}_files.txt"
du -sb "$IR" >> "results/ir_${P}_files.txt"
echo "$(date -Is) free_disk=$(free_gb)G after export"

if [[ "${2:-}" == "smoke" ]]; then
  wait_free
  python code/run_condition.py --root "$ROOT" --model-dir "$IR" --precision "$P" --mode retrieved \
    --out "results/smoke_${P}_retrieved" --limit 3 > "logs/smoke_$P.log" 2>&1
  echo "$(date -Is) smoke rc=$?"
  exit 0
fi

for MODE in retrieved oracle; do
  wait_free
  echo "$(date -Is) run $P $MODE"
  /usr/bin/time -v python code/run_condition.py --root "$ROOT" --model-dir "$IR" --precision "$P" --mode "$MODE" \
    --out "results/${P}_${MODE}" > "logs/run_${P}_${MODE}.log" 2>&1
  rc=$?
  echo "$(date -Is) run $P $MODE rc=$rc"; grep -E "Maximum resident|Elapsed" "logs/run_${P}_${MODE}.log"
  [[ $rc -ne 0 ]] && exit 1
done

rm -rf "$IR"
echo "$(date -Is) deleted $IR free_disk=$(free_gb)G"
echo "$(date -Is) DONE $P"

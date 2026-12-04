#!/usr/bin/env bash
# Runs the full study chain: int4 -> int8 -> fp16 (temporary swap for the fp16 export).
set -u
cd ~/rag-precision
RUN_ID="rag-precision-chain-$$"
sudo -n /usr/local/bin/ci-vm register "$RUN_ID" $$ || { echo "could not register"; exit 3; }
cleanup() { if swapon --show | grep -q /swapfile-rag; then sudo -n swapoff /swapfile-rag; fi; sudo -n rm -f /swapfile-rag; sudo -n /usr/local/bin/ci-vm done "$RUN_ID"; }
trap cleanup EXIT
for P in int4 int8; do
  echo "$(date -Is) CHAIN start $P"; bash code/run_precision.sh "$P" > "logs/orch_$P.log" 2>&1; rc=$?
  echo "$(date -Is) CHAIN $P rc=$rc"; [ $rc -eq 0 ] || exit $rc
done
echo "$(date -Is) CHAIN swap: adding 6G temporary swap for the fp16 export (environment deviation, recorded)"
sudo -n fallocate -l 6G /swapfile-rag && sudo -n chmod 600 /swapfile-rag && sudo -n mkswap /swapfile-rag >/dev/null && sudo -n swapon /swapfile-rag
swapon --show; free -g; df -h / | tail -1
echo "$(date -Is) CHAIN start fp16"; bash code/run_precision.sh fp16 > logs/orch_fp16.log 2>&1; rc=$?
echo "$(date -Is) CHAIN fp16 rc=$rc"
exit $rc

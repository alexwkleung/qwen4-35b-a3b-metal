#!/bin/bash
# Interleaved speed A/B: bench/ab-speed.sh <out-dir> name=path.gguf[,VAR=val...] ... ; runs the list forward then backward
# (A B C C B A), llama-bench pp512 + tg64 r=3 each, guard + cooldown between arms (gotcha 17).
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"; B=$HERE/llama.cpp/build/bin; OUT=$1; shift; COOL=${COOL:-150}
mkdir -p "$OUT"; arms=("$@"); rev=(); for ((i=${#arms[@]}-1; i>=0; i--)); do rev+=("${arms[$i]}"); done
i=0
for a in "${arms[@]}" "${rev[@]}"; do
  i=$((i+1)); n=${a%%=*}; m=${a#*=}; envs=(); IFS=, read -ra parts <<< "$m"; m=${parts[0]}; envs=("${parts[@]:1}")
  l=$(sysctl -n kern.memorystatus_level); echo "[$(date +%T)] arm $i $n level=$l swap=$(sysctl -n vm.swapusage | awk '{print $6}')"
  [ "$l" -ge 25 ] || { echo "memory level $l < 25" >&2; exit 1; }
  env ${envs[@]+"${envs[@]}"} "$B/llama-bench" -m "$m" -ngl 99 -fa 1 -p 512 -n 64 -r 3 -o md > "$OUT/$i-$n.md" 2>&1
  grep -E 'pp512|tg64' "$OUT/$i-$n.md" | awk -F'|' -v n="$n" '{printf "  %-8s %-8s %s\n", n, $(NF-2), $(NF-1)}'
  echo "[$(date +%T)] cooldown ${COOL}s"; sleep "$COOL"
done

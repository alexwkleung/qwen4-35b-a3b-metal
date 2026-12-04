#!/bin/bash
# memprobe.sh <tag> <llama-server args...>: load-only wired delta + memory level, then stop.
HERE="$(cd "$(dirname "$0")/.." && pwd)"; S="${OUT:-$HERE/bench/results/mem}"; mkdir -p "$S"; B="$HERE/llama.cpp/build/bin"
M=~/llm-models/gguf/Qwen4-35B-A3B/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
tag=$1; shift
w() { vm_stat | awk '/wired down/{gsub("\\.","",$4); printf "%.2f", $4*16384/2^30}'; }
w0=$(w); l0=$(sysctl -n kern.memorystatus_level)
$B/llama-server -m $M -ngl 99 -fa on --jinja -np 1 --cache-ram 0 --port 8081 "$@" > $S/mem-$tag.log 2>&1 &
pid=$!
for i in $(seq 1 80); do sleep 3; curl -s -m 2 localhost:8081/health | grep -q ok && break; kill -0 $pid 2>/dev/null || break; done
sleep 5; w1=$(w); l1=$(sysctl -n kern.memorystatus_level); sw=$(sysctl -n vm.swapusage | awk '{print $6}')
echo "$tag  wired ${w0} -> ${w1} (delta $(echo "$w1 - $w0" | bc)) GiB  level ${l0} -> ${l1}  swap used ${sw}"
kill $pid; wait $pid 2>/dev/null; sleep 20

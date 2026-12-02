#!/bin/bash
# Per-arm mean and sample SD of the last-10-evaluation-point mean, across seeds.
#   bash cloud/collect_backup.sh hard
#   bash cloud/collect_backup.sh 3m
set -uo pipefail
PHASE="${1:-hard}"
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dir="${PROJECT}/logs/qmix_backup_${PHASE}"
[ -d "$dir" ] || { echo "no logs at $dir"; exit 1; }
case "$PHASE" in single) MAPS="3m 5m_vs_6m 3s_vs_5z";; hard) MAPS="5m_vs_6m 3s_vs_5z";; 3m) MAPS="3m";; esac
echo "log dir: $dir"; echo
printf "%-11s %-11s %-6s %-9s %-9s %s\n" MAP ARM SEEDS MEAN STD per-seed
for map in $MAPS; do for arm in baseline allfeat chosenfeat; do
  vals=""
  for s in 1 2 3 4 5; do
    f="${dir}/${map}_${arm}_s${s}.log"; [ -f "$f" ] || continue
    v=$(grep -a -oE "test_battle_won_mean: *[0-9.]+" "$f" | grep -oE "[0-9.]+$" \
        | tail -10 | awk '{t+=$1;c++} END{if(c)printf "%.4f",t/c}')
    [ -n "$v" ] && vals="$vals $v"
  done
  [ -z "$vals" ] && { printf "%-11s %-11s %-6s %s\n" "$map" "$arm" 0 "(no data)"; continue; }
  echo "$vals" | awk -v m="$map" -v a="$arm" '{
    n=NF; s=0; for(i=1;i<=n;i++) s+=$i; mu=s/n;
    q=0; for(i=1;i<=n;i++) q+=($i-mu)^2; sd=(n>1)?sqrt(q/(n-1)):0;
    printf "%-11s %-11s %-6d %-9.4f %-9.4f %s\n", m, a, n, mu, sd, $0 }'
done; done
echo
echo "completed: $(grep -al 'Finished after' ${dir}/*.log 2>/dev/null | wc -l)"
echo "nan/tracebacks: $(grep -al 'Traceback' ${dir}/*.log 2>/dev/null | wc -l)"
echo
echo "published QMIX: 3m 97.9+/-3.6 | 5m_vs_6m 70 / 75.8 | 3s_vs_5z 87 / 98.4"

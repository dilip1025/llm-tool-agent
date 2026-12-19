#!/usr/bin/env bash
# Summarise agent tool-call logs: calls, error rate and latency (avg / p95 / max) per tool,
# plus how often the agent hit its step limit. Pure grep/awk/sort, no jq needed.
#
#   uvicorn agent.api:app 2>&1 | tee agent.log
#   ./scripts/log_report.sh agent.log
set -euo pipefail

LOG="${1:-agent.log}"
[[ -f "$LOG" ]] || { echo "usage: $0 <logfile>" >&2; exit 1; }

echo "== Tool calls in $LOG =="
{ grep -o '{"event": "tool_call".*}' "$LOG" || true; } \
  | sed -E 's/.*"tool": "([^"]+)", "ok": (true|false), "latency_ms": ([0-9.]+).*/\1 \2 \3/' \
  | sort -k1,1 -k3,3n \
  | awk '
      { tool=$1; n[tool]++; if ($2=="false") err[tool]++; sum[tool]+=$3; lat[tool, n[tool]]=$3; if ($3>max[tool]) max[tool]=$3 }
      END {
        printf "%-26s %6s %7s %9s %9s %9s\n", "tool", "calls", "errors", "avg_ms", "p95_ms", "max_ms"
        for (t in n) {
          idx = int(n[t] * 0.95); if (idx < n[t] * 0.95) idx++
          printf "%-26s %6d %6.1f%% %9.2f %9.2f %9.2f\n", t, n[t], 100*err[t]/n[t], sum[t]/n[t], lat[t, idx], max[t]
        }
      }'

echo
echo "== Step-limit hits: $(grep -c '"event": "max_steps_reached"' "$LOG" || true)"
echo "== Errors/exceptions: $(grep -cE ' ERROR | Traceback' "$LOG" || true)"

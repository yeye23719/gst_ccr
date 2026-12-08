#!/bin/bash
# Detached expand-seed runner (survives SSH disconnect / black screen).
set -uo pipefail
cd "$(dirname "$0")"
mkdir -p logs

export PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/code:${PYTHONPATH:-}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

LOG="logs/expand_seeds_$(date +%Y%m%d_%H%M%S).log"
PIDFILE="logs/expand_seeds.pid"

if [[ -f "$PIDFILE" ]]; then
  old=$(cat "$PIDFILE" || true)
  if [[ -n "${old}" ]] && kill -0 "$old" 2>/dev/null; then
    echo "Already running pid=$old (pidfile=$PIDFILE)"
    exit 0
  fi
fi

# Prefer screen so the job is easy to reattach; fallback to nohup/setsid.
if command -v screen >/dev/null 2>&1; then
  # -dmS: start detached named session
  screen -dmS gst_expand bash -lc "
    echo \$\$ > '$PIDFILE'
    exec python -u run_expand_seeds.py --datasets cr,cr2 --seeds new --cleanup_existing_first \
      > >(tee -a '$LOG') 2>&1
  "
  sleep 1
  echo "started screen session: gst_expand"
  echo "log: $PWD/$LOG"
  echo "status: $PWD/logs/expand_seeds_status.json"
  echo "reattach: screen -r gst_expand"
  screen -ls || true
else
  setsid nohup python -u run_expand_seeds.py --datasets cr,cr2 --seeds new --cleanup_existing_first \
    >"$LOG" 2>&1 < /dev/null &
  echo $! > "$PIDFILE"
  disown || true
  echo "started nohup/setsid pid=$(cat "$PIDFILE")"
  echo "log: $PWD/$LOG"
fi

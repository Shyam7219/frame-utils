#!/bin/zsh
# Overnight heat guard (runs every 30 s, independent of Claude).
#   battery >= 45 C, or macOS records a thermal/performance warning -> stop the heavy local jobs (tuning, local tests)
#   battery >= 50 C                                                   -> shut the Mac down (sleep if shutdown is refused)
# Normal battery temperature is 25-40 C. Kaggle training runs in the cloud and is not affected.
LOG="$HOME/Projects/job-search-toolkit/eyelock/logs/thermal.log"
log() { echo "$(date '+%m-%d %H:%M:%S') $*" >> "$LOG"; }
log "guard start"
n=0
while true; do
  t=$(ioreg -rn AppleSmartBattery | awk -F'= ' '/"Temperature" =/{print $2/100; exit}')
  warn=$(pmset -g therm | grep -vE "No (thermal|performance) warning|No CPU power" | grep -iE "warning level|CPU_Speed_Limit" | head -1)
  (( n++ % 20 == 0 )) && log "battery ${t}C ${warn:-no warnings}"
  if (( ${t%.*} >= 50 )); then
    log "EXTREME HEAT ${t}C -> shutting down"
    pkill -f tune_ours; pkill -f saccadejs_pipeline; pkill -f orchestrator.py; pkill -f ours_bench; pkill -f score_ours; pkill caffeinate
    osascript -e 'tell application "System Events" to shut down' 2>>"$LOG" || pmset sleepnow
    sleep 120; pmset sleepnow; exit 0
  elif (( ${t%.*} >= 45 )) || [[ -n "$warn" ]]; then
    if pgrep -f "tune_ours|ours_bench|score_ours|saccadejs_pipeline" >/dev/null; then
      log "HOT ${t}C (${warn:-}) -> stopping local tuning/tests to cool down"
      pkill -f tune_ours; pkill -f ours_bench; pkill -f score_ours; pkill -f saccadejs_pipeline
    fi
  fi
  sleep 30
done

#!/bin/bash
# Cluster side of kvorum.dft.qe_distributed (a PBS cluster). Run from cron every 5 min:
#   */5 * * * * $HOME/kvorum_pbs/pbs_cron.sh >> $HOME/kvorum_pbs/cron.log 2>&1
#
# ~/al_inbox/<batch>/   written by the workstation (write-only rrsync key); taken once READY exists
# ~/al_inbox/cancel/<batch>.txt   frames the workstation took over -> qdel if still queued
# ~/kvorum_dft/al/<batch>/<frame>/   work + results (the workstation pulls *.pwo read-only)
# Per frame: .submitted (PBS job id), .started, done | failed, .cancelled
set -u
export PATH=/opt/pbs/bin:$PATH
USER=${USER:-$(id -un)}
INBOX=$HOME/al_inbox
WORK=$HOME/kvorum_dft/al
JOB=$HOME/kvorum_pbs/job.pbs
MAXQ=${MAXQ:-8}          # max queued+running jobs of this pipeline at any time
NCPU_CHOICES="16 8"     # 32-rank jobs fail: OpenMPI sees 16 physical cores on the 32-ncpu nodes ("not enough slots")
mkdir -p "$WORK" "$INBOX/cancel"
exec 9> "$HOME/kvorum_pbs/.lock"; flock -n 9 || exit 0

# 1. take complete batches
for b in "$INBOX"/*/; do
  name=$(basename "$b"); [ "$name" = cancel ] && continue
  [ -f "$b/READY" ] || continue
  if [ ! -d "$WORK/$name" ]; then mv "$b" "$WORK/$name" && echo "$(date '+%F %T') took batch $name"; else rm -rf "$b"; fi
done

# 2. cancellations (frames the workstation computes itself)
for c in "$INBOX"/cancel/*.txt; do
  [ -f "$c" ] || continue
  b=$(basename "$c" .txt)
  while read -r f; do
    d="$WORK/$b/$f"; [ -d "$d" ] || continue
    [ -e "$d/.cancelled" ] && continue
    if [ ! -e "$d/.submitted" ]; then echo cancelled > "$d/.cancelled"; touch "$d/.submitted"; continue; fi
    [ -e "$d/.started" ] && continue                   # already running: let it finish
    qdel "$(cat "$d/.submitted")" 2>/dev/null && echo cancelled > "$d/.cancelled" && echo "$(date '+%F %T') qdel $b/$f"
  done < "$c"
done

# 3. submit, keeping at most MAXQ of our jobs in the system
nq=$(qstat -u "$USER" 2>/dev/null | awk '$4 ~ /^al_/ && ($10=="Q" || $10=="R")' | wc -l)
for p in "$WORK"/*/*/pw.in; do
  [ -f "$p" ] || continue
  d=$(dirname "$p")
  [ -e "$d/.submitted" ] && continue
  [ "$nq" -ge "$MAXQ" ] && break
  # largest free block on any free node (pbsnodes -aSj "ncpus f/t" column)
  maxfree=$(pbsnodes -aSj 2>/dev/null | awk '$2=="free" {split($7, a, "/"); if (a[1] > m) m = a[1]} END {print m + 0}')
  n=16
  for c in $NCPU_CHOICES; do if [ "$maxfree" -ge "$c" ]; then n=$c; break; fi; done
  id=$(cd "$d" && qsub -N "al_$(basename "$d" | cut -c1-12)" -l "select=1:ncpus=$n:mpiprocs=$n" "$JOB") \
    && echo "$id" > "$d/.submitted" && nq=$((nq + 1)) \
    && echo "$(date '+%F %T') qsub $(basename "$(dirname "$d")")/$(basename "$d") -> $id ($n cores, max free $maxfree)"
done

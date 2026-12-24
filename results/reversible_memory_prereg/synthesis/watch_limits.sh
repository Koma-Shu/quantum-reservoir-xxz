# Rule S-3: stop any registered run that exceeds twice its upper time estimate.
cd "$(dirname "$0")"
lim() { p=$(pgrep -f "^python3 $1" | head -1); [ -n "$p" ] || return
 e=$(ps -o etimes= -p $p | tr -d ' '); [ -n "$e" ] && [ "$e" -gt "$2" ] && kill $p && echo "$(date -u +%FT%TZ) $1 killed under S-3 at $e s (limit $2 s)" >> runs/limits.log; }
while pgrep -f "queue.sh" >/dev/null; do
 lim "prereg_chain.py runs/R3_g0.5.json" 12240
 lim "prereg_chain.py runs/R3_g1.json" 21600
 lim "prereg_chain.py runs/R3_g2.json" 36000
 lim "prereg_mb.py 10 1" 43200
 sleep 30
done

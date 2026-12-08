#!/bin/bash
# 静止プライアの検証: $1 = H3FAST_PRIOR_SIGMAS("" で従来)、残り = seeds。デモ(:8795)を再起動して同じ音声を回し、逸脱指標を出す。
# 例: scripts/sweep_prior.sh "0.9,0.8" 1005 1008 1009 1011 1006 1012   (前 4 つは従来で寄った seed、後 2 つは寄らなかった seed)
# 参照・音声は SRC(data/<job>/image.png と chunk-001.wav、endpoint.png)。GUI を使っている人がいるときは回さない(再起動する)。
PRIOR="$1"; shift
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(dirname "$HERE")
PY=${H3FAST_PYTHON:-$HOME/diffusers-movie-server/backends/minimax-h3/venv/bin/python}
SRC=${SRC:-$ROOT/data/d8dc28c14cb0}
LOGDIR=${LOGDIR:-/tmp/claude-1000}; mkdir -p $LOGDIR
U=$(systemctl --user list-units --type=service --no-legend | grep -o "h3fast-demo[a-z-]*-[0-9]*.service"); [ -n "$U" ] && systemctl --user stop $U; sleep 3
LOG=$LOGDIR/h3fast-demo-$(date +%s).log; ln -sfn $LOG $LOGDIR/h3fast-demo.log
systemd-run --user --unit h3fast-demo-native-$(date +%s) -p OOMPolicy=continue --setenv=CUDA_VISIBLE_DEVICES=0 --setenv=H3FAST_PRIOR_SIGMAS="$PRIOR" \
  -p WorkingDirectory=$ROOT -p StandardOutput=file:$LOG -p StandardError=file:$LOG $ROOT/run_demo.sh >/dev/null && sleep 5 \
  && until grep -qE "Application startup complete|startup failed" $LOG; do sleep 3; done
grep -q "startup failed" $LOG && { grep -B3 "Error" $LOG | tail -6; exit 1; }
echo "=== prior=[$PRIOR]"
for s in "$@"; do
  J=$(cd $SRC && curl -s -F image=@image.png -F audio=@chunk-001.wav -F canvas=352x640 -F seed=$s -F framing=auto http://127.0.0.1:8795/api/jobs | $PY -c "import sys,json;print(json.load(sys.stdin)['id'])")
  [ -z "$J" ] && { echo "seed $s: POST failed"; continue; }
  until curl -s http://127.0.0.1:8795/api/jobs/$J | $PY -c "import sys,json; j=json.load(sys.stdin); sys.exit(0 if j['status'] in ('done','error') else 1)"; do sleep 2; done
  E=$(curl -s http://127.0.0.1:8795/api/jobs/$J | $PY -c "import sys,json; j=json.load(sys.stdin); print(j['error'] or '', [c['timings'].get('total_elapsed_s') for c in j['chunks']])")
  echo -n "seed $s $E "; $PY $HERE/drift_metric.py $SRC/endpoint.png $ROOT/data/$J/result.mp4
done
grep -E "static prior|Traceback" $LOG | tail -2 | cut -c1-200

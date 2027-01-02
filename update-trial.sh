#!/bin/bash
# update-trial.sh OLD: unpacks the APK of version OLD as a phone does, lets it take the newest update, starts it again a few times and says which version runs.
set -uo pipefail
if [ "${1:-}" != inside ]; then
  U=https://github.com/robertsben333-cmyk/single-dummy-solver/releases/download/android-test-v$1
  curl -sfL --retry 4 -o a.apk "$U/Single-Dummy-Pro-$1.apk"; mkdir -p rt; unzip -q -o a.apk assets/runtime.bin 'lib/*' -d x; (cd rt; unzip -q ../x/assets/runtime.bin; cp ../x/lib/arm64-v8a/libsdp.so .; chmod +x libsdp.so; mkdir -p data tmp); rm -rf x a.apk; cp "$0" rt/trial.sh; chmod -R a+rwX rt
  sudo docker run --rm --privileged -v "$PWD/rt:/data/local/rt" termux/termux-docker:aarch64 bash /data/local/rt/trial.sh inside; exit $?
fi
(apt-get update -q; apt-get -y -q -o Dpkg::Options::=--force-confnew install libandroid-stub vulkan-loader-generic) 2>&1 | tail -3
R=/data/local/rt; cp -nL $PREFIX/lib/libandroid.so $PREFIX/lib/libvulkan.so $R/usr/lib/
B=http://127.0.0.1:48531; E="env LD_PRELOAD= SDP_ANDROID=34 SDP_ROOT=$R SDP_EXE=$R/libsdp.so HOME=$R/data APPDATA=$R/data LOCALAPPDATA=$R/data TMPDIR=$R/tmp"
up() { $E $R/libsdp.so --serve > $R/out.txt 2>&1 & P=$!; for i in $(seq 180); do curl -s -m 5 $B/api/update/who > $R/w && break; kill -0 $P 2>/dev/null || { echo "stopped at the start"; return; }; sleep 1; done; echo "start: version $(ver), update folder: $(ls $R/data/update 2>/dev/null | tr '\n' ' '), tries: $(cat $R/data/update/tries 2>/dev/null || echo none)"; }
ver() { curl -s -m 5 $B/api/update/who | grep -o '"version":"[^"]*"' | cut -d'"' -f4; }
down() { kill -9 $P; sleep 2; pkill -9 -f libsdp; sleep 2; }
offer() { curl -s "$B/api/update?now=1" | grep -oE '"(current|newer|latest|size|mode|error)":[^,}]*' | tr '\n' ' '; echo; }
echo "== the app as installed"; up; offer
echo "== install, as the button does"; for i in $(seq 90); do curl -s $B/api/robots | grep -q '"ready": *true' && break; sleep 2; done; S=$SECONDS; curl -s -X POST -H 'content-type: application/json' -d '{}' $B/api/update/install; echo " after $((SECONDS - S)) s"
for i in $(seq 300); do w=$(curl -s -m 5 $B/api/update/who | grep -o '"stage":"[^"]*"'); [ "$w" = "${o:-}" ] || echo "$((SECONDS - S)) s: $w"; o=$w; case "$w" in *ready*) curl -s -X POST $B/api/update/go > /dev/null;; *back*) curl -s $B/api/update/who; break;; *'""'*) break;; esac; sleep 1; done
echo "running now: $(ver)"; sleep 30; echo "tries after half a minute: $(cat $R/data/update/tries 2>/dev/null || echo none)"; offer
echo "== helpers, started as the app starts them"; for i in 1 2 3; do $E $R/libsdp.so --nakijk=1 --parent=$P > $R/h.txt 2>&1 & H=$!; for k in $(seq 40); do kill -0 $H 2>/dev/null || break; sleep .5; done; echo "helper $i gone after $k halves: tries $(cat $R/data/update/tries 2>/dev/null || echo none); $(tail -c 300 $R/h.txt | tr '\n' '|')"; done
down; up; offer; down; up; down

#!/bin/sh
# Local synthetic fixture. No network or example videos needed.
set -eu
cd "$(dirname "$0")"
ff=${FFMPEG:-ffmpeg}
tmp=$(mktemp -d "${TMPDIR:-/tmp}/denoise-test.XXXXXXXX")
trap 'rm -f "$tmp"/in.mp4 "$tmp"/out.mp4 "$tmp"/timing.txt; rmdir "$tmp"' EXIT
"$ff" -hide_banner -v error -f lavfi \
    -i 'testsrc2=size=640x360:rate=30000/1001,drawbox=x=0:y=0:w=200:h=360:color=gray:t=fill,noise=alls=18:allf=t+u' \
    -frames:v 21 -c:v libx264 -crf 12 -pix_fmt yuv420p -colorspace bt709 -color_primaries bt709 -color_trc bt709 "$tmp/in.mp4"
./denoise "$tmp/in.mp4" "$tmp/out.mp4"
"$ff" -v error -i "$tmp/out.mp4" -fps_mode passthrough -c:v rawvideo -f framemd5 "$tmp/timing.txt"
awk '/^#dimensions/ && /640x360/ {ok=1}
     /^#tb/ && /1001\/30000/ {rate=1}
     /^0,/ {if ($3+0 != n) bad=1; n++}
     END {if(!ok || !rate || n!=21 || bad) exit 1}' "$tmp/timing.txt"
# Mean absolute luma change on the static patch in 8-bit code values.
score() {
    "$ff" -v error -i "$1" -vf 'format=yuv420p,crop=128:224:32:64,signalstats,metadata=print:key=lavfi.signalstats.YDIF:file=-' -f null - |
        awk -F= '/lavfi.signalstats.YDIF=/ {sum+=$2; n++} END{if(n!=21) exit 1; print sum/(n-1)}'
}
before=$(score "$tmp/in.mp4")
after=$(score "$tmp/out.mp4")
printf 'Static patch YDIF: %s -> %s\n' "$before" "$after"
awk -v a="$before" -v b="$after" 'BEGIN {if(!(b<a)) exit 1}'
if ./denoise "$tmp/in.mp4" "$tmp/out.mp4" >/dev/null 2>&1; then
    echo "Overwrite protection failed" >&2
    exit 1
fi
echo "Passed geometry, frame timing, flat-patch fluctuation and overwrite checks."

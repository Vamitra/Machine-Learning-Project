set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
META="$SCRIPT_DIR/metadata"
WORK="${WB_WORK:-$([ -d /content ] && echo /content/wb_work || echo $HOME/wb_work)}"
PUBLISH="${WB_PUBLISH:-/content/drive/MyDrive/wb_project/data}"
OUT="$WORK/out"; RAW="$WORK/raw"

untar() { echo "  unpacking $(basename "$1")"; tar -xf "$1" -C "$2"; }

case "${1:-}" in
push)
  mkdir -p "$PUBLISH"
  [ -f "$PUBLISH/waterbirds.tar" ] || tar -cf "$PUBLISH/waterbirds.tar" -C "$RAW" waterbird_complete95_forest2water2
  for d in "$OUT"/masks/*/; do t=$(basename "$d"); tar -cf "$PUBLISH/masks_$t.tar" -C "$OUT" "masks/$t"; done
  for d in "$OUT"/swaps/*/*/; do
    t=$(basename "$(dirname "$d")"); s=$(basename "$d")
    tar -cf "$PUBLISH/swaps_${t}_${s}.tar" -C "$OUT" "swaps/$t/$s"; done
  [ -d "$OUT/donors" ] && [ ! -f "$PUBLISH/donors.tar" ] && tar -cf "$PUBLISH/donors.tar" -C "$OUT" donors
  mkdir -p "$PUBLISH/report_images" && cp "$OUT"/reports/*.jpg "$PUBLISH/report_images/" 2>/dev/null || true
  date -u +"%Y-%m-%dT%H:%MZ" > "$PUBLISH/PUBLISHED_AT.txt"
  ls -lh "$PUBLISH"
  ;;
metadata)
  mkdir -p "$META/reports"
  rm -rf "$META/splits" "$META/manifests"
  cp -r "$OUT/splits" "$OUT/manifests" "$META/"
  cp "$OUT"/reports/*.json "$OUT"/reports/*.csv "$META/reports/" 2>/dev/null || true
  echo "metadata updated in $META; now git add/commit/push"
  du -sh "$META"
  ;;
pull|pull-all)
  [ -d "$META/splits" ] || { echo "No metadata in $META. Did you clone the repo and run this from it?"; exit 1; }
  [ -f "$PUBLISH/waterbirds.tar" ] || { echo "No tars in $PUBLISH. Is Drive mounted and the wb_project shortcut added?"; exit 1; }
  mkdir -p "$OUT" "$RAW"
  cp -r "$META/splits" "$META/manifests" "$META/reports" "$OUT/"
  [ -d "$RAW/waterbird_complete95_forest2water2" ] || untar "$PUBLISH/waterbirds.tar" "$RAW"
  untar "$PUBLISH/masks_reference.tar" "$OUT"
  for t in "$PUBLISH"/swaps_*.tar; do untar "$t" "$OUT"; done
  if [ "$1" = "pull-all" ]; then
    for t in "$PUBLISH"/masks_*.tar; do [ "$(basename "$t")" = masks_reference.tar ] || untar "$t" "$OUT"; done
    [ -f "$PUBLISH/donors.tar" ] && untar "$PUBLISH/donors.tar" "$OUT"
  fi
  echo "ready in $WORK (tars published $(cat "$PUBLISH/PUBLISHED_AT.txt" 2>/dev/null || echo '?'))"
  ;;
*) echo "usage: $0 pull|pull-all|push|metadata"; exit 1 ;;
esac

#!/usr/bin/env bash
# Step 00: fetch raw data onto fast local disk.
#   bash 00_fetch_data.sh small     # Waterbirds + CUB + segmentations (~2.5 GB, minutes)
#   bash 00_fetch_data.sh places    # ONE streamed pass over Places365 high-res train (~105 GB, 1-2 h)
# Run "places" in the background right away (nohup ... &); steps 01-02 don't need it.
# Works on Linux, macOS, and Windows via WSL2.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$SCRIPT_DIR:${PYTHONPATH:-}"
WORK="${WB_WORK:-$([ -d /content ] && echo /content/wb_work || echo $HOME/wb_work)}"
TAR=$(command -v gtar || command -v tar)
if "$TAR" --version 2>/dev/null | grep -q GNU; then WILD="--wildcards"; else WILD=""; fi
if command -v md5sum >/dev/null; then MD5="md5sum"; else MD5="md5 -r"; fi
fetch() { curl -L --fail --retry 5 -o "$2" "$1"; }
RAW="$WORK/raw"
PLACES_DIR="${WB_PLACES_DIR:-$RAW/places}"
mkdir -p "$RAW" "$PLACES_DIR"
cd "$RAW"

WATERBIRDS_URL="https://nlp.stanford.edu/data/dro/waterbird_complete95_forest2water2.tar.gz"
CUB_URL="https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz"
# Segmentations: open https://data.caltech.edu/records/20097, copy the segmentations.tgz
# download link, and run:  SEG_URL="<link>" bash 00_fetch_data.sh small
SEG_URL="${SEG_URL:-}"
PLACES_URL="http://data.csail.mit.edu/places/places365/train_large_places365standard.tar"
PLACES_MD5="67e186b496a84c929568076ed01a8aa1"   # from the group_DRO README

case "${1:-small}" in
small)
  [ -d waterbird_complete95_forest2water2 ] || { fetch "$WATERBIRDS_URL" wb.tgz && "$TAR" -xzf wb.tgz && rm wb.tgz; }
  [ -d CUB_200_2011 ] || { fetch "$CUB_URL" cub.tgz && "$TAR" -xzf cub.tgz && rm cub.tgz; }
  [ -d segmentations ] || [ -n "$SEG_URL" ] || { echo "Set SEG_URL (see comment at top)"; exit 1; }
  [ -d segmentations ] || { fetch "$SEG_URL" seg.tgz && "$TAR" -xzf seg.tgz && rm seg.tgz; }
  echo "counts: waterbirds jpg=$(find waterbird_complete95_forest2water2 -name '*.jpg' | wc -l)" \
       "cub jpg=$(find CUB_200_2011/images -name '*.jpg' | wc -l)" \
       "seg png=$(find segmentations -name '*.png' | wc -l)   (expect 11788 each)"
  ;;
peek)
  curl -sL "$PLACES_URL" | "$TAR" -tf - 2>/dev/null | head -5 || true
  ;;
places)
  PATTERNS=$(python -c "import config; print(' '.join('*data_large'+c+'/*' for c in config.all_extract_categories()))")
  echo "extracting: $PATTERNS"
  # tee -> md5sum verifies the whole stream even though we only keep a subset.
  curl -sL --retry 5 "$PLACES_URL" \
    | tee >($MD5 | awk '{print $1}' > "$PLACES_DIR/stream.md5") \
    | "$TAR" -xf - -C "$PLACES_DIR" $WILD $PATTERNS \
    || echo "tar reported unmatched patterns; check the per-category counts below"
  sleep 5
  echo "md5 got $(cat "$PLACES_DIR/stream.md5") expected $PLACES_MD5"
  for d in $(python -c "import config; print(' '.join(config.all_extract_categories()))"); do
    echo "$d $(ls "$PLACES_DIR/data_large$d" 2>/dev/null | wc -l)"
  done
  ;;
*) echo "usage: $0 small|peek|places"; exit 1 ;;
esac

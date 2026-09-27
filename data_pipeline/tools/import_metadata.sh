set -euo pipefail
ZIP="${1:?usage: import_metadata.sh path/to/keep2.zip}"
META="$(cd "$(dirname "$0")/.." && pwd)/metadata"
TMP="$(mktemp -d)"
unzip -q "$ZIP" 'wb_work/out/splits/*' 'wb_work/out/manifests/*' 'wb_work/out/reports/*' -d "$TMP"
rm -rf "$META" && mkdir -p "$META/reports"
cp -r "$TMP/wb_work/out/splits" "$TMP/wb_work/out/manifests" "$META/"
find "$TMP/wb_work/out/reports" -maxdepth 1 \( -name '*.json' -o -name '*.csv' \) -exec cp {} "$META/reports/" \;
rm -rf "$TMP"

fail=0
chk() { if [ "$2" = "$3" ]; then echo "  ok   $1 ($2)"; else echo "  FAIL $1: got $2, expected $3"; fail=1; fi; }
chk "screened donors.csv lines" "$(wc -l < "$META/manifests/donors.csv" | tr -d ' ')" 14784
chk "bird scores lines"        "$(wc -l < "$META/reports/04b_bird_scores.csv" | tr -d ' ')" 16001
chk "reference swaps lines"    "$(wc -l < "$META/manifests/swaps_reference_train.csv" | tr -d ' ')" 9591
chk "train split lines"        "$(wc -l < "$META/splits/train.csv" | tr -d ' ')" 4796
grep -q 2fe4e322b616011b "$META/splits/SPLITS_INFO.json" && echo "  ok   train split hash 2fe4e322b616011b" \
  || { echo "  FAIL train split hash differs"; fail=1; }
du -sh "$META"
[ $fail = 0 ] && echo "metadata imported OK" || { echo "metadata check FAILED: wrong keep2.zip?"; exit 1; }

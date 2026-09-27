set -euo pipefail
export WB_WORK="${WB_MOCK_WORK:-/tmp/wb_mock}"
rm -rf "$WB_WORK" /tmp/group_DRO
git clone -q --depth 1 https://github.com/kohpangwei/group_DRO.git /tmp/group_DRO
export GROUP_DRO_SCRIPTS=/tmp/group_DRO/dataset_scripts
python tests/make_mock.py
python 01_splits.py
python 02_reference_masks.py
python 03_validate_reconstruction.py
python 04_donors.py > /dev/null
python 05_generate_swaps.py --split train --mask-type reference
echo "SMOKE TEST PASSED (mock data in $WB_WORK, safe to delete)"

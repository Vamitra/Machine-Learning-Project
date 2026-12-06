# Background-Swap Model Selection Pipeline

## Setup

The pipeline is primarily designed for Google Colab (GPU runtime recommended for SAM masking, donor screening, and feature extraction), with full support for local development:

```bash
pip install -r data_pipeline/requirements.txt
cd data_pipeline
```

Scripts read configuration from [data_pipeline/config.py](data_pipeline/config.py) and store working files under `WB_WORK` (optional environment variable):
- **Colab default:** `/content/wb_work` (used automatically when `/content` exists)
- **Local default:** `$HOME/wb_work`

## Shared CLI Flags

- `--encoder`: `{vit_b16, clip_vitb16, convnext_b, dinov2_b}` (required where listed)
- `--val-split`: `{val_bal, val_sp}` (default: `val_bal`)
- `--audit-mask-type`: `{reference, sam, box, dilate_090, dilate_080, dilate_070, dilate_060, erode_090, erode_080, erode_070, erode_060}` (default: `reference`)

Unless noted, output paths below are relative to `$WB_WORK/out/`.

## Pipeline Steps

### 1. Data Preparation, Masks, and Swaps

| Script | Description | CLI Arguments (defaults) | Outputs |
| --- | --- | --- | --- |
| `00_fetch_data.sh` | Download/extract Waterbirds, CUB, segmentations, and Places365 subset | `small\|peek\|places` (`small`; set `SEG_URL` for segmentations) | `$WB_WORK/raw/waterbird_complete95_forest2water2/`<br>`$WB_WORK/raw/CUB_200_2011/`<br>`$WB_WORK/raw/segmentations/`<br>`$WB_WORK/raw/places/` |
| `01_splits.py` | Build deterministic splits and eval-only group map; check counts | — | `splits/{train,val_bal,val_sp,test,test_D,test_E,test_E1,test_E2}.csv`<br>`splits/groups_EVAL_ONLY.csv`<br>`splits/SPLITS_INFO.json` |
| `02_reference_masks.py` | Binarize CUB soft segmentations at `0.5` | — | `masks/reference/<id:05d>.png`<br>`manifests/reference_masks.csv`<br>`reports/02_reference_masks.json` |
| `02b_sam_masks.py` | Generate box-prompted SAM masks on Waterbirds composites | `--split` (`train`)<br>`--checkpoint` (`$WB_WORK/sam_vit_h.pth`)<br>`--model-type` (`vit_h`) | `masks/sam/<id:05d>.png`<br>`reports/02b_sam_<split>.json` |
| `02c_edited_masks.py` | Build `box` and IoU-targeted `dilate_*`/`erode_*` masks | `--split` (`val_bal`)<br>`--workers` (`8`) | `masks/{box,dilate_*,erode_*}/<id:05d>.png`<br>`reports/02c_edited_masks_<split>.csv`<br>`reports/02c_edited_masks_<split>.json`<br>`reports/02c_edited_masks_<split>_qc.jpg` |
| `03_validate_reconstruction.py` | Reconstruct 52 composites to verify MAE vs. released images | — | `reports/03_validation.csv`<br>`reports/03_validation.json`<br>`reports/03_validation_grid.jpg` |
| `04_donors.py` | Sample up to 1,000 Places365 donors/category into `train_aug` and `audit` | — | `donors/<cat>/*.jpg`<br>`manifests/donors.csv`<br>`reports/04_donors.json`<br>`reports/04_donor_contact_sheet.jpg` |
| `04b_screen_donors.py` | Remove donors with Faster R-CNN `bird_score >= 0.3` | — | `manifests/donors_unscreened.csv`<br>`manifests/donors.csv`<br>`reports/04b_bird_scores.csv`<br>`reports/04b_bird_screen.json`<br>`reports/04b_bird_screen_sheet.jpg` |
| `05_generate_swaps.py` | Composite foregrounds onto sampled donor backgrounds | `--split` (`train`)<br>`--mask-type` (`reference`)<br>`--pool` (`train_aug`)<br>`--copies` (`2`)<br>`--workers` (`8`) | `swaps/<mask_type>/<split>/<id:05d>_<copy>.jpg`<br>`manifests/swaps_<mask_type>_<split>.csv`<br>`reports/05_swaps_<mask_type>_<split>.json`<br>`reports/05_swaps_<mask_type>_<split>_qc.jpg` |
| `07_mask_quality.py` | Score a mask type vs. `reference` (IoU, `e_ret`, `e_del`) | `--mask-type` (req.)<br>`--split` (`train`) | `reports/07_quality_<mask_type>_<split>.csv`<br>`reports/07_quality_<mask_type>_<split>.json`<br>`reports/07_quality_<mask_type>_<split>_worst.jpg` |

### 2. Feature Extraction, Probes, Auditing, and Evaluation

| Script | Description | CLI Arguments (defaults) | Outputs |
| --- | --- | --- | --- |
| `08_extract_features.py` | Cache `final` and `intermediate` frozen encoder embeddings | `--encoder`<br>`--variants` (`original`, `<mask_type>`; default: all) | `features/<encoder>/<variant>/<split>.npz` |
| `09_linear_probe.py` | Fit L2 logistic regression heads with `test_D` diversity gating | `--encoder` | `models/<encoder>/candidate_<idx:04d>.pkl`<br>`models/<encoder>.json` |
| `09b_metrics.py` | Compute `val_bal`, `val_sp`, and `test_D` metrics for cached heads | `--encoder` | `reports/<encoder>/heads.json`<br>`reports/<encoder>/pool_summary.csv` |
| `10_audit.py` | Compute `S_flip`, `S_JS`, and comparator scores (incl. EIIL); select heads | `--encoder`<br>`--val-split`<br>`--audit-mask-type` | `reports/<encoder>/<val_split>/<audit_mask_type>/candidates.csv`<br>`reports/<encoder>/<val_split>/<audit_mask_type>/selections.json` |
| `11_heldout_eval.py` | Evaluate selections and `test_E1` oracle `f*` on `test_E2` with bootstrap CIs | `--encoder`<br>`--val-split`<br>`--audit-mask-type` | `reports/<encoder>/<val_split>/<audit_mask_type>/eval_summary.json` |
| `12_controls.py` | Run constant-predictor and logit temperature-scaling controls | `--encoder`<br>`--val-split`<br>`--audit-mask-type` | `reports/<encoder>/<val_split>/<audit_mask_type>/controls.json` |
| `13_m3_analysis.py` | Run subsampled `(n, K)` `budget` or SAM-vs-ref `crossing` analysis | `budget\|crossing` (req.)<br>`--encoder`<br>`--val-split`<br>`--audit-mask-type` (`{reference,sam}`, `reference`)<br>`--draws` (`100`)<br>`--pool` (`initial`) | **budget:**<br>`reports/<encoder>/<val_split>/<audit_mask_type>/budget_draws.csv`<br>`reports/<encoder>/<val_split>/<audit_mask_type>/budget_summary.csv`<br>**crossing:**<br>`reports/<encoder>/<val_split>/crossing.csv`<br>`reports/<encoder>/<val_split>/crossing_pairs.csv`<br>`reports/<encoder>/<val_split>/crossing_summary.json` |
| `14_mask_error_figure.py` | Plot audit regret vs. realized median IoU across encoders/conditions | `--val-split` | `reports/m3/regret_vs_iou_<val_split>.png`<br>`reports/m3/regret_vs_iou_<val_split>.csv` |

## Group Sharing and Prebuilt Artifacts

These folders and scripts are only for distributing prebuilt datasets, masks, swaps, and metadata across team members (not needed when running `00`–`14` from scratch):

- `data/`: Shared archive bundle containing `waterbirds.tar`, `donors.tar`, `masks_*.tar`, `swaps_*.tar`, `cub_meta/`, `splits/`, `manifests/`, `reports/`, `report_images/`, and `PUBLISHED_AT.txt`.
- `data_pipeline/metadata/`: Git-tracked snapshot of `splits/`, `manifests/`, and `reports/`.

| Script | Description | CLI Arguments (defaults) | Outputs |
| --- | --- | --- | --- |
| `06_publish.sh` | Sync tarballs and metadata across `$WB_WORK`, `$WB_PUBLISH`, and repo | `pull\|pull-all\|push\|metadata` | Tarballs and `PUBLISHED_AT.txt` in `$WB_PUBLISH`<br>`data_pipeline/metadata/`<br>Unpacked `$WB_WORK` |
| `verify_data.py` | Verify pulled splits, masks, and swaps against team metadata, or check `.npz` features | `--features ENCODER` (optional) | `reports/verify_mask_overlay.jpg` (when `--features` omitted) |
| `tools/import_metadata.sh` | Import `splits/`, `manifests/`, `reports/` from a zip and verify hashes | `<zip_path>` (required) | `data_pipeline/metadata/splits/`<br>`data_pipeline/metadata/manifests/`<br>`data_pipeline/metadata/reports/` |

## Smoke Test

Run steps `01`–`05` end-to-end on synthetic mock data in `/tmp/wb_mock`:

```bash
cd data_pipeline && bash tests/run_mock.sh
```

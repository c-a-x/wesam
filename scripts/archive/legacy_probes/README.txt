Legacy one-off probes, sweeps and ad-hoc evaluation scripts.

Moved here during the 2026-10-29 directory cleanup. They produced historical
numbers under outputs/legacy/ but are superseded by:
  - scripts/train/run_semisup_manifest.py
  - scripts/train/run_polyp_manifest.py
  - scripts/train/run_medical_manifest.py
  - scripts/evaluate/export_test_predictions.py
  - scripts/evaluate/export_test_predictions_v5.py
  - scripts/analysis/select_clean_examples8.py

Not maintained; imports assume they sit in the DuetSAM root directory.

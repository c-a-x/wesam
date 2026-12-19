Archived launch/queue scripts (2026-07 ~ 2026-09 campaigns).

These were one-off GPU queue drivers from earlier experiment rounds. They are
kept for provenance only and are NOT expected to run from this location:
several of them resolve the project root via __file__-relative paths
(e.g. Path(__file__).resolve().parents[1]), which now points at
DuetSAM/scripts instead of DuetSAM. Move a script back to DuetSAM/scripts/
before re-running it.

Current, maintained scripts live in scripts/train/, scripts/evaluate/,
scripts/ablate/, scripts/reproduce/, and scripts/analysis/.

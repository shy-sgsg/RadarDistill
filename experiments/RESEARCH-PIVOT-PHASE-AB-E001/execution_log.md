# E001 execution log

All raw and checkpoint files remain under `/tmp/RadarDistill-phase-b/E001`; they are not tracked in Git. The frozen protocol/config/splits were committed as `3e1a3e5` before model fitting. No model fits occurred during the data-inspection command.

| Stage | Command | Outcome |
|---|---|---|
| Synthetic data generation | `python scripts/research_pivot_phase_ab/generate_synthetic_sensor_data.py` | Generated 2,400 cycles; raw archive 2,075,493 bytes. |
| Pre-fit inspection and split creation | `python scripts/research_pivot_phase_ab/inspect_public_sensor_data.py` | 2,400 samples, 120 run groups, 16 features, no missing values; all three labels present in every split; `model_fits_performed=0`. |
| Frozen fitting | `python scripts/research_pivot_phase_ab/run_phase_b_baseline.py` | 13 fits; CPU; one BLAS thread; 14.37 seconds; peak RSS 201,564,160 bytes; `test_archive_opened=false`. Full command output is preserved in the runtime `run.log`. |
| One final evaluation | `python scripts/research_pivot_phase_ab/analyze_phase_b_baseline.py` | Opened sealed test once; 13 checkpoints scored on 360 cycles / 18 run groups; 1,000 group-bootstrap resamples per checkpoint. Started `2026-11-30T10:50:43.998610+00:00`, completed `2026-11-30T10:51:17.682121+00:00`. Guard record: `test_evaluation_count=1`, status `COMPLETED`. |

After training, the learning-curve audit found that the initial `selected_checkpoint` field marked every new validation best. Those flags were retained as `new_best_validation_score`; `selected_checkpoint` was corrected to one selected epoch per MLP run from the frozen best-epoch records. No model was refit and no test data was reopened. The test plot was also refreshed from saved `metrics.json` only. The final-analysis log records a Matplotlib cache fallback to `/tmp` because `/home/shy/.config/matplotlib` is not writable. It did not change project data or protocol. UCI retrieval attempts and blockers are recorded in `source_manifest.json.

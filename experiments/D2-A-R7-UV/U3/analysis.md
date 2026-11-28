# U3 Engineering Gate Results

**Protocol:** v1.4; **status:** PASS.
**Run:** 16 fixed Train scenes; 200 AdamW updates per model; CPU microbatch 4 pairs; IQ not persisted.
**Runtime:** 49.03 seconds for manifest replay, both model checks, and reports.

| Model | Parameters | Initial loss | Final loss | Loss reduction | H1−H0 target logit | Target-vs-background margin change | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| U-RawDense | 36,165 | 0.709811 | 0.001399 | 99.8% | 12.869517 | 108.323777 | PASS |
| U-FFTDense | 37,345 | 0.928260 | 0.002046 | 99.8% | 24.638409 | 23.345645 | PASS |

The registered 32-scene train batch was regenerated in full and verified before selecting its first 16 scenes. The engineering gate requires at least a 25% full-16 loss reduction, a positive H1-minus-matched-H0 target logit, and an increase in the H1 target-vs-background margin. Physical-frequency mapping, phase behavior of the fixed FFT frontend, model gradients, and checkpoint round trips are checked by `tests/test_d2a_r7uv_u3.py` and the U1/U2 targeted suite.

The targeted regression command `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src /home/shy/anaconda3/envs/AISAR/bin/python -m pytest -q -p no:cacheprovider tests/test_d2a_r7uv_u1.py tests/test_d2a_r7uv_u2.py tests/test_d2a_r7uv_u3.py` completed with **19 passed**. A post-run probe in the restricted, non-elevated command sandbox found `torch.cuda.is_available() == false`, device count 0, and `nvidia-smi` unable to access the driver stream. This did not establish that the host GPU was absent; U3 explicitly ran on CPU. A later elevated U4 preflight successfully reached the required RTX 3050 and is recorded separately in `../U4/preflight.json`.

Raw-IQ common-phase and one-bin frequency-shift output changes are recorded in `metrics.json`; they have no pass threshold. This fixed-scene CPU run only establishes that the code can learn these 16 training scenes. It is not U4 training, held-out evaluation, evidence of generalization, or a research performance result.

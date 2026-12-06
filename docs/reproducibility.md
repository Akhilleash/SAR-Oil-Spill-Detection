# Reproducibility

Every training/evaluation run must:
- be launched from a config in `configs/experiment/`;
- set seeds for `random`, `numpy`, `torch` and CUDA, and enable deterministic
  cuDNN settings where practical;
- write to `experiments/<run_id>/`: resolved config, seed, git commit hash,
  `pip freeze`, training logs, metrics and the split files used;
- evaluate on the test split only for final reporting, never for model selection.

Metrics quoted in any document must link to the `experiments/<run_id>/` they
came from.

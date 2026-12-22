# configs

Versioned model, training, and evaluation configuration.

- `models/` holds one TOML file per model-size preset (`smoke`, `tiny`, `mini`, `small`, `base`, `medium`, `large`). The file is the readable copy of the preset in `crates/midman-model-config`, and the test `tests/preset_files.rs` in that crate fails if a file drifts from the code.
- `gpu-train-settings.txt` holds the settings of GPU training for the workflow "midman-ai GPU train from settings": one `name = value` per line (the inputs of `gpu-train.yml`, `devices`, and data inputs such as `request_percent`). See `docs/ci-and-workflows.md`, `gpu_settings.py`.
- `train-settings.txt` holds the settings of the Train workflow, one `name = value` per line (the names are the inputs of `train.yml`; a name left out takes the workflow's default). Edit it on GitHub and run the workflow `train-from-settings.yml`, which checks it with `scripts/train_settings.py` and starts Train with it; `check_only` shows the table without starting anything. A test fails if the file stops passing the check or stops naming an input.
- Evaluation configs: nothing here yet.

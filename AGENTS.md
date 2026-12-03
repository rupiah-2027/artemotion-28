# ArtEmotion-28

## Entry points and checks

- Put team experiments in `analysis/` or `scripts/`; keep the released annotations, phase inputs, images, and reference baselines intact.
- Run from the checkout root unless invoking a reference baseline directly: those scripts expect their own `baselines/stN/` working directory. For ST1, `uv run --locked bash run_all.sh text_only` runs one mode; `uv run --locked python predict_phase.py --phase dev` needs both reference checkpoints.
- Quick checks from the root: `python3 scripts/verify_dataset.py` checks release integrity without dependencies; `uv run --no-project --with numpy --with pandas python analysis/test_metrics.py` checks ST1/ST3 metrics without installing the project's Torch/CUDA stack.
- Use the remote GPU server for training, evaluation runs, and dataset builds. Visual-caption generation uses its own inline dependencies: `uv run --python 3.11 scripts/generate_visual_captions.py --backend molmo --limit 12`. See [scripts/VISUAL_CAPTIONS.md](scripts/VISUAL_CAPTIONS.md) for model downloads, cache, and full runs.

## Experiments and scoring

- Use `painting` or `image_name` as the artwork key for joins, splits, and bootstrap resampling; numeric `image_id` collides across paintings. Reuse `analysis/common.py` for emotion indices, language normalization, and ST2/ST3 targets (at least five annotators **after** dropping ambiguous emotions).
- Use `analysis/train_st1.py` for entry experiments. It selects checkpoints on a fixed painting-grouped train holdout by default, leaving `val` for comparison. Image modes need the cache built from `baselines/st1/` with `uv run --locked python precompute_image_pixels.py`. Reusing `--tag` resumes its checkpoint; use a fresh tag when changing settings.
- `analysis/score.py st1 --tag TAG --preds FILE[:COLUMN] ...` expects aligned labeled val rows, not submission CSVs. `st3` takes `painting,language,p_positive` and rebuilds gold from val. Use paired painting-bootstrap intervals for comparisons; the ST1 `test_proxy` is still a val score with English, Arabic, and Chinese omitted.
- `phase_inputs/dev/stN_test.csv` lists development prediction rows. ST1 submissions require both text-only and multimodal predictions for every opaque ID, including decoys; do not deduplicate repeated captions. Never use annotations of evaluation paintings from external releases.
- Commit reproducible JSON/Markdown summaries in `analysis/out/`; keep checkpoints, per-row predictions, generated caption datasets/caches, and evaluation data out of Git.

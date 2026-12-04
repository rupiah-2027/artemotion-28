# analysis/

Evaluation and split tooling for our ArtEmotion-28 entry. The official folders
(`annotations/`, `baselines/`, `phase_inputs/`, ...) are left untouched.

| Script | GPU | What it does | Output |
|---|---|---|---|
| `audit_splits.py` | no | split leakage, image near-duplicates, artist overlap, language spellings, year/era/style shift of val | `out/audit.*` |
| `score.py st1` | no | official ST1 metric + test-proxy (no EN/AR/ZH), painting-bootstrap CIs, paired deltas, per-language/class, `--by era art_style` | `out/<tag>_st1.*` |
| `score.py st3` | no | official ST3 contrast + log loss, CIs, train language-prior reference | `out/<tag>_st3.*` |
| `era_signal.py` | no | does era/style/genre/artist predict a language's p_positive beyond the prior? (train, grouped CV) | `out/era_signal.*` |
| `decoy_check.py` | yes | local replica of the Codabench decoy checks (McNemar for multimodal, >=99% agreement for text-only) | `out/<tag>_decoy.*` |
| `train_st1.py` | yes | ST1 training with early stopping on a painting-grouped train holdout and the official metric | `out/runs/<tag>.json` |
| `st1_submission.py` | no | checks archive contents, labels, and exact ID coverage against the phase input | stdout |
| `st1_dinov3.py` | yes | tests a frozen DINOv3 image prior with a fixed XLM-R checkpoint and packages both dev runs | `out/<tag>_st1.*`, `out/<tag>_fusion.*`, dev ZIP |
| `train_st3_clip.py` | no, with cached embeddings | trains a small head on frozen CLIP features and compares it with the reference and the language prior | `out/<tag>_st3.*`, `out/<tag>_run.*`, dev ZIP |
| `st3_submission.py` | no | checks the ZIP, probabilities, and exact painting-language coverage | stdout |
| `test_metrics.py` | no | checks the vectorised metrics against reference loops | stdout |

Conventions: bootstrap n=1000, seed 0; the resampling unit is the painting.
Only the `json`/`md` summaries in `out/` are committed; per-row predictions and
checkpoints stay local (see `.gitignore`).

See the [Molmo visual-caption experiment](../scripts/VISUAL_CAPTIONS.md#molmo-7b-o-validation-results) for the overall and English-subset ST1 findings and links to the scoring reports.

## ST1 development submission

On the GPU server, run `uv sync --locked` from the checkout root. In `baselines/st1/`,
reuse the two official checkpoints or train the missing modes with
`uv run --locked bash run_all.sh text_only` or `uv run --locked bash run_all.sh multimodal`.
Still in `baselines/st1/`, generate the archive with `uv run --locked python predict_phase.py --phase dev`.
`run_all.sh` skips a mode if its validation prediction CSV already exists. If
you have that CSV but lost its checkpoint, use `finetune_st1.py --mode <mode>` directly.
For multimodal training, run `precompute_image_pixels.py` first if the pixel cache is missing.

From the checkout root, check the ZIP before uploading it:

```bash
uv run --locked python analysis/st1_submission.py baselines/st1/results/st1_dev_submission.zip
```

Upload it to ST1 development on Codabench. Record both macro-F1 scores and
both decoy-check outcomes. The local archive checks verify the submission
format. Codabench verifies the actual decoy pairs.

### Test the DINOv3 image prior

Start after the baseline upload passes. The
[DINOv3 checkpoint](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m)
requires access on Hugging Face. Confirm that the GPU server can download it.
From the checkout root on the GPU server, train the longer XLM-R run with the
same seed and painting holdout as the one-epoch run. Use a fresh tag so the
one-epoch checkpoint remains available for comparison.

```bash
uv run --locked python analysis/train_st1.py \
  --mode text_only --tag text_holdout_lowram_s42_e8 --low-ram \
  --seed 42 --select-on train_holdout --holdout-frac 0.1 --holdout-seed 0 \
  --num-train-epochs 8 --early-stopping-patience 2
```

`--low-ram` defaults to train and evaluation batches of 16. Two gradient
accumulation steps give an effective batch of 32 on one GPU. The option disables
loader workers and pinned memory and saves model-only checkpoints. Training
selects the best checkpoint on the train holdout. If interrupted, keep the
checkpoints and use a fresh tag to train again. The saved weights support
inference, but the missing optimizer state prevents an exact training resume.

Wait for `analysis/out/runs/text_holdout_lowram_s42_e8.json`, then run the
DINOv3 comparison. If you already have a suitable text-only checkpoint with
a matching train-holdout report, use that tag in `--text-tag` instead.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
uv run --locked --extra dinov3 python -u analysis/st1_dinov3.py \
  --text-tag text_holdout_lowram_s42_e8 --tag dinov3_prior_lowram_s42_e8 \
  --image-batch-size 4 --text-batch-size 16
```

The experiment uses a count-weighted logistic head on frozen image embeddings
and language indicators. It fits the head outside the text run's holdout and
chooses the fusion weight on that holdout. Weight zero is the same XLM-R
without the image prior. Development labels are used for scoring and the local
decoy rehearsal after the weight is fixed.

Read `analysis/out/dinov3_prior_lowram_s42_e8_fusion.md` for the paired gain and local
decoy outcome. The detailed scores and per-language results are in
`analysis/out/dinov3_prior_lowram_s42_e8_st1.md`. Upload the second archive only if the
local decoy checks pass and the paired 95% interval is above zero. Find the ZIP
at `baselines/st1/results/runs/dinov3_prior_lowram_s42_e8/st1_dev_submission.zip`.

## ST3 CLIP development comparison

Use the [official CLIP logistic regression](../baselines/st3/README.md) as the
fallback. The [previous ST3 report](out/baseline_st3.md) records its development
contrast and log loss alongside the language prior.

Run the reference on the GPU server from the checkout root. The reference
caches the image embeddings and produces its own development ZIP. Run it
separately from other heavy jobs under the 16 GiB host RAM cap.

```bash
(
  cd baselines/st3 &&
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    uv run --locked python -u clip_language_lr.py --phase dev
)
```

Check the reference ZIP before training the candidate. The candidate uses
the same frozen embeddings and eligible training pairs. It trains a small
language-conditioned head for five epochs on CPU. Each painting-language
target contributes in proportion to its annotator count. The head uses the
image and target language.

```bash
uv run --locked python analysis/st3_submission.py baselines/st3/results/st3_dev_submission.zip

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
uv run --locked python -u analysis/train_st3_clip.py --tag st3_clip_head_s42 --epochs 5
```

Read `analysis/out/st3_clip_head_s42_st3.md` for the same-painting comparisons
with the official CLIP predictions and the train language prior. Inspect
within-painting contrast first and log loss second. Use the candidate over
the reference only if the paired contrast interval is above zero. The run
summary is in `analysis/out/st3_clip_head_s42_run.md`, and the validated
candidate ZIP is in `baselines/st3/results/runs/st3_clip_head_s42/`.

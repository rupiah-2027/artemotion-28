# ST1 development submission: 8,000-sample rehearsal

**2 December 2026.** The ST1 development submission goal is complete. Codabench scored both runs and passed the multimodal image check and the text-only consistency check. The archive covered all 16,114 development IDs in each CSV.

| Codabench metric | Result |
| --- | ---: |
| Text-only macro-F1 | 0.552904 |
| Multimodal macro-F1, correct painting | 0.188257 |
| Multimodal macro-F1, decoy painting | 0.174614 |
| Multimodal image reliance, correct minus decoy macro-F1 | +0.013643 |
| Multimodal image check p-value | 0.000375 (pass, below 0.05) |
| Text-only consistency | 100% (pass, at least 99%) |

The text-only run reused an existing trained XLM-R checkpoint. The multimodal run trained XLM-R + ViT for one epoch on 8,000 of the 152,447 labeled training rows. The unequal training budgets make the text-to-multimodal F1 gap unsuitable for estimating the effect of adding vision. The correct-versus-decoy comparison uses the same multimodal checkpoint and tests whether the painting helps. This run establishes a valid submission path, not a reproduction of the [full official baseline](../../baselines/st1/README.md).

## Run and scoring records

The GPU server had a 16 GiB host RAM limit. The temporary launcher called [`finetune_st1.py`](../../baselines/st1/finetune_st1.py) with zero loader workers, pinned memory disabled, two gradient accumulation steps, and model-only saves. The run used training seed 42 and the baseline's fixed sample seed 0.

```bash
# From baselines/st1/, with RUNNER set to the low-RAM launcher.
uv run --locked python "$RUNNER" --mode multimodal --num_train_epochs 1 \
  --per_device_train_batch_size 16 --per_device_eval_batch_size 16 \
  --max_train_samples 8000
uv run --locked python predict_phase.py --phase dev
uv run --locked python ../../analysis/st1_submission.py results/st1_dev_submission.zip
```

The [JSON record](st1_dev_8k_1epoch_codabench.json) lists the launcher overrides, archive hashes, and full metrics from Codabench's `scoring_result.zip` → `scores.json`. The scorer exited with code 0. The server checkout commit and exact checkpoint paths used for this upload were not captured.

## Next comparison

Run the [frozen DINOv3 image prior](../README.md#test-the-dinov3-image-prior) with a fixed XLM-R checkpoint selected on the training holdout. Compare against the same checkpoint at image weight zero. Use paired validation uncertainty and the local decoy check to decide whether to make a second upload.

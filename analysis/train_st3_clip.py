"""Train a language-conditioned ST3 head on the official frozen CLIP cache."""

import argparse
import csv
import hashlib
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from common import ANNOTATIONS, REPO, load_annotations, normalise_language, painting_table, sentiment_pairs, write_outputs
from score import score_st3
from st3_submission import DEV_INPUTS, KEYS, read_predictions, validate_predictions, write_submission

ST3_RESULTS = REPO / "baselines" / "st3" / "results"
CLIP_CACHE = ST3_RESULTS / "clip_image_features.npz"
CLIP_REFERENCE = ST3_RESULTS / "dev" / "predictions.csv"
LEARNING_RATE = 0.003
WEIGHT_DECAY = 0.01


class LanguageHead(nn.Module):
    def __init__(self, image_dim, language_count, rank):
        super().__init__()
        self.shared_visual = nn.Linear(image_dim, 1)
        self.visual_projection = nn.Linear(image_dim, rank, bias=False)
        self.language_weights = nn.Embedding(language_count + 1, rank, padding_idx=0)
        self.language_bias = nn.Embedding(language_count + 1, 1, padding_idx=0)
        nn.init.normal_(self.language_weights.weight[1:], std=0.05)
        nn.init.zeros_(self.language_bias.weight)

    def forward(self, images, languages):
        shared = self.shared_visual(images).squeeze(-1)
        interaction = (self.visual_projection(images) * self.language_weights(languages)).sum(dim=-1)
        return shared + self.language_bias(languages).squeeze(-1) + interaction


def load_clip_cache(path):
    with np.load(path, allow_pickle=False) as cache:
        names = pd.Index(cache["names"])
        features = np.asarray(cache["features"], dtype=np.float32)
    if (names.empty or not names.is_unique or features.ndim != 2 or features.shape[0] != len(names)
            or features.shape[1] == 0 or not np.isfinite(features).all()):
        raise ValueError(f"Invalid CLIP feature cache: {path}")
    return names, features


def image_features(paths, names, cache):
    indices = names.get_indexer(paths)
    if (indices < 0).any():
        raise ValueError(f"CLIP cache does not contain {paths.iloc[np.flatnonzero(indices < 0)[0]]!r}")
    return torch.from_numpy(cache[indices])


def train_head(images, languages, train, language_count, args):
    torch.manual_seed(args.seed)
    head = LanguageHead(images.shape[1], language_count, args.rank)
    optimizer = torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    counts = torch.from_numpy(train["n"].to_numpy(dtype=np.float32, copy=True))
    targets = torch.from_numpy((train["k"] / train["n"]).to_numpy(dtype=np.float32, copy=True))

    epoch_losses = []
    for epoch in range(args.epochs):
        sum_loss = 0.0
        for batch in torch.randperm(len(train)).split(args.batch_size):
            logits = head(images[batch], languages[batch])
            losses = F.binary_cross_entropy_with_logits(logits, targets[batch], reduction="none")
            weighted_loss = (losses * counts[batch]).sum()
            optimizer.zero_grad(set_to_none=True)
            (weighted_loss / counts[batch].sum()).backward()
            optimizer.step()
            sum_loss += weighted_loss.item()
        epoch_losses.append(sum_loss / counts.sum().item())
        print(f"Epoch {epoch + 1}/{args.epochs}: weighted training loss={epoch_losses[-1]:.6f}")
    return head.eval(), epoch_losses


def run(args):
    phase = pd.read_csv(DEV_INPUTS, dtype=dict.fromkeys([*KEYS, "image"], str))
    if not args.features.is_file() or not args.reference.is_file():
        raise ValueError("Run baselines/st3/clip_language_lr.py --phase dev to generate the CLIP cache and reference")
    with args.reference.open(encoding="utf-8", newline="") as handle:
        validate_predictions(read_predictions(handle), phase)
    names, features = load_clip_cache(args.features)
    annotations = load_annotations()
    train = sentiment_pairs(annotations, split="train")
    if train.empty:
        raise ValueError("No eligible ST3 training pairs")
    image_of = painting_table(annotations).set_index("painting")["image_name"]
    languages = pd.Index(sorted(train["language"].unique()))
    train_languages = torch.from_numpy(languages.get_indexer(train["language"]) + 1)
    phase_languages = torch.from_numpy(languages.get_indexer(normalise_language(phase["language"])) + 1)

    train_images = image_features(train["painting"].map(image_of), names, features)
    phase_images = image_features(phase["image"].str.strip(), names, features)
    head, epoch_losses = train_head(train_images, train_languages, train, len(languages), args)
    with torch.inference_mode():
        scores = head(phase_images, phase_languages).sigmoid().numpy()
    predictions = phase[KEYS].assign(p_positive=scores.round(6))

    output = ST3_RESULTS / "runs" / args.tag
    output.mkdir(parents=True, exist_ok=True)
    prediction_path = output / "predictions.csv"
    archive = output / "st3_dev_submission.zip"
    count = write_submission(archive, predictions, phase)
    predictions.to_csv(prediction_path, index=False)
    results = score_st3(argparse.Namespace(
        tag=args.tag, preds=[str(args.reference), str(prediction_path.relative_to(REPO))],
        names=["clip_reference", "clip_head"], annotations=ANNOTATIONS, n=1000, seed=0, no_prior=False))
    paired = next(row for row in results["paired_contrast"] if row["a"] == "clip_reference@all"
                  and row["b"] == "clip_head@all")
    better = paired["ci_low"] > 0
    record = {
        "config": {
            "tag": args.tag, "epochs": args.epochs, "rank": args.rank, "batch_size": args.batch_size,
            "seed": args.seed, "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
            "clip_features": str(args.features), "clip_reference": str(args.reference),
        },
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "clip_features_sha256": hashlib.sha256(args.features.read_bytes()).hexdigest(),
        "clip_reference_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
        "train_pairs": len(train),
        "train_paintings": int(train["painting"].nunique()),
        "epoch_training_loss_nats_per_annotator": epoch_losses,
        "paired_contrast_vs_clip_reference": paired,
        "recommended_over_reference": better,
        "submission": str(archive.relative_to(REPO)),
        "submission_pairs": count,
    }
    write_outputs(f"{args.tag}_run", record, "\n".join([
        f"# ST3 frozen CLIP head ({args.tag})", "",
        f"Trained for {args.epochs} epochs on {len(train):,} eligible release training pairs.",
        f"Paired contrast gain over the CLIP reference: {paired['point']:+.4f} "
        f"(95% interval [{paired['ci_low']:+.4f}, {paired['ci_high']:+.4f}]).",
        f"Recommended over the reference: {'yes' if better else 'no'}.",
        f"See [{args.tag}_st3.md]({args.tag}_st3.md) for contrast and log loss for all systems.", "",
        f"Archive: `{record['submission']}` ({count:,} painting-language pairs).",
    ]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--features", type=Path, default=CLIP_CACHE, help="Frozen CLIP cache from the reference run")
    parser.add_argument("--reference", type=Path, default=CLIP_REFERENCE, help="Official reference development CSV")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.tag):
        parser.error("Run tags must start with a letter or digit and contain only letters, digits, dots, hyphens, or underscores")
    if min(args.epochs, args.rank, args.batch_size) < 1:
        parser.error("Epochs, rank, and batch size must be positive")
    try:
        run(args)
    except (csv.Error, KeyError, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

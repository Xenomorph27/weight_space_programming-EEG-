"""Route known Kara One blocks to the fitted phoneme or word decoder.

The CLI replays saved outer-test predictions with the same dispatch used for live
inference. For new EEG, callers supply two calibrated, subject-matched prediction
functions. Each takes a batch and returns integer label IDs local to its task.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
KEYS = ["subject", "task", "repeat", "fold", "trial"]
LABELS = {
    "phoneme": ("/diy/", "/iy/", "/m/", "/n/", "/piy/", "/tiy/", "/uw/"),
    "word": ("gnaw", "knew", "pat", "pot"),
}


def predict_known_block(block, batch, *, phoneme_decoder, word_decoder):
    """Return task-local IDs from just the designated decoder for this block."""
    if block == "phoneme":
        predicted = phoneme_decoder(batch)
    elif block == "word":
        predicted = word_decoder(batch)
    else:
        raise ValueError("Expected a known 'phoneme' or 'word' block.")
    predicted = np.asarray(predicted)
    if predicted.shape != (len(batch),) or predicted.dtype.kind not in "iu":
        raise ValueError("Decoder must return one integer label ID per trial.")
    if np.any((predicted < 0) | (predicted >= len(LABELS[block]))):
        raise ValueError(f"Decoder returned an ID outside the {block} class space.")
    return predicted


def replay(manifest, edits, frozen, cache, protocol, window, edit_subdir):
    unfrozen = pd.read_csv(edits / edit_subdir / "predictions.csv")
    frozen_dir = frozen / protocol / window
    frozen_rows = [pd.read_csv(frozen_dir / f"{s}_{t}.csv")
                   for s in sorted(manifest.subject.unique()) for t in LABELS]
    saved = unfrozen.merge(pd.concat(frozen_rows), on=KEYS, validate="one_to_one",
                           how="outer", indicator=True, suffixes=("", "_frozen"))
    if not saved["_merge"].eq("both").all():
        raise ValueError("The original head predictions cover different trials.")
    saved = saved.drop(columns="_merge")
    expected = manifest.loc[manifest.protocol.eq(protocol) & manifest.role.eq("test"), KEYS]
    joined = expected.merge(saved, on=KEYS, how="outer", validate="one_to_one", indicator=True)
    if not joined["_merge"].eq("both").all():
        raise ValueError("Prediction coverage differs from the shared fold manifest.")
    for subject, rows in joined.groupby("subject"):
        with np.load(cache / f"karaone3_{subject}.npz", allow_pickle=False) as z:
            truth = z["y"][rows.trial] - np.where(rows.task.eq("word"), 7, 0)
        np.testing.assert_array_equal(truth, rows.truth)
        np.testing.assert_array_equal(truth, rows.truth_frozen)
    for task, rows in joined.groupby("task"):
        predictions = predict_known_block(task, rows,
                                          phoneme_decoder=lambda b: b.bias_edit.to_numpy(),
                                          word_decoder=lambda b: b.transfer.to_numpy())
        target = rows.bias_edit if task == "phoneme" else rows.transfer
        np.testing.assert_array_equal(predictions, target)
        joined.loc[rows.index, "routed"] = predictions
    joined["routed"] = joined.routed.astype(int)
    return joined[KEYS + ["truth", "original", "bias_edit", "transfer", "routed"]].assign(
        protocol=protocol, window=window)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edits", required=True, type=Path,
                        help="Directory containing primary, rest, blocked-imagined and blocked-rest.")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    manifest = pd.read_csv(PROJECT / "standard_results/fold_manifest.csv")
    if manifest.subject.nunique() != 14:
        raise ValueError("Expected the complete 14-participant manifest.")
    conditions = [("shuffled", "imagined", "primary"), ("shuffled", "rest", "rest"),
                  ("blocked", "imagined", "blocked-imagined"), ("blocked", "rest", "blocked-rest")]
    data = pd.concat([replay(manifest, args.edits, PROJECT / "frozen_v4_results",
                             PROJECT / "experiment_inputs/inputs/karaone-cache/cache", *condition)
                      for condition in conditions], ignore_index=True)
    variants = ["original", "bias_edit", "transfer", "routed"]
    group = ["protocol", "window", "task", "subject", "repeat"]
    correct = data[variants].eq(data.truth, axis=0).mul(100)
    recalls = pd.concat([data[group+["truth"]], correct], axis=1).groupby(group+["truth"])[variants].mean()
    per_repeat = recalls.groupby(level=group).mean()
    participants = per_repeat.groupby(level=group[:-1]).mean()
    summary = participants.groupby(level=group[:-2]).mean()
    summary["gain_vs_original_points"] = summary.routed-summary.original
    summary["gain_vs_frozen_transfer_points"] = summary.routed-summary.transfer
    args.out.mkdir(exist_ok=True, parents=True)
    data.to_csv(args.out/"predictions.csv", index=False)
    participants.to_csv(args.out/"participants.csv")
    summary.to_csv(args.out/"summary.csv")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()

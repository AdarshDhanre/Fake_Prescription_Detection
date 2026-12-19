"""
Create leak-free, doctor-wise Train / Validation / Test splits from labels.csv.

Uses `GroupShuffleSplit` grouped by doctor (`orig_reg_no` if available, else
`doctor`) so the SAME doctor's prescriptions/stamps never appear across both
train and validation/test sets.

Usage:
    # Full dataset 70 / 15 / 15 split
    python make_splits.py --dataset dataset --out splits

    # Visual-only subset for CNN/forensics ablation (real vs 3 visual fake types)
    python make_splits.py --dataset dataset --out splits_visual ^
        --fake-types pasted_text_edit,missing_stamp_sign,stamp_mismatch
"""
import argparse
import csv
import json
import os
from collections import Counter

from sklearn.model_selection import GroupShuffleSplit


DEFAULT_VISUAL_FAKES = ["pasted_text_edit", "missing_stamp_sign", "stamp_mismatch"]


def _write_csv(path, rows, fieldnames):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _split_stats(rows, group_key):
    labels = Counter(r["label"] for r in rows)
    ftypes = Counter(r["fake_type"] for r in rows)
    doctors = {r[group_key] for r in rows}
    return {
        "n_images": len(rows),
        "n_doctors": len(doctors),
        "labels": dict(sorted(labels.items())),
        "fake_types": dict(sorted(ftypes.items())),
    }


def main():
    ap = argparse.ArgumentParser(description="Create doctor-wise 70/15/15 splits from labels.csv.")
    ap.add_argument("--dataset", default="dataset", help="Dataset directory containing labels.csv.")
    ap.add_argument("--out", default="splits", help="Output directory for train/val/test CSVs.")
    ap.add_argument("--train", type=float, default=0.70, help="Target train fraction.")
    ap.add_argument("--val", type=float, default=0.15, help="Target validation fraction.")
    ap.add_argument("--test", type=float, default=0.15, help="Target test fraction.")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for GroupShuffleSplit.")
    ap.add_argument(
        "--fake-types",
        default="",
        help="Optional comma-separated fake types to keep (always keeps 'real'). Empty = all.",
    )
    ap.add_argument(
        "--visual-only",
        action="store_true",
        help="Shortcut for --fake-types pasted_text_edit,missing_stamp_sign,stamp_mismatch.",
    )
    ap.add_argument(
        "--group-col",
        default="",
        help="Column to group by (default: orig_reg_no if present, else doctor).",
    )
    args = ap.parse_args()

    total_share = args.train + args.val + args.test
    if abs(total_share - 1.0) > 1e-6:
        raise ValueError(f"Split shares must sum to 1.0 (got {total_share:.4f}).")

    labels_path = os.path.join(args.dataset, "labels.csv")
    with open(labels_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    # Drop invalid / missing-target rows defensively.
    valid_rows = [r for r in rows if r.get("file") and r.get("label") in ("real", "fake")]
    dropped = len(rows) - len(valid_rows)
    if dropped:
        print(f"Warning: dropped {dropped} malformed rows missing file/label.")

    allowed_fakes = None
    if args.visual_only:
        allowed_fakes = set(DEFAULT_VISUAL_FAKES)
    elif args.fake_types.strip():
        allowed_fakes = {x.strip() for x in args.fake_types.split(",") if x.strip()}

    if allowed_fakes is not None:
        valid_rows = [
            r for r in valid_rows
            if r["label"] == "real" or r["fake_type"] in allowed_fakes
        ]

    if not valid_rows:
        raise ValueError("No rows left after filtering.")

    if args.group_col:
        group_key = args.group_col
    else:
        group_key = "orig_reg_no" if "orig_reg_no" in fieldnames else "doctor"

    groups = [r[group_key] for r in valid_rows]
    unique_groups = set(groups)
    if len(unique_groups) < 3:
        raise ValueError(f"Need at least 3 distinct doctor groups for 3-way split, got {len(unique_groups)}.")

    # Stage 1: train vs (val + test)
    holdout_share = args.val + args.test
    gss1 = GroupShuffleSplit(n_splits=1, test_size=holdout_share, random_state=args.seed)
    idx_train, idx_hold = next(gss1.split(valid_rows, groups=groups))

    hold_rows = [valid_rows[i] for i in idx_hold]
    hold_groups = [groups[i] for i in idx_hold]

    # Stage 2: val vs test inside holdout
    test_rel = args.test / holdout_share
    gss2 = GroupShuffleSplit(n_splits=1, test_size=test_rel, random_state=args.seed + 1)
    idx_val, idx_test = next(gss2.split(hold_rows, groups=hold_groups))

    train_rows = [valid_rows[i] for i in idx_train]
    val_rows = [hold_rows[i] for i in idx_val]
    test_rows = [hold_rows[i] for i in idx_test]

    # Explicit zero-leakage verification!
    g_train = {r[group_key] for r in train_rows}
    g_val = {r[group_key] for r in val_rows}
    g_test = {r[group_key] for r in test_rows}
    assert not (g_train & g_val), "Leakage detected between train and val!"
    assert not (g_train & g_test), "Leakage detected between train and test!"
    assert not (g_val & g_test), "Leakage detected between val and test!"

    os.makedirs(args.out, exist_ok=True)
    _write_csv(os.path.join(args.out, "train.csv"), train_rows, fieldnames)
    _write_csv(os.path.join(args.out, "val.csv"), val_rows, fieldnames)
    _write_csv(os.path.join(args.out, "test.csv"), test_rows, fieldnames)

    summary = {
        "dataset": args.dataset,
        "group_key": group_key,
        "seed": args.seed,
        "target_shares": {"train": args.train, "val": args.val, "test": args.test},
        "allowed_fake_types": sorted(allowed_fakes) if allowed_fakes is not None else "all",
        "total_images": len(valid_rows),
        "total_doctors": len(unique_groups),
        "zero_doctor_leakage": True,
        "splits": {
            "train": _split_stats(train_rows, group_key),
            "val": _split_stats(val_rows, group_key),
            "test": _split_stats(test_rows, group_key),
        },
    }
    summary_path = os.path.join(args.out, "split_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Group-wise split complete (grouped by '{group_key}', zero leakage verified):")
    for split_name in ("train", "val", "test"):
        st = summary["splits"][split_name]
        pct = 100.0 * st["n_images"] / len(valid_rows)
        print(f"  {split_name:5s}: {st['n_images']:4d} imgs ({pct:5.1f}%) | {st['n_doctors']:3d} doctors | labels={st['labels']}")
        print(f"         fake_types={st['fake_types']}")
    print(f"Saved: {args.out}/train.csv, {args.out}/val.csv, {args.out}/test.csv, {summary_path}")


if __name__ == "__main__":
    main()

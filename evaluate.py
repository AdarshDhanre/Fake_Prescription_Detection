"""
Evaluate the OCR + Visual Checks + Rule Engine pipeline against dataset/labels.csv.

Computes:
  - Binary classification metrics (Accuracy, Precision, Recall, F1, Confusion Matrix)
  - Per fake_type detection rate and triggered rules breakdown
  - OCR & visual field extraction accuracy against labels.csv ground truth
  - Saves predictions.csv, report.json, and confusion_matrix.png (if matplotlib available)

Usage:
    python evaluate.py --dataset dataset --save-dir eval_results
"""
import argparse
import csv
import json
import os
import re
import time
from collections import Counter, defaultdict
from datetime import datetime

from verifier import CSVDoctorRegistry, DrugCatalog, PrescriptionOCR, PrescriptionVerifier
from verifier.registry import normalize_name, normalize_reg_no, similarity_score


def _parse_gt_meds(med_str: str):
    """Parse 'Paracetamol 500mg; Alprazolam 0.5mg' -> {('paracetamol', 500.0), ...}."""
    items = []
    for part in (med_str or "").split(";"):
        part = part.strip()
        if not part:
            continue
        m = re.match(r"^([A-Za-z\-]+)\s+([0-9.]+)\s*([A-Za-z]+)?$", part)
        if m:
            items.append((m.group(1).lower(), float(m.group(2))))
    return items


def _save_confusion_plot(tp, fn, fp, tn, out_path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return False

    cm = np.array([[tn, fp], [fn, tp]])
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred: Real", "Pred: Fake"])
    ax.set_yticklabels(["True: Real", "True: Fake"])
    ax.set_title("Fake Prescription Detection Confusion Matrix")
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            color = "white" if val > cm.max() / 2.0 else "black"
            ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=14, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser(description="Evaluate verifier pipeline against labels.csv.")
    ap.add_argument("--dataset", default="dataset", help="Dataset directory.")
    ap.add_argument("--save-dir", default="eval_results", help="Output directory for reports.")
    ap.add_argument("--limit", type=int, default=0, help="Optional max images per class (0 = all).")
    ap.add_argument("--ref-date", default=None, help="Override reference date (DD/MM/YYYY).")
    ap.add_argument("--tesseract", default=None, help="Explicit path to tesseract executable.")
    ap.add_argument("--risk-threshold", type=int, default=40, help="Risk score threshold for fake.")
    args = ap.parse_args()

    labels_path = os.path.join(args.dataset, "labels.csv")
    reg_path = os.path.join(args.dataset, "mock_registry.csv")
    drug_path = os.path.join(args.dataset, "drugs.csv")
    os.makedirs(args.save_dir, exist_ok=True)

    ref_date = datetime.strptime(args.ref_date, "%d/%m/%Y").date() if args.ref_date else None

    registry = CSVDoctorRegistry(reg_path)
    drugs = DrugCatalog(drug_path)
    ocr = PrescriptionOCR(tesseract_cmd=args.tesseract)
    verifier = PrescriptionVerifier(registry, drugs, ocr=ocr, risk_threshold=args.risk_threshold)

    with open(labels_path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    if args.limit > 0:
        reals = [r for r in rows if r["label"] == "real"][: args.limit]
        fakes = [r for r in rows if r["label"] == "fake"][: args.limit]
        rows = reals + fakes

    tp = fn = fp = tn = 0
    by_type_total = Counter()
    by_type_detected = Counter()
    by_type_rules = defaultdict(Counter)
    fp_rules = Counter()

    # Field extraction counters
    n_total = len(rows)
    reg_ok = date_ok = doc_ok = 0
    stamp_pres_ok = sign_pres_ok = 0
    stamped_total = stamp_reg_ok = stamp_reg_read = 0
    gt_med_total = gt_med_name_ok = gt_med_dose_ok = 0
    has_extra_gt = bool(rows and "stamp_present" in rows[0])

    pred_rows = []
    t0 = time.time()

    for idx, row in enumerate(rows, 1):
        img_path = os.path.join(args.dataset, row["file"])
        report = verifier.verify_image(img_path, reference_date=ref_date)

        true_label = row["label"]
        fake_type = row["fake_type"]
        pred_label = report.verdict

        if true_label == "fake" and pred_label == "fake":
            tp += 1
        elif true_label == "fake" and pred_label == "real":
            fn += 1
        elif true_label == "real" and pred_label == "fake":
            fp += 1
            for rid in report.triggered_rules:
                fp_rules[rid] += 1
        else:
            tn += 1

        if true_label == "fake":
            by_type_total[fake_type] += 1
            if pred_label == "fake":
                by_type_detected[fake_type] += 1
            for rid in report.triggered_rules:
                by_type_rules[fake_type][rid] += 1

        # Field extraction evaluation
        ext = report.extracted
        vis = report.visual
        gt_reg = normalize_reg_no(row.get("reg_no", ""))
        pr_reg = normalize_reg_no(ext.get("reg_no"))
        if gt_reg and pr_reg == gt_reg:
            reg_ok += 1

        if (row.get("date", "").strip()) == (ext.get("date") or "").strip():
            date_ok += 1

        if similarity_score(normalize_name(row.get("doctor", "")), normalize_name(ext.get("doctor_name"))) >= 85.0:
            doc_ok += 1

        gt_meds = _parse_gt_meds(row.get("medicines", ""))
        pr_meds = ext.get("medicines", [])
        pr_by_name = {}
        for pm in pr_meds:
            key = (pm["matched_drug"] or pm["raw_name"]).lower()
            pr_by_name[key] = pm["dose_val"]
        for g_name, g_dose in gt_meds:
            gt_med_total += 1
            if g_name in pr_by_name:
                gt_med_name_ok += 1
                p_dose = pr_by_name[g_name]
                if p_dose is not None and abs(p_dose - g_dose) < 1e-3:
                    gt_med_dose_ok += 1

        if has_extra_gt:
            gt_stamp_pres = bool(int(row["stamp_present"]))
            gt_sign_pres = bool(int(row["sign_present"]))
            if vis["stamp_present"] == gt_stamp_pres:
                stamp_pres_ok += 1
            if vis["sign_present"] == gt_sign_pres:
                sign_pres_ok += 1
            if gt_stamp_pres:
                stamped_total += 1
                if vis["stamp_reg_no"]:
                    stamp_reg_read += 1
                if normalize_reg_no(vis["stamp_reg_no"]) == normalize_reg_no(row.get("stamp_reg_no", "")):
                    stamp_reg_ok += 1

        pred_rows.append({
            "file": row["file"],
            "true_label": true_label,
            "fake_type": fake_type,
            "pred_label": pred_label,
            "correct": int(true_label == pred_label),
            "risk_score": report.risk_score,
            "triggered_rules": ";".join(report.triggered_rules),
            "gt_reg_no": gt_reg,
            "pred_reg_no": pr_reg,
            "gt_date": row.get("date", ""),
            "pred_date": ext.get("date") or "",
            "stamp_present": int(vis["stamp_present"]),
            "stamp_reg_no": vis["stamp_reg_no"] or "",
            "sign_present": int(vis["sign_present"]),
            "tampered_detail": row.get("tampered_detail", ""),
        })

        if idx % 20 == 0 or idx == n_total:
            elapsed = time.time() - t0
            print(f"Processed {idx}/{n_total} images ({elapsed:.1f}s)")

    elapsed = time.time() - t0
    acc = (tp + tn) / n_total if n_total else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

    per_type = {}
    for ft in sorted(by_type_total.keys()):
        tot = by_type_total[ft]
        det = by_type_detected[ft]
        per_type[ft] = {
            "total": tot,
            "detected": det,
            "recall": round(det / tot, 4) if tot else 0.0,
            "top_rules": dict(by_type_rules[ft].most_common(5)),
        }

    field_acc = {
        "reg_no_exact": round(reg_ok / n_total, 4) if n_total else 0.0,
        "date_exact": round(date_ok / n_total, 4) if n_total else 0.0,
        "doctor_name_fuzzy_85": round(doc_ok / n_total, 4) if n_total else 0.0,
        "medicine_name_recall": round(gt_med_name_ok / gt_med_total, 4) if gt_med_total else 0.0,
        "medicine_dose_exact": round(gt_med_dose_ok / gt_med_total, 4) if gt_med_total else 0.0,
    }
    if has_extra_gt:
        field_acc["stamp_presence_acc"] = round(stamp_pres_ok / n_total, 4) if n_total else 0.0
        field_acc["sign_presence_acc"] = round(sign_pres_ok / n_total, 4) if n_total else 0.0
        field_acc["stamp_reg_readable"] = round(stamp_reg_read / stamped_total, 4) if stamped_total else 0.0
        field_acc["stamp_reg_exact"] = round(stamp_reg_ok / stamped_total, 4) if stamped_total else 0.0

    summary = {
        "dataset": args.dataset,
        "n_images": n_total,
        "elapsed_seconds": round(elapsed, 2),
        "avg_ms_per_image": round((elapsed / n_total) * 1000, 1) if n_total else 0.0,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "metrics": {
            "accuracy": round(acc, 4),
            "precision_fake": round(prec, 4),
            "recall_fake": round(rec, 4),
            "f1_fake": round(f1, 4),
        },
        "per_fake_type": per_type,
        "false_positive_rules": dict(fp_rules.most_common()),
        "field_extraction_accuracy": field_acc,
    }

    preds_path = os.path.join(args.save_dir, "predictions.csv")
    if pred_rows:
        with open(preds_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(pred_rows[0].keys()))
            writer.writeheader()
            writer.writerows(pred_rows)

    report_path = os.path.join(args.save_dir, "report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    cm_path = os.path.join(args.save_dir, "confusion_matrix.png")
    plotted = _save_confusion_plot(tp, fn, fp, tn, cm_path)

    print("\n=== Classification Summary ===")
    print(f"Images    : {n_total}  ({elapsed:.1f}s, {summary['avg_ms_per_image']} ms/img)")
    print(f"Accuracy  : {acc:.2%}")
    print(f"Precision : {prec:.2%}  |  Recall : {rec:.2%}  |  F1 : {f1:.2%}")
    print(f"Confusion : TN={tn}  FP={fp}  FN={fn}  TP={tp}")
    if fp_rules:
        print(f"FP Rules  : {dict(fp_rules.most_common())}")

    print("\n=== Per Fake-Type Recall ===")
    for ft, info in per_type.items():
        print(f"  {ft:22s}: {info['detected']:3d}/{info['total']:<3d} ({info['recall']:.1%})  rules={info['top_rules']}")

    print("\n=== Field Extraction Accuracy ===")
    for k, v in field_acc.items():
        print(f"  {k:24s}: {v:.2%}")

    print(f"\nSaved: {preds_path}, {report_path}" + (f", {cm_path}" if plotted else ""))


if __name__ == "__main__":
    main()

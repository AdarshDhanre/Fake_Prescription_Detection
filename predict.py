"""
Verify a single prescription image against mock_registry.csv and drugs.csv.

Usage:
    python predict.py dataset/fake/fake_00000.png
    python predict.py path/to/rx.png --dataset dataset --json
"""
import argparse
import json
from datetime import datetime

from verifier import CSVDoctorRegistry, DrugCatalog, PrescriptionOCR, PrescriptionVerifier


def main():
    ap = argparse.ArgumentParser(description="Verify a single prescription image.")
    ap.add_argument("image", help="Path to prescription image.")
    ap.add_argument("--dataset", default="dataset", help="Folder containing mock_registry.csv and drugs.csv.")
    ap.add_argument("--registry", default=None, help="Override path to registry CSV.")
    ap.add_argument("--drugs", default=None, help="Override path to drugs CSV.")
    ap.add_argument("--ref-date", default=None, help="Reference date (DD/MM/YYYY) for future-date check.")
    ap.add_argument("--tesseract", default=None, help="Explicit path to tesseract executable.")
    ap.add_argument("--json", action="store_true", help="Output full JSON report.")
    args = ap.parse_args()

    reg_path = args.registry or f"{args.dataset}/mock_registry.csv"
    drug_path = args.drugs or f"{args.dataset}/drugs.csv"
    ref_date = datetime.strptime(args.ref_date, "%d/%m/%Y").date() if args.ref_date else None

    registry = CSVDoctorRegistry(reg_path)
    drugs = DrugCatalog(drug_path)
    ocr = PrescriptionOCR(tesseract_cmd=args.tesseract)
    verifier = PrescriptionVerifier(registry, drugs, ocr=ocr)

    report = verifier.verify_image(args.image, reference_date=ref_date)

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
        return

    print(f"Image   : {report.image_path}")
    print(f"Verdict : {report.verdict.upper()}  (risk_score={report.risk_score}/100)")
    print(f"Doctor  : {report.extracted['doctor_name']} | Reg: {report.extracted['reg_no']}")
    print(f"Date    : {report.extracted['date']} | OCR conf: {report.extracted['mean_ocr_conf']}%")
    print(f"Stamp   : present={report.visual['stamp_present']} | stamp_reg={report.visual['stamp_reg_no']}")
    print(f"Sign    : present={report.visual['sign_present']} (ink_px={report.visual['sign_ink_pixels']})")
    print("Meds    :")
    for m in report.extracted["medicines"]:
        tag = m["matched_drug"] or f"UNKNOWN({m['raw_name']})"
        print(f"  - [{m['marker'] or '?'}] {tag} {m['dose_val']}{m['unit']}")
    print("Rules   :")
    for r in report.rules:
        status = "PASS" if r.passed else f"FAIL ({r.severity.upper()})"
        print(f"  [{status}] {r.rule_id}: {r.message}")


if __name__ == "__main__":
    main()

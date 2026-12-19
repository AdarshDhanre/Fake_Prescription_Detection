"""
Rule-based verification engine combining OCR extraction, mock registry/drug
lookups, and visual/forensic checks into an explainable verdict.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any, Dict, List, Optional

import cv2

from .ocr_extractor import OCRResult, PrescriptionOCR
from .registry import CSVDoctorRegistry, DrugCatalog, normalize_name, normalize_reg_no, similarity_score
from .visual_checks import VisualCheckResult, analyze_visuals


@dataclass
class RuleResult:
    rule_id: str
    passed: bool
    severity: str  # "critical" | "high" | "medium" | "info"
    weight: int
    message: str
    evidence: str = ""


@dataclass
class VerificationReport:
    image_path: str
    verdict: str  # "real" | "fake"
    risk_score: int  # 0..100
    triggered_rules: List[str]
    rules: List[RuleResult]
    extracted: Dict[str, Any] = field(default_factory=dict)
    visual: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "image_path": self.image_path,
            "verdict": self.verdict,
            "risk_score": self.risk_score,
            "triggered_rules": self.triggered_rules,
            "rules": [asdict(r) for r in self.rules],
            "extracted": self.extracted,
            "visual": self.visual,
        }


class PrescriptionVerifier:
    """End-to-end offline fake prescription detector."""

    def __init__(
        self,
        registry: CSVDoctorRegistry,
        drug_catalog: DrugCatalog,
        ocr: Optional[PrescriptionOCR] = None,
        risk_threshold: int = 40,
        max_stale_days: int = 180,
    ):
        self.registry = registry
        self.drug_catalog = drug_catalog
        self.ocr = ocr or PrescriptionOCR()
        self.risk_threshold = risk_threshold
        self.max_stale_days = max_stale_days

    def evaluate_rules(
        self,
        ocr_res: OCRResult,
        vis_res: VisualCheckResult,
        reference_date: Optional[date] = None,
    ) -> List[RuleResult]:
        ref_date = reference_date or date.today()
        rules: List[RuleResult] = []

        # R1: Doctor registration lookup
        doc_rec = self.registry.get_by_reg_no(ocr_res.reg_no)
        if not ocr_res.reg_no:
            rules.append(RuleResult(
                rule_id="R1_UNREGISTERED_DOCTOR",
                passed=False,
                severity="critical",
                weight=60,
                message="Doctor registration number missing or unreadable.",
                evidence="reg_no=None",
            ))
        elif doc_rec is None:
            rules.append(RuleResult(
                rule_id="R1_UNREGISTERED_DOCTOR",
                passed=False,
                severity="critical",
                weight=70,
                message=f"Registration number '{ocr_res.reg_no}' not found in registry.",
                evidence=f"reg_no={ocr_res.reg_no}",
            ))
        else:
            rules.append(RuleResult(
                rule_id="R1_UNREGISTERED_DOCTOR",
                passed=True,
                severity="info",
                weight=0,
                message=f"Registration '{doc_rec.reg_no}' verified ({doc_rec.doctor_name}).",
                evidence=f"reg_no={doc_rec.reg_no}",
            ))

        # R2: Doctor name consistency with registry
        if doc_rec is not None and ocr_res.doctor_name:
            name_sim = similarity_score(
                normalize_name(ocr_res.doctor_name),
                normalize_name(doc_rec.doctor_name),
            )
            if name_sim < 72.0:
                rules.append(RuleResult(
                    rule_id="R2_DOCTOR_NAME_MISMATCH",
                    passed=False,
                    severity="high",
                    weight=45,
                    message=f"Doctor name '{ocr_res.doctor_name}' does not match registry '{doc_rec.doctor_name}'.",
                    evidence=f"similarity={name_sim:.1f}",
                ))
            else:
                rules.append(RuleResult(
                    rule_id="R2_DOCTOR_NAME_MISMATCH",
                    passed=True,
                    severity="info",
                    weight=0,
                    message=f"Doctor name matches registry (sim={name_sim:.1f}%).",
                    evidence=f"similarity={name_sim:.1f}",
                ))

        # R3: Future / missing date check
        if ocr_res.rx_date is None:
            rules.append(RuleResult(
                rule_id="R3_FUTURE_DATE",
                passed=False,
                severity="medium",
                weight=25,
                message="Prescription date missing or unparseable.",
                evidence=f"raw_date={ocr_res.rx_date_str}",
            ))
        elif ocr_res.rx_date > ref_date:
            delta_days = (ocr_res.rx_date - ref_date).days
            rules.append(RuleResult(
                rule_id="R3_FUTURE_DATE",
                passed=False,
                severity="critical",
                weight=65,
                message=f"Prescription date {ocr_res.rx_date_str} is {delta_days} days in the future.",
                evidence=f"date={ocr_res.rx_date_str}, ref={ref_date.strftime('%d/%m/%Y')}",
            ))
        else:
            rules.append(RuleResult(
                rule_id="R3_FUTURE_DATE",
                passed=True,
                severity="info",
                weight=0,
                message=f"Prescription date {ocr_res.rx_date_str} is valid.",
                evidence=f"date={ocr_res.rx_date_str}",
            ))
            age_days = (ref_date - ocr_res.rx_date).days
            if age_days > self.max_stale_days:
                rules.append(RuleResult(
                    rule_id="R4_STALE_DATE",
                    passed=False,
                    severity="medium",
                    weight=20,
                    message=f"Prescription is {age_days} days old (> {self.max_stale_days} days).",
                    evidence=f"age_days={age_days}",
                ))

        # R5 & R6: Medicine catalog & dose range check
        overdose_hits = []
        unknown_hits = []
        for med in ocr_res.medicines:
            if med.matched_drug:
                drug_rec, _ = self.drug_catalog.lookup(med.matched_drug)
                if drug_rec and med.dose_val is not None:
                    if med.dose_val > drug_rec.max_dose * 1.20:
                        overdose_hits.append(
                            f"{drug_rec.name} {med.dose_val:g}{med.unit} (max {drug_rec.max_dose:g}{drug_rec.unit})"
                        )
            else:
                unknown_hits.append(f"{med.raw_name} ({med.raw_line})")

        if overdose_hits:
            rules.append(RuleResult(
                rule_id="R5_DOSE_OUT_OF_RANGE",
                passed=False,
                severity="critical",
                weight=65,
                message="Dose exceeds safe reference range: " + "; ".join(overdose_hits),
                evidence="; ".join(overdose_hits),
            ))
        else:
            rules.append(RuleResult(
                rule_id="R5_DOSE_OUT_OF_RANGE",
                passed=True,
                severity="info",
                weight=0,
                message="All recognized medicine doses are within safe range.",
                evidence=f"count={len(ocr_res.medicines)}",
            ))

        if unknown_hits:
            rules.append(RuleResult(
                rule_id="R6_UNKNOWN_MEDICINE",
                passed=False,
                severity="high",
                weight=45,
                message="Unverified/unknown medicine not found in drug catalog: " + "; ".join(unknown_hits),
                evidence="; ".join(unknown_hits),
            ))

        # R7: Stamp presence
        if not vis_res.stamp_present:
            rules.append(RuleResult(
                rule_id="R7_MISSING_STAMP",
                passed=False,
                severity="critical",
                weight=60,
                message="Doctor stamp not detected.",
                evidence=f"blue_pixels={vis_res.stamp_blue_pixels}",
            ))
        else:
            rules.append(RuleResult(
                rule_id="R7_MISSING_STAMP",
                passed=True,
                severity="info",
                weight=0,
                message="Blue circular stamp detected.",
                evidence=f"blue_pixels={vis_res.stamp_blue_pixels}",
            ))

        # R8: Signature presence
        if not vis_res.sign_present:
            rules.append(RuleResult(
                rule_id="R8_MISSING_SIGNATURE",
                passed=False,
                severity="critical",
                weight=55,
                message="Doctor signature stroke not detected.",
                evidence=f"ink_pixels={vis_res.sign_ink_pixels}",
            ))
        else:
            rules.append(RuleResult(
                rule_id="R8_MISSING_SIGNATURE",
                passed=True,
                severity="info",
                weight=0,
                message="Doctor signature stroke detected.",
                evidence=f"ink_pixels={vis_res.sign_ink_pixels}",
            ))

        # R9: Stamp vs header consistency
        if vis_res.stamp_present:
            header_reg = normalize_reg_no(ocr_res.reg_no)
            stamp_reg = normalize_reg_no(vis_res.stamp_reg_no)
            mismatch_msgs = []
            reg_exact_match = bool(stamp_reg and header_reg and stamp_reg == header_reg)

            name_sim = None
            name_clean = False
            if vis_res.stamp_doctor_name and ocr_res.doctor_name:
                # Stamp truncates long names at 20 chars; compare against truncated header name too.
                hdr_norm = normalize_name(ocr_res.doctor_name)
                hdr_trunc = normalize_name(ocr_res.doctor_name[:20])
                st_norm = normalize_name(vis_res.stamp_doctor_name)
                name_sim = max(
                    similarity_score(st_norm, hdr_norm),
                    similarity_score(st_norm, hdr_trunc),
                )
                raw_body = vis_res.stamp_doctor_name.replace("Dr.", "").strip()
                # Treat all-lowercase garbled strings (e.g. 'smnanis') as noisy OCR rather than a clean name.
                name_clean = len(st_norm) >= 5 and any(ch.isupper() for ch in raw_body)

            if stamp_reg and header_reg and not reg_exact_match:
                stamp_is_other_doc = self.registry.get_by_reg_no(stamp_reg) is not None
                diff_chars = (
                    sum(a != b for a, b in zip(stamp_reg, header_reg))
                    if len(stamp_reg) == len(header_reg)
                    else 99
                )
                name_strongly_matches = (name_sim is not None and name_sim >= 85.0)
                if stamp_is_other_doc or (diff_chars >= 2 and not name_strongly_matches):
                    mismatch_msgs.append(f"stamp reg '{stamp_reg}' != header reg '{header_reg}'")

            if name_clean and name_sim is not None and name_sim < 65.0:
                if not reg_exact_match or name_sim < 35.0:
                    mismatch_msgs.append(
                        f"stamp doctor '{vis_res.stamp_doctor_name}' != header '{ocr_res.doctor_name}' (sim={name_sim:.0f}%)"
                    )

            if mismatch_msgs:
                rules.append(RuleResult(
                    rule_id="R9_STAMP_MISMATCH",
                    passed=False,
                    severity="critical",
                    weight=70,
                    message="Stamp does not match header doctor: " + "; ".join(mismatch_msgs),
                    evidence="; ".join(mismatch_msgs),
                ))
            else:
                rules.append(RuleResult(
                    rule_id="R9_STAMP_MISMATCH",
                    passed=True,
                    severity="info",
                    weight=0,
                    message=(
                        f"Stamp consistent with header (stamp_reg={stamp_reg or 'unreadable'})."
                    ),
                    evidence=f"stamp_reg={stamp_reg}, header_reg={header_reg}",
                ))

        # R10: Pasted-text / line-tampering cues
        tamper_evidence = (
            vis_res.suspicious_markers
            + vis_res.font_anomaly_lines
            + vis_res.patch_seam_lines
        )
        if tamper_evidence:
            sev = "critical" if (vis_res.suspicious_markers or vis_res.patch_seam_lines) else "high"
            wt = 55 if sev == "critical" else 40
            rules.append(RuleResult(
                rule_id="R10_TAMPERED_LINE_ANOMALY",
                passed=False,
                severity=sev,
                weight=wt,
                message="Possible pasted/edited medicine line: " + "; ".join(tamper_evidence),
                evidence="; ".join(tamper_evidence),
            ))
        else:
            rules.append(RuleResult(
                rule_id="R10_TAMPERED_LINE_ANOMALY",
                passed=True,
                severity="info",
                weight=0,
                message="No line-numbering, typography, or background-seam anomalies found.",
                evidence=f"font_z={vis_res.font_anomaly_score:.2f}",
            ))

        return rules

    def verify_image(
        self,
        image_path: str,
        reference_date: Optional[date] = None,
    ) -> VerificationReport:
        img_bgr = cv2.imread(image_path)
        if img_bgr is None:
            raise ValueError(f"Could not read image: {image_path}")

        ocr_res, deskewed_bgr = self.ocr.extract(img_bgr, drug_catalog=self.drug_catalog)
        vis_res = analyze_visuals(deskewed_bgr, ocr_res.medicines, run_stamp_ocr=True)
        rules = self.evaluate_rules(ocr_res, vis_res, reference_date=reference_date)

        failed = [r for r in rules if not r.passed]
        risk_score = min(100, sum(r.weight for r in failed))
        has_critical = any(r.severity == "critical" for r in failed)
        verdict = "fake" if (has_critical or risk_score >= self.risk_threshold) else "real"

        return VerificationReport(
            image_path=image_path,
            verdict=verdict,
            risk_score=risk_score,
            triggered_rules=[r.rule_id for r in failed],
            rules=rules,
            extracted={
                "doctor_name": ocr_res.doctor_name,
                "reg_no": ocr_res.reg_no,
                "date": ocr_res.rx_date_str,
                "patient": ocr_res.patient,
                "age_sex": ocr_res.age_sex,
                "skew_angle": round(ocr_res.skew_angle, 2),
                "mean_ocr_conf": round(ocr_res.mean_confidence, 1),
                "medicines": [
                    {
                        "marker": m.marker,
                        "raw_name": m.raw_name,
                        "matched_drug": m.matched_drug,
                        "match_score": round(m.match_score, 1),
                        "dose_val": m.dose_val,
                        "unit": m.unit,
                        "raw_line": m.raw_line,
                    }
                    for m in ocr_res.medicines
                ],
            },
            visual={
                "stamp_present": vis_res.stamp_present,
                "stamp_blue_pixels": vis_res.stamp_blue_pixels,
                "stamp_reg_no": vis_res.stamp_reg_no,
                "stamp_doctor_name": vis_res.stamp_doctor_name,
                "stamp_ocr_angle": vis_res.stamp_ocr_angle,
                "sign_present": vis_res.sign_present,
                "sign_ink_pixels": vis_res.sign_ink_pixels,
                "font_anomaly_score": round(vis_res.font_anomaly_score, 2),
            },
        )

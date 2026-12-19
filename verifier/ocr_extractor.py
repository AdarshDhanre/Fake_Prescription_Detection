"""
OCR + Structured Field Extraction (Tesseract + OpenCV).

Features:
- Cross-platform Tesseract binary auto-discovery (handles nested Windows install
  folders such as `C:\\Program Files\\Tesseract-OCR\\tesseract.exe\\tesseract.exe`).
- Fast projection-profile deskewing for slight phone/scanner tilt.
- Word-level OCR (`image_to_data`) grouped into horizontal lines so two-column
  headers and medicine rows retain their exact bounding boxes.
- Tolerant regex/normalization extraction for doctor_name, reg_no, date,
  patient, age/sex, and medicines (marker, form, name, dose, unit, bbox).
"""
from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pytesseract
from pytesseract import Output

from .registry import DrugCatalog, normalize_reg_no


def discover_tesseract(explicit_cmd: Optional[str] = None) -> str:
    """Locate a working tesseract executable or raise FileNotFoundError."""
    candidates: List[str] = []
    if explicit_cmd:
        candidates.append(explicit_cmd)
    env_cmd = os.environ.get("TESSERACT_CMD")
    if env_cmd:
        candidates.append(env_cmd)
    which_cmd = shutil.which("tesseract")
    if which_cmd:
        candidates.append(which_cmd)

    local_app = os.environ.get("LOCALAPPDATA", "")
    candidates.extend([
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files\Tesseract-OCR\tesseract.exe\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe\tesseract.exe",
        os.path.join(local_app, "Programs", "Tesseract-OCR", "tesseract.exe") if local_app else "",
        "/usr/bin/tesseract",
        "/usr/local/bin/tesseract",
        "/opt/homebrew/bin/tesseract",
    ])

    for path in candidates:
        if path and os.path.isfile(path):
            return path
    raise FileNotFoundError(
        "Tesseract executable not found. Install Tesseract OCR or set TESSERACT_CMD."
    )


def deskew_image(img_bgr: np.ndarray, max_angle: float = 3.0) -> Tuple[np.ndarray, float]:
    """Estimate and correct small page skew using horizontal projection variance."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    scale = min(1.0, 480.0 / float(w))
    small = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    # Only use upper/middle content where text dominates (avoid stamp ring).
    binary = (small < 185).astype(np.uint8)
    sh, sw = binary.shape
    center = (sw / 2.0, sh / 2.0)

    def _score(angle: float) -> float:
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rot = cv2.warpAffine(binary, M, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0)
        proj = rot.sum(axis=1).astype(np.float64)
        return float(np.var(proj))

    coarse_angles = np.arange(-max_angle, max_angle + 0.01, 0.5)
    best_angle = max(coarse_angles, key=_score)
    fine_angles = np.arange(best_angle - 0.5, best_angle + 0.51, 0.1)
    best_angle = float(max(fine_angles, key=_score))

    if abs(best_angle) < 0.08:
        return img_bgr.copy(), 0.0

    # Fill borders with estimated paper color (median of image corners).
    corner_pixels = np.concatenate([
        img_bgr[:10, :10].reshape(-1, 3),
        img_bgr[:10, -10:].reshape(-1, 3),
        img_bgr[-10:, :10].reshape(-1, 3),
        img_bgr[-10:, -10:].reshape(-1, 3),
    ], axis=0)
    bg = tuple(int(v) for v in np.median(corner_pixels, axis=0))
    M_full = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), best_angle, 1.0)
    deskewed = cv2.warpAffine(img_bgr, M_full, (w, h), flags=cv2.INTER_CUBIC, borderValue=bg)
    return deskewed, best_angle


def _fix_digit_ocr(token: str) -> str:
    return (
        token.replace("O", "0")
        .replace("o", "0")
        .replace("Q", "0")
        .replace("I", "1")
        .replace("i", "1")
        .replace("l", "1")
        .replace("|", "1")
        .replace("S", "5")
        .replace("B", "8")
        .replace("Z", "2")
    )


@dataclass
class MedicineExtraction:
    raw_line: str
    marker: Optional[str]
    form: Optional[str]
    raw_name: str
    matched_drug: Optional[str]
    match_score: float
    dose_val: Optional[float]
    unit: Optional[str]
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) in deskewed image coords


@dataclass
class OCRResult:
    raw_text: str
    lines: List[Dict[str, Any]]
    skew_angle: float
    doctor_name: Optional[str]
    reg_no: Optional[str]
    rx_date_str: Optional[str]
    rx_date: Optional[date]
    patient: Optional[str]
    age_sex: Optional[str]
    medicines: List[MedicineExtraction] = field(default_factory=list)
    mean_confidence: float = 0.0


def _group_words_into_lines(data: Dict[str, List[Any]], scale: float) -> Tuple[List[Dict[str, Any]], float]:
    words = []
    confs = []
    n = len(data["text"])
    for i in range(n):
        txt = str(data["text"][i]).strip()
        if not txt:
            continue
        try:
            conf = float(data["conf"][i])
        except (ValueError, TypeError):
            conf = -1.0
        if conf < 0:
            continue
        x = int(round(data["left"][i] / scale))
        y = int(round(data["top"][i] / scale))
        w = int(round(data["width"][i] / scale))
        h = int(round(data["height"][i] / scale))
        words.append({
            "text": txt,
            "conf": conf,
            "x1": x,
            "y1": y,
            "x2": x + w,
            "y2": y + h,
            "yc": y + h / 2.0,
            "h": h,
        })
        confs.append(conf)

    if not words:
        return [], 0.0

    # Cluster words sharing the same vertical baseline.
    words.sort(key=lambda item: (item["yc"], item["x1"]))
    lines_words: List[List[Dict[str, Any]]] = []
    for word in words:
        placed = False
        for line in reversed(lines_words[-4:]):
            avg_yc = sum(w["yc"] for w in line) / len(line)
            avg_h = sum(w["h"] for w in line) / len(line)
            tol = max(10.0, avg_h * 0.55)
            if abs(word["yc"] - avg_yc) <= tol:
                line.append(word)
                placed = True
                break
        if not placed:
            lines_words.append([word])

    grouped: List[Dict[str, Any]] = []
    for lw in lines_words:
        lw.sort(key=lambda item: item["x1"])
        text = " ".join(w["text"] for w in lw)
        x1 = min(w["x1"] for w in lw)
        y1 = min(w["y1"] for w in lw)
        x2 = max(w["x2"] for w in lw)
        y2 = max(w["y2"] for w in lw)
        grouped.append({
            "text": text,
            "words": lw,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "yc": (y1 + y2) / 2.0,
        })
    grouped.sort(key=lambda ln: ln["yc"])
    mean_conf = float(np.mean(confs)) if confs else 0.0
    return grouped, mean_conf


def _parse_date_str(raw: str) -> Optional[date]:
    cleaned = re.sub(r"[^0-9/\-\.]", "", raw)
    parts = re.split(r"[/\-\.]", cleaned)
    if len(parts) != 3:
        return None
    try:
        day, month, year = int(parts[0]), int(parts[1]), int(parts[2])
        if year < 100:
            year += 2000
        return datetime(year, month, day).date()
    except ValueError:
        return None


_REG_PATTERNS = [
    re.compile(r"Reg\.?\s*(?:No\.?|Number)?\s*[:;\-]?\s*([A-Za-z]{2,6})[\s\-–—_]+([0-9OoQiIl|SBZ]{4,6})", re.I),
    re.compile(r"Reg\.?\s*(?:No\.?|Number)?\s*[:;\-]?\s*([A-Za-z]{2,6})([0-9OoQiIl|SBZ]{5,6})", re.I),
]
_GENERIC_REG = re.compile(r"\b([A-Z]{2,5})\s*[\-–—]\s*([0-9OoQiIl|]{5})\b")
_DATE_LABELED = re.compile(r"Date\s*[:;\-]?\s*(\d{1,2}\s*[/\-\.]\s*\d{1,2}\s*[/\-\.]\s*\d{2,4})", re.I)
_DATE_GENERIC = re.compile(r"\b(\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{4})\b")
_MED_LINE_RE = re.compile(
    r"^\s*(?:([0-9]{1,2}|[Xx])[.\):]\s*)?"
    r"(?:(Tab|Cap|Syr|Inj|Susp|Drop|Oint|Gel)[.,]?\s+)?"
    r"([A-Za-z][A-Za-z\-]{2,})[!.,;:|]?"
    r"\s+([0-9OoIl.]+)\s*(mg|mcg|g|ml|iu|mq|m9|rnq)?\b",
    re.I,
)
_FORM_WORDS = {"tab", "cap", "syr", "inj", "susp", "drop", "oint", "gel"}
_FREQ_LINE_RE = re.compile(r"\b[01]\s*-\s*[01]\s*-\s*[01]\b|\bdays?\b", re.I)


def extract_fields(
    lines: List[Dict[str, Any]],
    img_shape: Tuple[int, int],
    drug_catalog: Optional[DrugCatalog] = None,
) -> Tuple[Optional[str], Optional[str], Optional[str], Optional[date], Optional[str], Optional[str], List[MedicineExtraction]]:
    h, w = img_shape
    doctor_name: Optional[str] = None
    reg_no: Optional[str] = None
    rx_date_str: Optional[str] = None
    rx_date: Optional[date] = None
    patient: Optional[str] = None
    age_sex: Optional[str] = None
    medicines: List[MedicineExtraction] = []

    # 1. Header fields (top 28% of page)
    header_lines = [ln for ln in lines if ln["yc"] < h * 0.28]
    for ln in header_lines:
        txt = ln["text"]

        # Split two-column header text on the left side for doctor name.
        left_words = [wd["text"] for wd in ln["words"] if wd["x1"] < w * 0.56]
        left_txt = " ".join(left_words).strip()

        if doctor_name is None:
            m_dr = re.match(r"^(?:Dr|Or|0r)[.,]?\s+([A-Za-z][A-Za-z.\s]{2,40})", left_txt)
            if m_dr:
                candidate = "Dr. " + re.sub(r"\s+", " ", m_dr.group(1)).strip(" ,.;:-")
                doctor_name = candidate

        if reg_no is None:
            for pat in _REG_PATTERNS:
                m_reg = pat.search(txt)
                if m_reg:
                    council = m_reg.group(1).upper()
                    digits = _fix_digit_ocr(m_reg.group(2))
                    if digits.isdigit():
                        reg_no = normalize_reg_no(f"{council}-{digits}")
                        break

        if rx_date is None:
            m_dt = _DATE_LABELED.search(txt)
            if m_dt:
                raw_dt = re.sub(r"\s+", "", m_dt.group(1))
                parsed = _parse_date_str(raw_dt)
                if parsed:
                    rx_date = parsed
                    rx_date_str = parsed.strftime("%d/%m/%Y")

        if patient is None:
            m_pat = re.search(r"Patient\s*[:;\-]?\s*([A-Za-z.\s]+?)(?=\s+Date\b|$)", txt, re.I)
            if m_pat:
                patient = m_pat.group(1).strip(" ,.;:-")

        if age_sex is None:
            m_age = re.search(r"Age\s*/?\s*Sex\s*[:;\-]?\s*(\d{1,3}\s*/\s*[MF])", txt, re.I)
            if m_age:
                age_sex = re.sub(r"\s+", "", m_age.group(1)).upper()

    # Fallbacks for reg_no and date in top 30%
    if reg_no is None:
        for ln in header_lines:
            m_gen = _GENERIC_REG.search(ln["text"])
            if m_gen:
                digits = _fix_digit_ocr(m_gen.group(2))
                if digits.isdigit():
                    reg_no = normalize_reg_no(f"{m_gen.group(1)}-{digits}")
                    break

    if rx_date is None:
        for ln in header_lines:
            m_dt = _DATE_GENERIC.search(ln["text"])
            if m_dt:
                parsed = _parse_date_str(m_dt.group(1))
                if parsed:
                    rx_date = parsed
                    rx_date_str = parsed.strftime("%d/%m/%Y")
                    break

    # 2. Medicines block (between Rx header and bottom stamp area)
    rx_y = h * 0.22
    for ln in lines:
        if ln["yc"] < h * 0.40 and re.match(r"^\s*R[xX]\b", ln["text"]):
            rx_y = ln["y2"]
            break

    body_lines = [ln for ln in lines if rx_y - 5 <= ln["yc"] <= h * 0.78]
    for ln in body_lines:
        txt = ln["text"].strip()
        if not txt or _FREQ_LINE_RE.search(txt):
            continue
        if re.match(r"^(?:Patient|Age|Date|Reg|Ph|Signature|Rx)\b", txt, re.I):
            continue

        # Isolate medicine words (ignore stray noise far right past x > 0.75*W)
        med_words = [wd for wd in ln["words"] if wd["x1"] < w * 0.80]
        if not med_words:
            continue
        clean_txt = " ".join(wd["text"] for wd in med_words)
        m = _MED_LINE_RE.match(clean_txt)
        if not m:
            continue

        marker, form, raw_name, raw_dose, raw_unit = m.groups()
        # Reject dosage-form words mistakenly captured when OCR dropped the drug name.
        if raw_name.lower() in _FORM_WORDS:
            continue
        unit_norm = None
        if raw_unit:
            u = raw_unit.lower()
            unit_norm = "mg" if u in ("mg", "mq", "m9", "rnq") else u

        # Avoid turning trailing OCR artifact '0omg' into '00mg' (e.g. '1000omg' -> '1000mg').
        dose_fixed = re.sub(r"(0)[oO]+$", r"\1", raw_dose)
        dose_str = _fix_digit_ocr(dose_fixed)
        try:
            dose_val = float(dose_str)
        except ValueError:
            dose_val = None

        matched_drug = None
        match_score = 0.0
        if drug_catalog is not None:
            rec, match_score = drug_catalog.lookup(raw_name)
            if rec:
                matched_drug = rec.name

        if not (marker or form or unit_norm or matched_drug):
            continue
        if dose_val is None and not matched_drug:
            continue

        bbox = (
            min(wd["x1"] for wd in med_words),
            min(wd["y1"] for wd in med_words),
            max(wd["x2"] for wd in med_words),
            max(wd["y2"] for wd in med_words),
        )
        medicines.append(MedicineExtraction(
            raw_line=clean_txt,
            marker=marker.upper() if marker else None,
            form=form.title() if form else None,
            raw_name=raw_name,
            matched_drug=matched_drug,
            match_score=match_score,
            dose_val=dose_val,
            unit=unit_norm or "mg",
            bbox=bbox,
        ))

    return doctor_name, reg_no, rx_date_str, rx_date, patient, age_sex, medicines


class PrescriptionOCR:
    """Runs preprocessing, deskewing, Tesseract OCR, and field extraction."""

    def __init__(self, tesseract_cmd: Optional[str] = None, psm: int = 6):
        self.tesseract_cmd = discover_tesseract(tesseract_cmd)
        pytesseract.pytesseract.tesseract_cmd = self.tesseract_cmd
        self.psm = psm

    def _preprocess_for_ocr(self, img_bgr: np.ndarray, scale: float = 2.0) -> np.ndarray:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        if scale != 1.0:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        # Gentle contrast normalization preserves crisp small text & numerals (e.g. Georgia 0/1).
        clahe = cv2.createCLAHE(clipLimit=1.4, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        return enhanced

    def extract(
        self,
        img_bgr: np.ndarray,
        drug_catalog: Optional[DrugCatalog] = None,
        deskewed: Optional[Tuple[np.ndarray, float]] = None,
    ) -> Tuple[OCRResult, np.ndarray]:
        if deskewed is None:
            deskewed_bgr, angle = deskew_image(img_bgr)
        else:
            deskewed_bgr, angle = deskewed

        scale = 2.0
        pre = self._preprocess_for_ocr(deskewed_bgr, scale=scale)
        config = f"--oem 3 --psm {self.psm}"
        data = pytesseract.image_to_data(pre, output_type=Output.DICT, config=config)
        lines, mean_conf = _group_words_into_lines(data, scale=scale)
        raw_text = "\n".join(ln["text"] for ln in lines)

        doctor_name, reg_no, rx_date_str, rx_date, patient, age_sex, medicines = extract_fields(
            lines, deskewed_bgr.shape[:2], drug_catalog=drug_catalog
        )

        # Focused header-crop fallback if reg_no wasn't read from full-page OCR.
        if reg_no is None:
            hh, hw = deskewed_bgr.shape[:2]
            hdr_crop = cv2.cvtColor(deskewed_bgr[0:int(hh * 0.16), 0:int(hw * 0.56)], cv2.COLOR_BGR2GRAY)
            hdr_up = cv2.resize(hdr_crop, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
            hdr_txt = pytesseract.image_to_string(hdr_up, config="--oem 3 --psm 6")
            for pat in _REG_PATTERNS:
                m_reg = pat.search(hdr_txt)
                if m_reg:
                    council = m_reg.group(1).upper()
                    digits = _fix_digit_ocr(m_reg.group(2))
                    if digits.isdigit():
                        reg_no = normalize_reg_no(f"{council}-{digits}")
                        break
            if reg_no is None:
                m_gen = _GENERIC_REG.search(hdr_txt)
                if m_gen:
                    digits = _fix_digit_ocr(m_gen.group(2))
                    if digits.isdigit():
                        reg_no = normalize_reg_no(f"{m_gen.group(1)}-{digits}")

        result = OCRResult(
            raw_text=raw_text,
            lines=lines,
            skew_angle=angle,
            doctor_name=doctor_name,
            reg_no=reg_no,
            rx_date_str=rx_date_str,
            rx_date=rx_date,
            patient=patient,
            age_sex=age_sex,
            medicines=medicines,
            mean_confidence=mean_conf,
        )
        return result, deskewed_bgr

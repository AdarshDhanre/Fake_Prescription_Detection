"""
Visual and document-forensics checks on deskewed prescription images:
  1. Blue circular stamp detection (HSV + compactness, layout-general in lower half).
  2. Stamp OCR (blue-ink isolation, outer-ring removal, multi-angle rotation search).
  3. Signature stroke detection (bottom-right non-stamp ink span & vertical zigzag).
  4. Medicine-row tampering cues (marker sequence anomaly, cross-row stroke/font
     inconsistency, and local rectangular background-seam mismatch).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np
import pytesseract

from .ocr_extractor import MedicineExtraction, _fix_digit_ocr
from .registry import normalize_name, normalize_reg_no


@dataclass
class VisualCheckResult:
    stamp_present: bool
    stamp_bbox: Optional[Tuple[int, int, int, int]]
    stamp_blue_pixels: int
    stamp_reg_no: Optional[str]
    stamp_doctor_name: Optional[str]
    stamp_ocr_text: str
    stamp_ocr_angle: Optional[float]
    sign_present: bool
    sign_ink_pixels: int
    sign_bbox: Optional[Tuple[int, int, int, int]]
    suspicious_markers: List[str] = field(default_factory=list)
    font_anomaly_lines: List[str] = field(default_factory=list)
    patch_seam_lines: List[str] = field(default_factory=list)
    font_anomaly_score: float = 0.0


def _blue_ink_mask(img_bgr: np.ndarray) -> np.ndarray:
    """Return binary mask of medium/bright blue ink (separates stamp from black text)."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    # Blue hue roughly 95..135 in OpenCV (0..180 scale), moderate saturation & brightness.
    mask_hsv = cv2.inRange(hsv, np.array([92, 55, 85]), np.array([138, 255, 255]))
    b = img_bgr[:, :, 0].astype(np.int16)
    g = img_bgr[:, :, 1].astype(np.int16)
    r = img_bgr[:, :, 2].astype(np.int16)
    # Blue must clearly dominate red & green to exclude gray/black noise or shadows.
    blue_dom = ((b - r) >= 35) & ((b - g) >= 20)
    return (mask_hsv > 0) & blue_dom


def detect_stamp(img_bgr: np.ndarray) -> Tuple[bool, Optional[Tuple[int, int, int, int]], int]:
    """Locate a blue circular doctor stamp in the lower half of the prescription."""
    h, w = img_bgr.shape[:2]
    y_start = int(h * 0.50)
    roi = img_bgr[y_start:, :]
    mask = _blue_ink_mask(roi).astype(np.uint8) * 255

    # Close thin gaps inside the stamp so ring & text form one connected cluster.
    k_size = max(5, int(min(w, h) * 0.02))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    scale_area = (w * h) / (800.0 * 1100.0)
    min_raw_pixels = int(900 * scale_area)
    min_dim = int(min(w, h) * 0.09)
    max_dim = int(min(w, h) * 0.42)

    best_bbox = None
    best_pixels = 0
    for idx in range(1, num_labels):
        x, y, bw, bh, _ = stats[idx]
        if bw < min_dim or bh < min_dim or bw > max_dim or bh > max_dim:
            continue
        aspect = bw / float(bh) if bh else 0.0
        if aspect < 0.6 or aspect > 1.65:
            continue
        comp_raw_pixels = int(np.count_nonzero((labels == idx) & (mask > 0)))
        if comp_raw_pixels > best_pixels:
            best_pixels = comp_raw_pixels
            best_bbox = (x, y + y_start, x + bw, y + bh + y_start)

    if best_bbox and best_pixels >= min_raw_pixels:
        return True, best_bbox, best_pixels
    return False, None, best_pixels


_STAMP_REG_RE = re.compile(r"([A-Za-z]{2,6})\s*[\-–—:\s]\s*([0-9OoQIl|SBZ]{4,6})")
_STAMP_REG_COMPACT = re.compile(r"\b([A-Za-z]{2,5})([0-9OoQIl|SBZ]{5})\b")


def _extract_stamp_reg_and_name(text: str) -> Tuple[Optional[str], Optional[str]]:
    reg_no = None
    doc_name = None
    for line in text.splitlines():
        line_clean = line.strip()
        if not line_clean:
            continue
        if reg_no is None:
            for m in _STAMP_REG_RE.finditer(line_clean):
                council = m.group(1).upper()
                if council in ("DR", "MBBS", "MD", "MS", "DCH", "BAMS", "NO", "REG"):
                    continue
                digits = _fix_digit_ocr(m.group(2))
                if digits.isdigit() and 4 <= len(digits) <= 6:
                    reg_no = normalize_reg_no(f"{council}-{digits}")
                    break
        if reg_no is None:
            m2 = _STAMP_REG_COMPACT.search(line_clean)
            if m2:
                council = m2.group(1).upper()
                digits = _fix_digit_ocr(m2.group(2))
                if council not in ("DR", "MBBS", "MD", "MS", "DCH", "BAMS") and digits.isdigit():
                    reg_no = normalize_reg_no(f"{council}-{digits}")
        if doc_name is None:
            m_dr = re.search(r"(?:Dr|Or|0r)[.,]?\s*([A-Za-z][A-Za-z.\s]{2,25})", line_clean)
            if m_dr:
                doc_name = "Dr. " + m_dr.group(1).strip(" ,.;:-")
    return reg_no, doc_name


def _estimate_stamp_angle(ink_mask_u8: np.ndarray, max_angle: float = 22.0) -> float:
    """Estimate stamp text tilt via horizontal projection variance on inner ink."""
    h, w = ink_mask_u8.shape
    center = (w / 2.0, h / 2.0)

    def _proj_var(angle: float) -> float:
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rot = cv2.warpAffine(ink_mask_u8, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
        return float(np.var(rot.sum(axis=1).astype(np.float64)))

    coarse = np.arange(-max_angle, max_angle + 0.01, 1.0)
    best = float(max(coarse, key=_proj_var))
    fine = np.arange(best - 1.2, best + 1.21, 0.3)
    return float(max(fine, key=_proj_var))


def read_stamp_fields(
    img_bgr: np.ndarray,
    stamp_bbox: Tuple[int, int, int, int],
) -> Tuple[Optional[str], Optional[str], str, Optional[float]]:
    """
    Isolate blue stamp ink, erase circular border rings, estimate exact tilt via
    horizontal projection variance, upscale, and OCR doctor reg_no and name.
    """
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = stamp_bbox
    pad = 12
    cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
    cx2, cy2 = min(w, x2 + pad), min(h, y2 + pad)
    crop = img_bgr[cy1:cy2, cx1:cx2]

    # Blue ink strength map: B - R suppresses white paper, gray noise, and black text.
    b = crop[:, :, 0].astype(np.float32)
    r = crop[:, :, 2].astype(np.float32)
    blue_strength = np.clip(b - r, 0, 255)
    # Remove outer circular stamp rings by keeping only inner ~76% radius around centroid.
    ink_pts = np.column_stack(np.where(blue_strength > 35))
    if len(ink_pts) < 50:
        return None, None, "", None

    center_y = float(np.mean(ink_pts[:, 0]))
    center_x = float(np.mean(ink_pts[:, 1]))
    dists = np.sqrt((ink_pts[:, 0] - center_y) ** 2 + (ink_pts[:, 1] - center_x) ** 2)
    outer_r = float(np.percentile(dists, 98))
    yy, xx = np.ogrid[:crop.shape[0], :crop.shape[1]]
    inner_mask = ((xx - center_x) ** 2 + (yy - center_y) ** 2) <= (outer_r * 0.77) ** 2

    # Estimate exact stamp tilt from inner text lines before running OCR.
    inner_bin = ((blue_strength > 40) & inner_mask).astype(np.uint8)
    est_angle = _estimate_stamp_angle(inner_bin, max_angle=22.0)

    # Convert to dark text on white background and upscale 4x for crisp small-font OCR.
    max_val = max(60.0, float(np.percentile(blue_strength[inner_mask], 99.5)))
    norm_ink = np.clip((blue_strength / max_val) * 255.0, 0, 255)
    norm_ink[~inner_mask] = 0.0
    gray_base = (255.0 - norm_ink).astype(np.uint8)
    gray_up = cv2.resize(gray_base, None, fx=4.0, fy=4.0, interpolation=cv2.INTER_CUBIC)
    _, thresh_up = cv2.threshold(gray_up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    gh, gw = gray_up.shape
    g_center = (gw / 2.0, gh / 2.0)
    tess_cfg = (
        "--oem 3 --psm 6 "
        "-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-.,()/ "
    )

    best_reg = None
    best_name = None
    best_text = ""
    best_angle = est_angle
    best_score = -1

    # Try clean grayscale first at estimated angle (+ tiny offsets), then Otsu if needed.
    candidates = [
        (gray_up, est_angle),
        (thresh_up, est_angle),
        (gray_up, est_angle - 1.5),
        (gray_up, est_angle + 1.5),
    ]
    for img_src, angle in candidates:
        M = cv2.getRotationMatrix2D(g_center, angle, 1.0)
        rot = cv2.warpAffine(img_src, M, (gw, gh), flags=cv2.INTER_CUBIC, borderValue=255)
        txt = pytesseract.image_to_string(rot, config=tess_cfg).strip()
        reg, name = _extract_stamp_reg_and_name(txt)
        score = 0
        if reg and re.match(r"^[A-Z]{2,5}-\d{5}$", reg):
            score += 100
        elif reg:
            score += 60
        if name:
            score += 30
        if abs(angle - est_angle) < 0.1:
            score += 5
        score += min(20, len(re.findall(r"[A-Za-z0-9]", txt)))

        if score > best_score:
            best_score = score
            best_reg = reg
            best_name = name
            best_text = txt
            best_angle = float(angle)

        if reg and re.match(r"^[A-Z]{2,5}-\d{5}$", reg) and name and abs(angle - est_angle) < 0.1:
            break

    return best_reg, best_name, best_text, best_angle


def detect_signature(
    img_bgr: np.ndarray,
    stamp_bbox: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[bool, int, Optional[Tuple[int, int, int, int]]]:
    """
    Detect a handwritten signature stroke in the lower-right area.
    Suppresses only medium/bright blue stamp ink rather than masking out the
    entire stamp bounding box, so overlapping dark-navy or black signatures remain visible.
    """
    h, w = img_bgr.shape[:2]
    y1, y2 = int(h * 0.78), int(h * 0.96)
    x1, x2 = int(w * 0.45), int(w * 0.95)
    roi = img_bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    b = roi[:, :, 0].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)

    # Signature ink is dark (black or dark navy pen). Lighter semi-transparent blue stamp
    # pixels (gray >= 82 and B - R >= 40) are excluded so the stamp ring doesn't trigger
    # a false positive while an overlapping dark signature is kept intact.
    is_stamp_ink = ((b - r) >= 40) & (gray >= 82)
    dark_mask = ((gray < 145) & (~is_stamp_ink)).astype(np.uint8)
    # Suppress tiny printed/noisy border specks from stamp overlap before clustering.
    # Also exclude the printed "Signature" text row if it's cleanly separated below? No,
    # its small height/width is already rejected below by span_w and span_h thresholds.

    # Group nearby stroke fragments into connected signature components.
    k_h = max(11, int(w * 0.018))
    dilated = cv2.dilate(dark_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (k_h, 5)))
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dilated, connectivity=8)

    best_bbox = None
    best_pixels = 0
    for idx in range(1, num_labels):
        comp_mask = (labels == idx) & (dark_mask > 0)
        ink_px = int(np.count_nonzero(comp_mask))
        actual_ys, actual_xs = np.where(comp_mask)
        if len(actual_xs) == 0:
            continue
        span_w = int(actual_xs.max() - actual_xs.min())
        span_h = int(actual_ys.max() - actual_ys.min())
        if span_w < int(w * 0.075) or span_h < int(h * 0.014):
            continue
        if span_h < 8 and span_w > 100:
            continue
        if ink_px > best_pixels:
            best_pixels = ink_px
            best_bbox = (
                x1 + int(actual_xs.min()),
                y1 + int(actual_ys.min()),
                x1 + int(actual_xs.max()),
                y1 + int(actual_ys.max()),
            )

    scale_area = (w * h) / (800.0 * 1100.0)
    min_ink = int(140 * scale_area)
    present = best_bbox is not None and best_pixels >= min_ink
    return present, best_pixels, best_bbox


def detect_medicine_line_anomalies(
    img_bgr: np.ndarray,
    medicines: List[MedicineExtraction],
) -> Tuple[List[str], List[str], List[str], float]:
    """
    Detect pixel/typography/sequence tampering cues on extracted medicine rows:
      - Non-sequential or non-numeric bullet marker (e.g. 'X.')
      - Stroke-width / ink-density / character-proportion inconsistency across rows
      - Local background brightness seam right around a medicine row bbox
    """
    suspicious_markers: List[str] = []
    font_anomaly_lines: List[str] = []
    patch_seam_lines: List[str] = []
    max_font_z = 0.0

    if not medicines:
        return suspicious_markers, font_anomaly_lines, patch_seam_lines, 0.0

    # 1. Sequential numbering check
    expected_num = 1
    seen_nums = set()
    for med in medicines:
        if med.marker is None:
            continue
        if not med.marker.isdigit():
            suspicious_markers.append(f"Non-numeric marker '{med.marker}.' on '{med.raw_line}'")
        else:
            num = int(med.marker)
            if num in seen_nums or num != expected_num:
                suspicious_markers.append(f"Unexpected marker '{num}.' (expected {expected_num}.) on '{med.raw_line}'")
            seen_nums.add(num)
            expected_num = num + 1

    # 2. Local background-seam check & stroke-width/font feature extraction
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    row_features: List[Tuple[MedicineExtraction, np.ndarray]] = []

    for med in medicines:
        x1, y1, x2, y2 = med.bbox
        x1c, y1c = max(2, x1 - 4), max(2, y1 - 3)
        x2c, y2c = min(w - 2, x2 + 4), min(h - 2, y2 + 3)
        if x2c - x1c < 40 or y2c - y1c < 10:
            continue
        crop = gray[y1c:y2c, x1c:x2c]
        _, bw = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        ink = bw > 0
        if np.count_nonzero(ink) < 50:
            continue

        # Background seam: compare paper pixels inside bbox vs immediately above/below.
        paper_in = crop[~ink]
        above = gray[max(0, y1c - 10):max(1, y1c - 2), x1c:x2c]
        below = gray[min(h - 1, y2c + 2):min(h, y2c + 10), x1c:x2c]
        ring_vals = []
        if above.size > 0:
            ring_vals.append(above.ravel())
        if below.size > 0:
            ring_vals.append(below.ravel())
        if paper_in.size > 40 and ring_vals:
            ring = np.concatenate(ring_vals)
            ring_bg = ring[ring > 170]
            if ring_bg.size > 40:
                diff = abs(float(np.median(paper_in)) - float(np.median(ring_bg)))
                if diff >= 7.0:
                    patch_seam_lines.append(
                        f"Background mismatch (Δ={diff:.1f}) around '{med.raw_line}'"
                    )

        # Typography signature: normalized ink density, median stroke thickness,
        # and median vertical-edge ratio (distinguishes Arial/Times/Calibri/Courier/Georgia).
        dist = cv2.distanceTransform(bw, cv2.DIST_L2, 3)
        stroke_med = float(np.median(dist[ink]))
        ink_density = float(np.mean(ink))
        # Normalized pixel width per character (rough font-width proxy).
        char_count = max(1, len(med.raw_line.replace(" ", "")))
        px_per_char = float(x2c - x1c) / char_count
        # Row ink-height span (captures differing x-height / cap-height across fonts).
        ys = np.where(ink)[0]
        ink_h = float(np.percentile(ys, 98) - np.percentile(ys, 2))
        row_features.append((med, np.array([stroke_med, ink_density, px_per_char, ink_h])))

    # Compare each row against the median of the OTHER rows (robust leave-one-out).
    # Requires >= 3 rows for clean consensus (2 rows can't tell which one is tampered).
    if len(row_features) >= 3:
        feats = np.stack([f for _, f in row_features], axis=0)
        # Fixed rough scale factors so uniform rows don't blow up tiny differences.
        scales = np.array([0.35, 0.045, 2.2, 3.0])
        for i, (med, vec) in enumerate(row_features):
            others = np.delete(feats, i, axis=0)
            # Check consistency among the remaining rows first.
            other_spread = np.max(np.abs(others - np.median(others, axis=0)) / scales)
            if other_spread > 1.8:
                continue
            z = float(np.linalg.norm((vec - np.median(others, axis=0)) / scales))
            if z > max_font_z:
                max_font_z = z
            if z >= 2.8:
                font_anomaly_lines.append(
                    f"Typography inconsistency (score={z:.2f}) on '{med.raw_line}'"
                )

    return suspicious_markers, font_anomaly_lines, patch_seam_lines, max_font_z


def analyze_visuals(
    deskewed_bgr: np.ndarray,
    medicines: List[MedicineExtraction],
    run_stamp_ocr: bool = True,
) -> VisualCheckResult:
    """Run all visual and forensics checks on a deskewed prescription image."""
    stamp_present, stamp_bbox, stamp_blue_px = detect_stamp(deskewed_bgr)
    stamp_reg = None
    stamp_name = None
    stamp_text = ""
    stamp_angle = None
    if stamp_present and stamp_bbox is not None and run_stamp_ocr:
        stamp_reg, stamp_name, stamp_text, stamp_angle = read_stamp_fields(deskewed_bgr, stamp_bbox)

    sign_present, sign_px, sign_bbox = detect_signature(deskewed_bgr, stamp_bbox=stamp_bbox)
    susp_markers, font_lines, seam_lines, font_z = detect_medicine_line_anomalies(deskewed_bgr, medicines)

    return VisualCheckResult(
        stamp_present=stamp_present,
        stamp_bbox=stamp_bbox,
        stamp_blue_pixels=stamp_blue_px,
        stamp_reg_no=stamp_reg,
        stamp_doctor_name=stamp_name,
        stamp_ocr_text=stamp_text,
        stamp_ocr_angle=stamp_angle,
        sign_present=sign_present,
        sign_ink_pixels=sign_px,
        sign_bbox=sign_bbox,
        suspicious_markers=susp_markers,
        font_anomaly_lines=font_lines,
        patch_seam_lines=seam_lines,
        font_anomaly_score=font_z,
    )

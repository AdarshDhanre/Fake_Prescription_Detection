"""
Modular doctor registry and drug catalog loaders.

Currently backed by local CSV files (mock_registry.csv, drugs.csv).
The DoctorRegistry / DrugCatalog interfaces are intentionally small so a
future SQLite DB, State Medical Council / NMC service, or RxNorm/openFDA
client can be dropped in without changing the rule engine.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

try:
    from rapidfuzz import fuzz, process
    _HAS_RAPIDFUZZ = True
except ImportError:
    from difflib import SequenceMatcher
    fuzz = None
    process = None
    _HAS_RAPIDFUZZ = False


def normalize_reg_no(raw: Optional[str]) -> str:
    """Normalize a registration number like 'MMC - 12345' -> 'MMC-12345'."""
    if not raw:
        return ""
    s = raw.upper().strip()
    s = re.sub(r"[^A-Z0-9\-]", "", s)
    m = re.match(r"^([A-Z]{2,6})\-?(\d{4,6})$", s)
    if m:
        return f"{m.group(1)}-{m.group(2)}"
    return s


def normalize_name(raw: Optional[str]) -> str:
    """Normalize doctor name for fuzzy comparison."""
    if not raw:
        return ""
    s = raw.lower().strip()
    s = re.sub(r"\bdr\.?\s*", "", s)
    s = re.sub(r"[^a-z\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def similarity_score(a: str, b: str) -> float:
    """Return 0-100 similarity score tolerant of OCR word-merging/splitting."""
    if not a or not b:
        return 0.0
    a_nospace = a.replace(" ", "")
    b_nospace = b.replace(" ", "")
    if _HAS_RAPIDFUZZ:
        return float(max(
            fuzz.token_sort_ratio(a, b),
            fuzz.ratio(a_nospace, b_nospace),
        ))
    return max(
        SequenceMatcher(None, a, b).ratio() * 100.0,
        SequenceMatcher(None, a_nospace, b_nospace).ratio() * 100.0,
    )


@dataclass(frozen=True)
class DoctorRecord:
    reg_no: str
    doctor_name: str
    qualification: str
    clinic: str
    address: str
    phone: str


@dataclass(frozen=True)
class DrugRecord:
    name: str
    unit: str
    min_dose: float
    max_dose: float
    schedule: str


class CSVDoctorRegistry:
    """Mock NMC / State Medical Council doctor registry backed by CSV."""

    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        self._by_reg: Dict[str, DoctorRecord] = {}
        self._load(csv_path)

    def _load(self, csv_path: str) -> None:
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                reg = normalize_reg_no(row.get("reg_no", ""))
                if not reg:
                    continue
                self._by_reg[reg] = DoctorRecord(
                    reg_no=reg,
                    doctor_name=row.get("doctor_name", "").strip(),
                    qualification=row.get("qualification", "").strip(),
                    clinic=row.get("clinic", "").strip(),
                    address=row.get("address", "").strip(),
                    phone=row.get("phone", "").strip(),
                )

    def __len__(self) -> int:
        return len(self._by_reg)

    def get_by_reg_no(self, reg_no: Optional[str]) -> Optional[DoctorRecord]:
        key = normalize_reg_no(reg_no)
        if not key:
            return None
        return self._by_reg.get(key)

    def fuzzy_reg_match(self, reg_no: Optional[str], max_dist: int = 0) -> Optional[DoctorRecord]:
        """Exact lookup first; optionally allow tiny edit distance if requested."""
        rec = self.get_by_reg_no(reg_no)
        if rec or max_dist <= 0:
            return rec
        key = normalize_reg_no(reg_no)
        if not key:
            return None
        for cand, record in self._by_reg.items():
            if len(cand) == len(key) and sum(a != b for a, b in zip(cand, key)) <= max_dist:
                return record
        return None

    def find_by_name(self, name: Optional[str], min_score: float = 82.0) -> Tuple[Optional[DoctorRecord], float]:
        norm = normalize_name(name)
        if not norm:
            return None, 0.0
        best_rec = None
        best_score = 0.0
        for rec in self._by_reg.values():
            score = similarity_score(norm, normalize_name(rec.doctor_name))
            if score > best_score:
                best_score = score
                best_rec = rec
        if best_score >= min_score:
            return best_rec, best_score
        return None, best_score

    @property
    def all_reg_nos(self) -> List[str]:
        return list(self._by_reg.keys())


class DrugCatalog:
    """Reference medicine catalog with valid single-dose ranges and schedules."""

    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        self._by_name: Dict[str, DrugRecord] = {}
        self._load(csv_path)

    def _load(self, csv_path: str) -> None:
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                name = row.get("name", "").strip()
                if not name:
                    continue
                self._by_name[name.lower()] = DrugRecord(
                    name=name,
                    unit=row.get("unit", "mg").strip().lower(),
                    min_dose=float(row.get("min_dose", 0)),
                    max_dose=float(row.get("max_dose", 0)),
                    schedule=row.get("schedule", "").strip(),
                )

    def __len__(self) -> int:
        return len(self._by_name)

    def lookup(self, raw_name: Optional[str], min_score: float = 78.0) -> Tuple[Optional[DrugRecord], float]:
        if not raw_name:
            return None, 0.0
        cleaned = re.sub(r"[^a-zA-Z]", "", raw_name).lower()
        if not cleaned:
            return None, 0.0
        if cleaned in self._by_name:
            return self._by_name[cleaned], 100.0

        keys = list(self._by_name.keys())
        if _HAS_RAPIDFUZZ:
            match = process.extractOne(cleaned, keys, scorer=fuzz.ratio)
            if match:
                best_key, score, _ = match
                if score >= min_score:
                    return self._by_name[best_key], float(score)
                return None, float(score)
            return None, 0.0

        best_key = None
        best_score = 0.0
        for key in keys:
            score = SequenceMatcher(None, cleaned, key).ratio() * 100.0
            if score > best_score:
                best_score = score
                best_key = key
        if best_key and best_score >= min_score:
            return self._by_name[best_key], best_score
        return None, best_score

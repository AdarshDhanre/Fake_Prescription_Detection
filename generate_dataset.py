"""
Synthetic Prescription Dataset Generator
----------------------------------------
Generates a fully offline synthetic dataset (no hospital data or external APIs):
  1. dataset/mock_registry.csv -> fake doctors registry (mock NMC/State councils)
  2. dataset/drugs.csv         -> medicines, valid dose ranges, and schedules
  3. dataset/real/             -> valid synthetic prescriptions
  4. dataset/fake/             -> tampered prescriptions (6 balanced fake types)
  5. dataset/labels.csv        -> label, fake_type, and true rendered field values

All data is synthetic. No real patient or doctor information is used.
Usage:
    python generate_dataset.py --n_real 200 --n_fake 200 --seed 42
"""
import argparse
import csv
import os
import platform
import random
from datetime import date, timedelta

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

try:
    from faker import Faker
    HAS_FAKER = True
except ImportError:
    Faker = None
    HAS_FAKER = False


# ---------------------------------------------------------------- synthetic fallback
_FIRST_NAMES = [
    "Aarav", "Vivaan", "Aditya", "Vihaan", "Arjun", "Reyansh", "Sai", "Rohan",
    "Karthik", "Nikhil", "Siddharth", "Rahul", "Amit", "Suresh", "Rajesh", "Vikram",
    "Ananya", "Diya", "Priya", "Sneha", "Kavya", "Meera", "Neha", "Pooja",
    "Ritu", "Shreya", "Sunita", "Deepa", "Nandini", "Divya", "Ishaan", "Pranav",
]
_LAST_NAMES = [
    "Sharma", "Verma", "Patel", "Reddy", "Nair", "Iyer", "Rao", "Kulkarni",
    "Deshmukh", "Joshi", "Gupta", "Mehta", "Malhotra", "Singh", "Kumar", "Bhat",
    "Choudhary", "Agarwal", "Menon", "Banerjee", "Chatterjee", "Pillai", "Kaur",
]
_CLINIC_PREFIXES = [
    "Care", "Apollo", "Wellness", "City", "Metro", "Sunrise", "Shanti", "Lifeline",
    "MedPlus", "Arogya", "Lotus", "Swasthya", "Greenview", "Heritage", "Apex",
]
_STREETS = [
    "MG Road", "Station Road", "Gandhi Nagar", "Nehru Marg", "Park Street",
    "Ring Road", "Civil Lines", "Indiranagar", "Koramangala", "Banjara Hills",
    "Shivaji Nagar", "Jayanagar", "Model Town", "Connaught Place",
]
_CITIES = [
    ("Mumbai", "400001"), ("Delhi", "110001"), ("Bengaluru", "560001"),
    ("Hyderabad", "500001"), ("Chennai", "600001"), ("Pune", "411001"),
    ("Kolkata", "700001"), ("Ahmedabad", "380001"), ("Jaipur", "302001"),
    ("Lucknow", "226001"),
]


class _FallbackFaker:
    """Minimal Indian-locale synthetic generator used if `faker` is not installed."""

    def name(self):
        return f"{random.choice(_FIRST_NAMES)} {random.choice(_LAST_NAMES)}"

    def company(self):
        return f"{random.choice(_CLINIC_PREFIXES)} {random.choice(['Health', 'Medical', 'Care', 'Family'])}"

    def address(self):
        city, pin = random.choice(_CITIES)
        house = random.randint(10, 450)
        return f"{house}, {random.choice(_STREETS)}, {city} {pin}"


def _make_faker():
    if HAS_FAKER:
        return Faker("en_IN")
    return _FallbackFaker()


fake = _make_faker()


# ---------------------------------------------------------------- cross-platform fonts
def _discover_fonts():
    system = platform.system()
    if system == "Windows":
        base = "C:/Windows/Fonts"
        candidates = [
            f"{base}/arial.ttf",
            f"{base}/times.ttf",
            f"{base}/calibri.ttf",
            f"{base}/georgia.ttf",
            f"{base}/cour.ttf",
        ]
        bold_candidates = [
            f"{base}/arialbd.ttf",
            f"{base}/calibrib.ttf",
            f"{base}/timesbd.ttf",
        ]
    elif system == "Darwin":
        candidates = [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
            "/System/Library/Fonts/Supplemental/Courier New.ttf",
            "/System/Library/Fonts/Supplemental/Georgia.ttf",
        ]
        bold_candidates = [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
        ]
    else:
        font_dir = "/usr/share/fonts/truetype"
        candidates = [
            f"{font_dir}/dejavu/DejaVuSans.ttf",
            f"{font_dir}/dejavu/DejaVuSerif.ttf",
            f"{font_dir}/liberation/LiberationSans-Regular.ttf",
            f"{font_dir}/liberation/LiberationSerif-Regular.ttf",
        ]
        bold_candidates = [
            f"{font_dir}/dejavu/DejaVuSans-Bold.ttf",
            f"{font_dir}/liberation/LiberationSans-Bold.ttf",
        ]

    regular = [p for p in candidates if os.path.isfile(p)]
    bold = next((p for p in bold_candidates if os.path.isfile(p)), regular[0] if regular else None)
    return regular, bold


FONTS, BOLD = _discover_fonts()
_FONT_CACHE = {}


# (name, unit, min_dose, max_dose, schedule)
DRUGS = [
    ("Paracetamol", "mg", 250, 1000, "OTC"),
    ("Amoxicillin", "mg", 250, 1000, "H"),
    ("Azithromycin", "mg", 250, 500, "H"),
    ("Cetirizine", "mg", 5, 10, "OTC"),
    ("Metformin", "mg", 250, 1000, "H"),
    ("Atorvastatin", "mg", 10, 80, "H"),
    ("Amlodipine", "mg", 2.5, 10, "H"),
    ("Pantoprazole", "mg", 20, 40, "H"),
    ("Ibuprofen", "mg", 200, 600, "OTC"),
    ("Omeprazole", "mg", 10, 40, "H"),
    ("Alprazolam", "mg", 0.25, 1, "H1"),
    ("Tramadol", "mg", 50, 100, "H1"),
]
FREQ = ["1-0-1", "1-1-1", "0-0-1", "1-0-0", "0-1-0"]
DAYS = [3, 5, 7, 10, 14]
SPECIALITY = ["MBBS", "MBBS, MD (Medicine)", "MBBS, MS", "MBBS, DCH", "BAMS"]
COUNCILS = ["MMC", "DMC", "KMC", "TNMC", "GMC", "UPMC"]


# ---------------------------------------------------------------- registry
def build_registry(n=300):
    rows = []
    seen_regs = set()
    while len(rows) < n:
        council = random.choice(COUNCILS)
        reg_no = f"{council}-{random.randint(10000, 99999)}"
        if reg_no in seen_regs:
            continue
        seen_regs.add(reg_no)
        rows.append({
            "reg_no": reg_no,
            "doctor_name": "Dr. " + fake.name(),
            "qualification": random.choice(SPECIALITY),
            "clinic": fake.company() + " Clinic",
            "address": fake.address().replace("\n", ", "),
            "phone": "9" + "".join(str(random.randint(0, 9)) for _ in range(9)),
        })
    return rows


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------- content
def make_medicines(k=None):
    k = k or random.randint(2, 4)
    meds = []
    for name, unit, lo, hi, sched in random.sample(DRUGS, k):
        dose = random.choice([lo, (lo + hi) / 2, hi])
        dose = int(dose) if float(dose).is_integer() else dose
        meds.append({
            "name": name,
            "dose": f"{dose}{unit}",
            "dose_val": float(dose),
            "unit": unit,
            "freq": random.choice(FREQ),
            "days": random.choice(DAYS),
            "schedule": sched,
        })
    return meds


def make_prescription(doctor):
    rx_date = date.today() - timedelta(days=random.randint(0, 90))
    return {
        "doctor": doctor,
        "patient": fake.name(),
        "age": random.randint(5, 80),
        "sex": random.choice(["M", "F"]),
        "date": rx_date.strftime("%d/%m/%Y"),
        "meds": make_medicines(),
    }


# ---------------------------------------------------------------- render
def font(size, bold=False, path=None):
    target = BOLD if bold else (path or (FONTS[0] if FONTS else None))
    key = (target, size)
    if key not in _FONT_CACHE:
        if target and os.path.isfile(target):
            _FONT_CACHE[key] = ImageFont.truetype(target, size)
        else:
            _FONT_CACHE[key] = ImageFont.load_default()
    return _FONT_CACHE[key]


def draw_stamp(img, doctor, pos):
    """Circular blue doctor stamp, rotated slightly."""
    s = 170
    stamp = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(stamp)
    col = (30, 60, 170, 200)
    d.ellipse([4, 4, s - 4, s - 4], outline=col, width=3)
    d.ellipse([14, 14, s - 14, s - 14], outline=col, width=1)
    f = font(13, True)
    d.text((s // 2, 55), doctor["doctor_name"][:20], fill=col, font=f, anchor="mm")
    d.text((s // 2, 80), doctor["reg_no"], fill=col, font=f, anchor="mm")
    d.text((s // 2, 105), doctor["qualification"][:18], fill=col, font=font(11), anchor="mm")
    stamp = stamp.rotate(random.randint(-15, 15), expand=True, resample=Image.BICUBIC)
    img.paste(stamp, pos, stamp)


def draw_signature(img, pos):
    d = ImageDraw.Draw(img)
    x, y = pos
    pts = [(x + i * 6, y + random.randint(-14, 14)) for i in range(18)]
    d.line(pts, fill=(20, 20, 90), width=2, joint="curve")


def render(rx, reg_no_override=None, stamp=True, sign=True):
    W, H = 800, 1100
    paper = random.randint(240, 255)
    img = Image.new("RGB", (W, H), (paper, paper, paper - random.randint(0, 8)))
    d = ImageDraw.Draw(img)
    ff = random.choice(FONTS) if FONTS else None
    doc = rx["doctor"]
    reg = reg_no_override or doc["reg_no"]

    # header
    d.text((40, 35), doc["doctor_name"], fill=(15, 40, 120), font=font(30, True))
    d.text((40, 75), doc["qualification"], fill=(60, 60, 60), font=font(18, path=ff))
    d.text((40, 102), f"Reg. No: {reg}", fill=(60, 60, 60), font=font(18, path=ff))
    d.text((W - 40, 40), doc["clinic"][:32], fill=(15, 40, 120), font=font(20, True), anchor="ra")
    d.text((W - 40, 70), doc["address"][:46], fill=(70, 70, 70), font=font(13, path=ff), anchor="ra")
    d.text((W - 40, 90), "Ph: " + doc["phone"], fill=(70, 70, 70), font=font(14, path=ff), anchor="ra")
    d.line([(40, 140), (W - 40, 140)], fill=(15, 40, 120), width=2)

    # patient block
    d.text((40, 160), f"Patient: {rx['patient']}", fill=(0, 0, 0), font=font(20, path=ff))
    d.text((40, 192), f"Age/Sex: {rx['age']}/{rx['sex']}", fill=(0, 0, 0), font=font(18, path=ff))
    d.text((W - 40, 160), f"Date: {rx['date']}", fill=(0, 0, 0), font=font(20, path=ff), anchor="ra")
    d.text((40, 250), "Rx", fill=(15, 40, 120), font=font(48, True))

    # medicines
    y = 330
    for i, m in enumerate(rx["meds"], 1):
        d.text((60, y), f"{i}. Tab. {m['name']} {m['dose']}", fill=(0, 0, 0), font=font(24, path=ff))
        d.text((90, y + 34), f"{m['freq']}  x  {m['days']} days", fill=(40, 40, 40), font=font(18, path=ff))
        y += 95

    if stamp:
        draw_stamp(img, doc, (W - 260, H - 300))
    if sign:
        draw_signature(img, (W - 250, H - 110))
        d.text((W - 250, H - 80), "Signature", fill=(90, 90, 90), font=font(13, path=ff))
    return img


def scan_effect(img, rich=False):
    """Camera/scanner-style noise + slight blur + minor rotation (real and fake).
    When rich=True, also adds mild lighting gradient, subtle perspective warp,
    and JPEG recompression to reduce the synthetic-to-real gap.
    """
    bg_val = random.randint(235, 250)
    img = img.rotate(random.uniform(-1.8, 1.8) if rich else random.uniform(-1.5, 1.5),
                     expand=False, fillcolor=(bg_val, bg_val, bg_val))
    if rich and random.random() < 0.6:
        # Subtle perspective jitter simulating angled phone capture.
        w, h = img.size
        j = max(4, int(min(w, h) * 0.015))
        src = [(0, 0), (w, 0), (w, h), (0, h)]
        dst = [
            (random.randint(0, j), random.randint(0, j)),
            (w - random.randint(0, j), random.randint(0, j)),
            (w - random.randint(0, j), h - random.randint(0, j)),
            (random.randint(0, j), h - random.randint(0, j)),
        ]
        # Build projective transform coefficients for PIL Image.PERSPECTIVE.
        matrix = []
        for (x, y), (u, v) in zip(dst, src):
            matrix.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
            matrix.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        A = np.asarray(matrix, dtype=np.float64)
        B = np.asarray([c for pt in src for c in pt], dtype=np.float64)
        coeffs = np.linalg.solve(A, B).tolist()
        img = img.transform((w, h), Image.PERSPECTIVE, coeffs, resample=Image.BICUBIC,
                            fillcolor=(bg_val, bg_val, bg_val))

    if random.random() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 0.9 if not rich else 1.1)))

    arr = np.asarray(img).astype(np.float32)
    if rich and random.random() < 0.7:
        # Mild uneven lighting / shadow gradient across the page.
        h, w, _ = arr.shape
        gx = np.linspace(random.uniform(0.88, 1.0), random.uniform(0.88, 1.0), w)
        gy = np.linspace(random.uniform(0.90, 1.0), random.uniform(0.86, 1.0), h)
        grad = (gy[:, None] * gx[None, :])[:, :, None]
        arr *= grad
        arr += random.uniform(-6.0, 6.0)

    arr += np.random.normal(0, random.uniform(2, 6 if not rich else 8), arr.shape)
    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    if rich and random.random() < 0.75:
        # Simulate phone/WhatsApp JPEG recompression artifacts.
        import io
        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=random.randint(60, 92))
        buf.seek(0)
        out = Image.open(buf).convert("RGB")
    return out


# ---------------------------------------------------------------- fakes
def fake_unregistered_reg(rx, registry_regs, _registry, rich_scan=False):
    """Registration number not present in the doctor registry."""
    while True:
        bad = f"{random.choice(COUNCILS)}-{random.randint(10000, 99999)}"
        if bad not in registry_regs:
            img = scan_effect(render(rx, reg_no_override=bad), rich=rich_scan)
            meta = {
                "reg_no": bad,
                "date": rx["date"],
                "meds": rx["meds"],
                "stamp_reg_no": rx["doctor"]["reg_no"],
                "stamp_present": True,
                "sign_present": True,
                "tampered_detail": f"header_reg={bad} (orig={rx['doctor']['reg_no']})",
            }
            return img, "unregistered_reg_no", meta


def fake_missing_stamp(rx, _registry_regs, _registry, rich_scan=False):
    """Stamp removed; signature randomly removed or retained."""
    has_sign = random.random() < 0.5
    img = scan_effect(render(rx, stamp=False, sign=has_sign), rich=rich_scan)
    meta = {
        "reg_no": rx["doctor"]["reg_no"],
        "date": rx["date"],
        "meds": rx["meds"],
        "stamp_reg_no": "",
        "stamp_present": False,
        "sign_present": has_sign,
        "tampered_detail": f"stamp=False, sign={has_sign}",
    }
    return img, "missing_stamp_sign", meta


def fake_overdose(rx, _registry_regs, _registry, rich_scan=False):
    """Multiply one medicine's dose by 5x/8x/10x."""
    rx_mod = dict(rx, meds=[dict(m) for m in rx["meds"]])
    idx = random.randrange(len(rx_mod["meds"]))
    m = rx_mod["meds"][idx]
    mult = random.choice([5, 8, 10])
    orig_dose = m["dose"]
    m["dose_val"] *= mult
    unit = m.get("unit", "mg")
    v = m["dose_val"]
    m["dose"] = f"{int(v) if float(v).is_integer() else v}{unit}"
    img = scan_effect(render(rx_mod), rich=rich_scan)
    meta = {
        "reg_no": rx["doctor"]["reg_no"],
        "date": rx["date"],
        "meds": rx_mod["meds"],
        "stamp_reg_no": rx["doctor"]["reg_no"],
        "stamp_present": True,
        "sign_present": True,
        "tampered_detail": f"{m['name']}: {orig_dose} -> {m['dose']} ({mult}x)",
    }
    return img, "dose_tampered", meta


def fake_future_date(rx, _registry_regs, _registry, rich_scan=False):
    """Date shifted into the future by 10-200 days."""
    rx_mod = dict(rx)
    delta = random.randint(10, 200)
    new_date = (date.today() + timedelta(days=delta)).strftime("%d/%m/%Y")
    rx_mod["date"] = new_date
    img = scan_effect(render(rx_mod), rich=rich_scan)
    meta = {
        "reg_no": rx["doctor"]["reg_no"],
        "date": new_date,
        "meds": rx["meds"],
        "stamp_reg_no": rx["doctor"]["reg_no"],
        "stamp_present": True,
        "sign_present": True,
        "tampered_detail": f"date={new_date} (+{delta}d)",
    }
    return img, "future_date", meta


def fake_pasted_text(rx, _registry_regs, _registry, rich_scan=False):
    """Pixel-level tampering: erase one medicine line and paste another."""
    img = render(rx)
    d = ImageDraw.Draw(img)
    idx = random.randrange(len(rx["meds"]))
    y = 330 + 95 * idx
    bg = img.getpixel((50, y - 5))
    d.rectangle([58, y - 2, 580, y + 32], fill=bg)
    extra_choices = [
        ("Alprazolam", "2mg", "Tab. Alprazolam 2mg"),
        ("Tramadol", "200mg", "Tab. Tramadol 200mg"),
        ("Codeine", "60mg", "Cap. Codeine 60mg"),
    ]
    drug_name, drug_dose, extra_text = random.choice(extra_choices)
    paste_font = FONTS[2] if len(FONTS) > 2 else (FONTS[0] if FONTS else None)
    d.text((60, y), f"X. {extra_text}", fill=(0, 0, 0), font=font(24, path=paste_font))

    meds_mod = [dict(m) for m in rx["meds"]]
    replaced = meds_mod[idx]["name"]
    meds_mod[idx] = {
        "name": drug_name,
        "dose": drug_dose,
        "dose_val": float(drug_dose.replace("mg", "")),
        "unit": "mg",
        "freq": meds_mod[idx]["freq"],
        "days": meds_mod[idx]["days"],
        "schedule": "H1",
    }
    meta = {
        "reg_no": rx["doctor"]["reg_no"],
        "date": rx["date"],
        "meds": meds_mod,
        "stamp_reg_no": rx["doctor"]["reg_no"],
        "stamp_present": True,
        "sign_present": True,
        "tampered_detail": f"line {idx + 1}: {replaced} -> X. {extra_text}",
    }
    return scan_effect(img, rich=rich_scan), "pasted_text_edit", meta


def fake_copy_paste_stamp(rx, _registry_regs, registry, rich_scan=False):
    """Stamp from a different doctor pasted onto the prescription."""
    candidates = [r for r in registry if r["reg_no"] != rx["doctor"]["reg_no"]]
    other = random.choice(candidates)
    img = render(rx, stamp=False)
    draw_stamp(img, other, (random.randint(450, 540), random.randint(780, 820)))
    draw_signature(img, (550, 990))
    meta = {
        "reg_no": rx["doctor"]["reg_no"],
        "date": rx["date"],
        "meds": rx["meds"],
        "stamp_reg_no": other["reg_no"],
        "stamp_present": True,
        "sign_present": True,
        "tampered_detail": f"header_reg={rx['doctor']['reg_no']}, stamp_reg={other['reg_no']}",
    }
    return scan_effect(img, rich=rich_scan), "stamp_mismatch", meta


FAKE_FUNCS = [
    fake_unregistered_reg,
    fake_missing_stamp,
    fake_overdose,
    fake_future_date,
    fake_pasted_text,
    fake_copy_paste_stamp,
]


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Generate synthetic prescription dataset.")
    ap.add_argument("--n_real", type=int, default=200)
    ap.add_argument("--n_fake", type=int, default=200)
    ap.add_argument("--n_doctors", type=int, default=300)
    ap.add_argument("--out", default="dataset")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--rich-scan",
        action="store_true",
        help="Add lighting gradient, subtle perspective warp, and JPEG compression variety.",
    )
    a = ap.parse_args()

    random.seed(a.seed)
    np.random.seed(a.seed)
    if HAS_FAKER:
        Faker.seed(a.seed)
    else:
        print("Note: `faker` not installed; using built-in Indian synthetic name generator.")

    if not FONTS:
        print("Warning: No TrueType fonts found; falling back to PIL default bitmap font.")

    os.makedirs(f"{a.out}/real", exist_ok=True)
    os.makedirs(f"{a.out}/fake", exist_ok=True)

    registry = build_registry(a.n_doctors)
    write_csv(f"{a.out}/mock_registry.csv", registry)
    write_csv(f"{a.out}/drugs.csv", [
        {"name": n, "unit": u, "min_dose": lo, "max_dose": hi, "schedule": s}
        for n, u, lo, hi, s in DRUGS
    ])
    registry_regs = {r["reg_no"] for r in registry}

    labels = []

    def log(fname, label, ftype, rx, meta=None):
        meta = meta or {
            "reg_no": rx["doctor"]["reg_no"],
            "date": rx["date"],
            "meds": rx["meds"],
            "stamp_reg_no": rx["doctor"]["reg_no"],
            "stamp_present": True,
            "sign_present": True,
            "tampered_detail": "",
        }
        labels.append({
            "file": fname,
            "label": label,
            "fake_type": ftype,
            "doctor": rx["doctor"]["doctor_name"],
            "reg_no": meta["reg_no"],
            "date": meta["date"],
            "medicines": "; ".join(f"{m['name']} {m['dose']}" for m in meta["meds"]),
            "orig_reg_no": rx["doctor"]["reg_no"],
            "orig_date": rx["date"],
            "stamp_reg_no": meta["stamp_reg_no"],
            "stamp_present": int(bool(meta["stamp_present"])),
            "sign_present": int(bool(meta["sign_present"])),
            "tampered_detail": meta["tampered_detail"],
        })

    for i in range(a.n_real):
        rx = make_prescription(random.choice(registry))
        fname = f"real/real_{i:05d}.png"
        scan_effect(render(rx), rich=a.rich_scan).save(f"{a.out}/{fname}")
        log(fname, "real", "none", rx)

    for i in range(a.n_fake):
        rx = make_prescription(random.choice(registry))
        fn = FAKE_FUNCS[i % len(FAKE_FUNCS)]
        img, ftype, meta = fn(rx, registry_regs, registry, rich_scan=a.rich_scan)
        fname = f"fake/fake_{i:05d}.png"
        img.save(f"{a.out}/{fname}")
        log(fname, "fake", ftype, rx, meta)

    write_csv(f"{a.out}/labels.csv", labels)
    print(f"Done: {a.n_real} real + {a.n_fake} fake -> {a.out}/ (fonts={len(FONTS)})")


if __name__ == "__main__":
    main()

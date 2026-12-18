"""
Suwa Setha SepsisGuard — Cloud Prototype
Inpatient Ward Deterioration Risk Classification & Monitoring Prototype (Academic Synthetic Demonstration)
Not a certified medical device. All patient data shown is synthetic.
"""

import os
import io
import time
import json
import hmac
import joblib
import hashlib
import datetime
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

# ----------------- PAGE CONFIG -----------------
st.set_page_config(
    page_title="Suwa Setha SepsisGuard",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------- CLEAN MINIMAL CLINICAL CSS -----------------
st.markdown("""
<style>
    .block-container {
        padding-top: 3.2rem;
        padding-bottom: 2rem;
        max-width: 1180px;
    }
    [data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    [data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 14px 16px;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.82rem !important;
        color: #475569 !important;
        font-weight: 600 !important;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.55rem !important;
        color: #0F172A !important;
        font-weight: 700 !important;
    }
    .page-header {
        border-bottom: 1px solid #E2E8F0;
        padding-bottom: 0.7rem;
        margin-bottom: 1.2rem;
    }
    .page-title {
        font-size: 1.55rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0;
    }
    .page-sub {
        font-size: 0.90rem;
        color: #64748B;
        margin: 0.2rem 0 0 0;
    }
    .status-card {
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 1.1rem;
        border-left: 5px solid;
    }
    .status-red {
        background-color: #FEF2F2;
        border-color: #DC2626;
        color: #7F1D1D;
    }
    .status-amber {
        background-color: #FFFBEB;
        border-color: #D97706;
        color: #78350F;
    }
    .status-green {
        background-color: #ECFDF5;
        border-color: #059669;
        color: #064E3B;
    }
    .status-title {
        font-size: 1.02rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .status-body {
        font-size: 0.90rem;
        margin: 0;
    }
    .section-label {
        font-size: 1.05rem;
        font-weight: 700;
        color: #0F172A;
        margin-top: 0.9rem;
        margin-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- PORTABLE RELATIVE PATHS (WORKS AT REPO ROOT OR SUBFOLDER) -----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(BASE_DIR)


def resolve_asset(*candidates):
    for rel in candidates:
        for base in (BASE_DIR, REPO_ROOT):
            p = os.path.join(base, rel)
            if os.path.exists(p):
                return p
    return os.path.join(BASE_DIR, candidates[0])


MODEL_PATH = resolve_asset("sepsis_rf_model.pkl", os.path.join("app", "sepsis_rf_model.pkl"))
MODEL_SHA_PATH = resolve_asset("sepsis_rf_model.pkl.sha256", os.path.join("app", "sepsis_rf_model.pkl.sha256"))
EXCEL_PATH = resolve_asset("suwa_setha_vitals_dataset.xlsx", os.path.join("notebook", "suwa_setha_vitals_dataset.xlsx"))
BENCHTWIN_IMG = resolve_asset("benchtwin_3d_arduino_simulation_live.png", os.path.join("evidence", "benchtwin_3d_arduino_simulation_live.png"))
INO_PATH = resolve_asset("tinkercad_sepsis_bedside_patch.ino", os.path.join("iot_hardware", "tinkercad_sepsis_bedside_patch.ino"))


# ----------------- SECRETS LOADER (ZERO HARDCODED CREDENTIALS IN REPO) -----------------
def load_runtime_secrets():
    try:
        hmac_key = st.secrets["SEPSISGUARD_HMAC_KEY"]
        roles = st.secrets["roles"]
        return hmac_key.encode("utf-8"), {
            "icu": str(roles["icu"]),
            "wmo": str(roles["wmo"]),
            "nurse": str(roles["nurse"]),
            "auditor": str(roles["auditor"]),
        }
    except Exception:
        return None, None


HMAC_SECRET, ROLE_SECRETS = load_runtime_secrets()
if HMAC_SECRET is None or ROLE_SECRETS is None:
    st.error(
        "Deployment Configuration Required: `SEPSISGUARD_HMAC_KEY` and `[roles]` passcodes must be configured "
        "in Streamlit Secrets (`.streamlit/secrets.toml` locally or App Settings -> Secrets on Streamlit Community Cloud). "
        "Hardcoded credentials are intentionally omitted from the public repository."
    )
    st.stop()


# ----------------- FAIL-CLOSED SHA-256 CHECKSUM-VERIFIED MODEL LOADER -----------------
@st.cache_resource
def load_verified_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Missing model artifact: {MODEL_PATH}")
    if not os.path.exists(MODEL_SHA_PATH):
        raise RuntimeError(f"Missing SHA-256 digest file: {MODEL_SHA_PATH}. Refusing to load unverified artifact.")
    with open(MODEL_PATH, "rb") as f:
        raw = f.read()
    digest = hashlib.sha256(raw).hexdigest()
    with open(MODEL_SHA_PATH, "r", encoding="utf-8") as sf:
        expected = sf.read().strip().split()[0]
    if not hmac.compare_digest(digest, expected):
        raise RuntimeError(
            f"SECURITY BLOCK (SHA-256 MISMATCH): Expected {expected[:16]}..., got {digest[:16]}... "
            "Refusing to deserialize untrusted model artifact."
        )
    bundle = joblib.load(io.BytesIO(raw))
    bundle["sha256"] = digest
    bundle["checksum_verified"] = True
    return bundle


@st.cache_data
def load_excel_workbook():
    if not os.path.exists(EXCEL_PATH):
        return None, None, None
    df_data = pd.read_excel(EXCEL_PATH, sheet_name=0)
    df_feat = pd.read_excel(EXCEL_PATH, sheet_name=1)
    df_bench = pd.read_excel(EXCEL_PATH, sheet_name=2)
    return df_data, df_feat, df_bench


ml_bundle = load_verified_model()
df_vitals, df_features, df_benchmarks = load_excel_workbook()

# ----------------- APPLICATION-LEVEL 4-ROLE RBAC (SECRETS-BACKED PBKDF2) -----------------
ROLE_CONFIG = {
    "ICU Consultant (Dr. K. Jayasuriya)": {
        "key": "icu",
        "short_role": "ICU Consultant",
        "clearance": "Level 3 — Clinical Review Logging & Audit Controls",
        "can_escalate": True,
        "can_manage_audit": True,
    },
    "Ward Medical Officer (Dr. C. Samarasinghe)": {
        "key": "wmo",
        "short_role": "Ward Medical Officer",
        "clearance": "Level 2 — Clinical Review Logging Only",
        "can_escalate": True,
        "can_manage_audit": False,
    },
    "Ward Nurse — Read-Only (Sister N. Fernando)": {
        "key": "nurse",
        "short_role": "Ward Nurse (Read-Only)",
        "clearance": "Level 1 — Read-Only Ward Observation (Write-Locked)",
        "can_escalate": False,
        "can_manage_audit": False,
    },
    "Cybersecurity Auditor (Eng. S. Wickramasinghe)": {
        "key": "auditor",
        "short_role": "Cybersecurity Auditor",
        "clearance": "Level 3 — PDPA Governance & Audit Controls",
        "can_escalate": False,
        "can_manage_audit": True,
    },
}


@st.cache_resource
def build_role_hashes(_role_secrets_tuple):
    sec_map = dict(_role_secrets_tuple)
    return {
        r: hashlib.pbkdf2_hmac("sha256", sec_map[c["key"]].encode("utf-8"), r.encode("utf-8"), 100000).hex()
        for r, c in ROLE_CONFIG.items()
    }


ROLE_HASHES = build_role_hashes(tuple(sorted(ROLE_SECRETS.items())))


def check_passcode(role_name, code):
    cand = hashlib.pbkdf2_hmac("sha256", code.encode("utf-8"), role_name.encode("utf-8"), 100000).hex()
    return hmac.compare_digest(ROLE_HASHES.get(role_name, ""), cand)


# ----------------- COMPLETE 7-PARAMETER UK RCP NEWS2 (SCALE 1, MAX 20) -----------------
def calculate_news2(rr, spo2, sbp, hr, temp=37.0, on_oxygen=False, consciousness="Alert"):
    score = 0
    single_red = False
    t_r = round(float(temp), 1)

    if rr <= 8 or rr >= 25:
        score += 3; single_red = True
    elif 21 <= rr <= 24:
        score += 2
    elif 9 <= rr <= 11:
        score += 1

    if spo2 <= 91:
        score += 3; single_red = True
    elif 92 <= spo2 <= 93:
        score += 2
    elif 94 <= spo2 <= 95:
        score += 1

    if on_oxygen:
        score += 2

    if sbp <= 90 or sbp >= 220:
        score += 3; single_red = True
    elif 91 <= sbp <= 100:
        score += 2
    elif 101 <= sbp <= 110:
        score += 1

    if hr <= 40 or hr >= 131:
        score += 3; single_red = True
    elif 111 <= hr <= 130:
        score += 2
    elif (41 <= hr <= 50) or (91 <= hr <= 110):
        score += 1

    if consciousness != "Alert":
        score += 3; single_red = True

    if t_r <= 35.0:
        score += 3; single_red = True
    elif t_r >= 39.1:
        score += 2
    elif (35.1 <= t_r <= 36.0) or (38.1 <= t_r <= 39.0):
        score += 1

    return score, single_red


def predict_deterioration(hr, spo2, rr, sbp, temp):
    shock_idx = round(hr / max(sbp, 1.0), 3)
    x_df = pd.DataFrame([{
        "heart_rate_bpm": float(hr),
        "spo2_pct": float(spo2),
        "respiratory_rate": float(rr),
        "systolic_bp_mmhg": float(sbp),
        "temperature_c": float(temp),
        "shock_index": float(shock_idx),
    }])
    t0 = time.perf_counter()
    probs = ml_bundle["model"].predict_proba(x_df)[0]
    ms = (time.perf_counter() - t0) * 1000.0
    return int(np.argmax(probs)), probs, shock_idx, ms


def evaluate_escalation_tier(news2, single_red, probs, sensor_fault=False):
    if sensor_fault or news2 is None or probs is None:
        return "FAULT"
    if news2 >= 7 or float(probs[2]) >= 0.80:
        return "CRITICAL"
    if news2 >= 5 or single_red or float(probs[1] + probs[2]) >= 0.50:
        return "WATCH"
    return "ROUTINE"


# ----------------- SESSION-ISOLATED HMAC-SHA256 AUDIT LEDGER (CLOUD-SAFE) -----------------
def compute_hashes(idx, prev_h, ts, act, usr, pid, det):
    rec = f"{idx}|{prev_h}|{ts}|{act}|{usr}|{pid}|{det}"
    sha = hashlib.sha256(rec.encode("utf-8")).hexdigest()
    sig = hmac.new(HMAC_SECRET, sha.encode("utf-8"), hashlib.sha256).hexdigest()[:24]
    return sha, sig


def append_audit(action, user, pid, details):
    ts = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=5, minutes=30))).strftime("%Y-%m-%d %H:%M:%S+05:30")
    prev = st.session_state.audit_log[-1]["sha256_hash"] if st.session_state.audit_log else "0" * 64
    idx = len(st.session_state.audit_log)
    sha, sig = compute_hashes(idx, prev, ts, action, user, pid, details)
    st.session_state.audit_log.append({
        "index": idx,
        "timestamp": ts,
        "action": action,
        "user": user,
        "patient_id": pid,
        "details": details,
        "prev_hash": prev,
        "sha256_hash": sha,
        "hmac_sig": sig,
    })
    st.session_state.expected_len = len(st.session_state.audit_log)


def reset_demo_ledger():
    st.session_state.audit_log = []
    st.session_state.expected_len = 0
    append_audit("DEMO_BOOT", "SYSTEM", "N/A", f"Checksum-verified RF model loaded (SHA256:{ml_bundle['sha256'][:12]})")
    append_audit("DEMO_INIT", "SIM_WARD", "ANON-PT-4402", "Simulated ward dataset initialized for Bed 14 (HDU)")


if "audit_log" not in st.session_state or not st.session_state.audit_log:
    reset_demo_ledger()


def verify_ledger():
    log = st.session_state.audit_log
    if not log or len(log) < st.session_state.get("expected_len", 2):
        return False, "Ledger truncation detected."
    for i, b in enumerate(log):
        exp_prev = "0" * 64 if i == 0 else log[i - 1]["sha256_hash"]
        if b["prev_hash"] != exp_prev:
            return False, f"Broken hash chain at block #{i}."
        sha, sig = compute_hashes(b["index"], b["prev_hash"], b["timestamp"], b["action"], b["user"], b["patient_id"], b["details"])
        if b["sha256_hash"] != sha or b["hmac_sig"] != sig:
            return False, f"Tampered record detected at block #{i} ({b['action']}): SHA-256 / HMAC mismatch."
    return True, f"All {len(log)} chained blocks & HMAC-SHA256 tags verified (zero tampering detected)."


# ----------------- ILLUSTRATIVE IDENTIFIER MINIMISATION (PDPA s.7 / HIPAA BENCHMARK) -----------------
SAMPLE_RAW_ADMISSION = {
    "1. Full Name": "Kamal Gunaratne",
    "2. Street Address": "No. 42, Galle Rd, Colombo 03",
    "3. Dates (DOB / Admission)": "1968-05-14 / 2026-11-15",
    "4. Telephone": "+94-11-2345678",
    "5. Fax Number": "+94-11-2345679",
    "6. Email Address": "k.gunaratne@example.lk",
    "7. National ID (NIC)": "196813502418",
    "8. Medical Record No.": "SSH-WARD-884210",
    "9. Health Plan ID": "SL-INS-99201",
    "10. Account Number": "INV-2026-77412",
    "11. License Number": "DL-WP-441029",
    "12. Vehicle ID": "CAB-4419",
    "13. Device Serial No.": "BLE53-POD-991024",
    "14. Web URL": "https://portal.suwasetha.lk/884210",
    "15. IP Address": "10.24.18.104",
    "16. Biometric ID": "FIDO2-TEMPLATE-7741",
    "17. Full-Face Photo": "ADMISSION_PHOTO.JPG",
    "18. Other Unique Code": "WRISTBAND-BED14-A",
}


def strip_safe_harbor_18_identifiers(raw_record, pseudo_id):
    sanitized = {}
    audit_rows = []
    for field, raw_val in raw_record.items():
        if field.startswith("1."):
            out_val, action = pseudo_id, "Pseudonymized"
        elif field.startswith("3."):
            out_val, action = f"{str(raw_val)[:4]} (Year Only)", "Generalized"
        elif field.startswith("8."):
            salted = hashlib.sha256(f"{pseudo_id}|{raw_val}".encode("utf-8")).hexdigest()[:14]
            out_val, action = f"SHA256:{salted}", "Salted Hash (Demo)"
        else:
            out_val, action = "[STRIPPED_NULL]", "Removed"
        sanitized[field] = out_val
        audit_rows.append((field, raw_val, out_val, action))
    return sanitized, pd.DataFrame(
        audit_rows, columns=["Identifier Category (1–18)", "Sample Admission Field", "Minimised Output", "Action"]
    )


# ----------------- CLEAN ORDERED SIDEBAR -----------------
with st.sidebar:
    st.markdown("### 🫀 Suwa Setha SepsisGuard")
    st.caption("Ward Deterioration Risk Prototype")
    st.divider()

    page = st.radio(
        "Workspace",
        [
            "1. Live Ward Monitor",
            "2. Hardware Bridge (Arduino)",
            "3. ML Model Performance",
            "4. Security & PDPA Audit",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    selected_role = st.selectbox("Active Role (RBAC)", list(ROLE_CONFIG.keys()))
    role_info = ROLE_CONFIG[selected_role]

    with st.expander("Role Authentication (Secrets-Backed PBKDF2)", expanded=True):
        entered_code = st.text_input(
            "Enter Role Passcode",
            value="",
            type="password",
            placeholder="Configured in Streamlit Secrets",
            key=f"pw_{role_info['short_role']}",
        )
        st.caption("Credentials managed via Streamlit Secrets (zero hardcoded passwords in repository).")

    is_authed = check_passcode(selected_role, entered_code)
    if is_authed:
        st.success(f"Authenticated: {role_info['short_role']}")
        st.caption(role_info["clearance"])
    else:
        st.warning("Access Locked (Unauthenticated): Enter valid role passcode above to view clinical workspace.")
        st.stop()

    st.divider()
    acc_pct = ml_bundle.get("test_accuracy", 0.966) * 100.0
    st.caption(f"Model: Random Forest ({acc_pct:.1f}% synth. acc)\nSHA-256: `{ml_bundle['sha256'][:10]}...` (Verified)\nMode: Cloud Prototype (Synthetic Data Only)")

# ----------------- SIMULATED WARD BED PRESETS -----------------
BED_PRESETS = {
    "Bed 14 — HDU (Simulated Critical Deterioration)": {
        "id": "ANON-PT-4402", "code": "Bed-14",
        "hr": 118, "spo2": 91, "rr": 23, "sbp": 104, "temp": 37.8,
        "on_oxygen": False, "consciousness": "Alert",
        "trend": "deteriorating",
    },
    "Bed 22 — General Ward (Simulated Early Watch)": {
        "id": "ANON-PT-4409", "code": "Bed-22",
        "hr": 94, "spo2": 94, "rr": 20, "sbp": 128, "temp": 38.2,
        "on_oxygen": False, "consciousness": "Alert",
        "trend": "watch",
    },
    "Bed 08 — Step-Down (Simulated Stable Baseline)": {
        "id": "ANON-PT-4405", "code": "Bed-08",
        "hr": 74, "spo2": 98, "rr": 15, "sbp": 122, "temp": 36.8,
        "on_oxygen": False, "consciousness": "Alert",
        "trend": "stable",
    },
}

# ==============================================================================
# PAGE 1: LIVE WARD MONITOR
# ==============================================================================
if page == "1. Live Ward Monitor":
    st.markdown("""
    <div class="page-header">
        <p class="page-title">Live Ward Monitor (Interactive Simulation)</p>
        <p class="page-sub">Synthetic general & HDU inpatient monitoring combining 7-parameter UK RCP NEWS2 (Scale 1) and checksum-verified Random Forest risk scoring.</p>
    </div>
    """, unsafe_allow_html=True)

    c_bed, c_lang, c_smooth = st.columns([2.2, 1.3, 1.3])
    with c_bed:
        bed_choice = st.selectbox("Select Simulated Patient Bed", list(BED_PRESETS.keys()))
    with c_lang:
        lang = st.radio("Alert Language", ["English", "සිංහල", "தமிழ்"], horizontal=True)
    with c_smooth:
        smooth_on = st.toggle("Smooth Displayed HR Trend (Visual Only)", value=True)

    b = BED_PRESETS[bed_choice]

    o1, o2 = st.columns(2)
    with o1:
        on_o2 = st.checkbox("Supplemental Oxygen (+2 NEWS2)", value=b["on_oxygen"], key=f"o2_{b['code']}")
    with o2:
        conscious = st.selectbox("Consciousness — ACVPU (Alert=0, CVPU=+3)", ["Alert", "Confusion / Voice / Pain / Unresponsive (+3)"], index=0, key=f"acvpu_{b['code']}")

    news2_val, single_red = calculate_news2(b["rr"], b["spo2"], b["sbp"], b["hr"], b["temp"], on_oxygen=on_o2, consciousness=conscious)
    pred_cls, probs, shock_idx, inf_ms = predict_deterioration(b["hr"], b["spo2"], b["rr"], b["sbp"], b["temp"])
    sepsis_pct = (probs[1] + probs[2]) * 100.0
    shock_pct = probs[2] * 100.0
    tier = evaluate_escalation_tier(news2_val, single_red, probs, sensor_fault=False)

    if tier == "CRITICAL":
        if lang == "සිංහල":
            banner_t = f"අවදානම් රෝගී පිරිහීමේ අනතුරු ඇඟවීම — {b['code']} (NEWS2: {news2_val}/20 | ML අවදානම: {sepsis_pct:.1f}%)"
            banner_b = "වහාම ඇඳ අසල හදිසි වෛද්‍ය කණ්ඩායම් (MET) තක්සේරුවක් ඉල්ලා සිටින්න."
        elif lang == "தமிழ்":
            banner_t = f"அவசர நோயாளி நிலைமை எச்சரிக்கை — {b['code']} (NEWS2: {news2_val}/20 | ML ஆபத்து: {sepsis_pct:.1f}%)"
            banner_b = "உடனடியாக படுக்கையருகே அவசர மருத்துவக் குழு (MET) மதிப்பீட்டைக் கோரவும்."
        else:
            banner_t = f"CRITICAL DETERIORATION ALERT — {b['code']} ({b['id']})"
            banner_b = f"NEWS2 = {news2_val} / 20 (Threshold >=7)  |  ML Combined Risk = {sepsis_pct:.1f}% (Critical Score: {shock_pct:.1f}%)  |  Request immediate bedside MET assessment."
        st.markdown(f'<div class="status-card status-red"><div class="status-title">{banner_t}</div><p class="status-body">{banner_b}</p></div>', unsafe_allow_html=True)
    elif tier == "WATCH":
        red_note = " | Single Red Parameter (+3) Triggered" if single_red else ""
        st.markdown(f'<div class="status-card status-amber"><div class="status-title">URGENT CLINICAL WATCH — {b["code"]} ({b["id"]})</div><p class="status-body">NEWS2 = {news2_val} / 20{red_note}  |  ML Combined Risk = {sepsis_pct:.1f}%  |  Increase bedside clinical observation frequency.</p></div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="status-card status-green"><div class="status-title">ROUTINE BASELINE — {b["code"]} ({b["id"]})</div><p class="status-body">NEWS2 = {news2_val} / 20  |  ML Combined Risk = {sepsis_pct:.1f}%  |  Continue standard ward observation protocol.</p></div>', unsafe_allow_html=True)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Heart Rate", f"{b['hr']} bpm", f"Shock Index: {shock_idx:.2f}")
    k2.metric("SpO2 (Scale 1)", f"{b['spo2']}%", f"Resp. Rate: {b['rr']} /min")
    k3.metric("Systolic BP & Temp", f"{b['sbp']} mmHg", f"Temp: {b['temp']:.1f} °C")
    k4.metric("NEWS2 (7-Param) / ML", f"{news2_val} / 20", f"ML: {sepsis_pct:.1f}% ({inf_ms:.1f} ms)")

    rng = np.random.default_rng(42)
    t_hrs = np.linspace(0, 6, 48)
    if b["trend"] == "deteriorating":
        hr_s = 76 + np.linspace(0, 42, 48) + rng.normal(0, 1.1, 48)
        sp_s = 98 - np.linspace(0, 7, 48) + rng.normal(0, 0.35, 48)
        hr_s[24] += 24
        hr_s[-1], sp_s[-1] = b["hr"], b["spo2"]
    elif b["trend"] == "watch":
        hr_s = 86 + np.linspace(0, 8, 48) + rng.normal(0, 1.0, 48)
        sp_s = 96 - np.linspace(0, 2, 48) + rng.normal(0, 0.3, 48)
        hr_s[-1], sp_s[-1] = b["hr"], b["spo2"]
    else:
        hr_s = 72 + 2.5 * np.sin(t_hrs) + rng.normal(0, 0.8, 48)
        sp_s = 98 + rng.normal(0, 0.25, 48)
        hr_s[-1], sp_s[-1] = b["hr"], b["spo2"]

    hr_plot = pd.Series(hr_s).rolling(3, min_periods=1).mean().to_numpy(copy=True) if smooth_on else np.array(hr_s, copy=True)
    hr_plot[-1] = hr_s[-1]

    ch1, ch2 = st.columns([1.65, 1.0])
    with ch1:
        st.markdown('<p class="section-label">Illustrative 6-Hour Vital Sign Trend</p>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6.8, 3.1), dpi=150)
        fig.patch.set_facecolor("#FFFFFF")
        ax.set_facecolor("#FFFFFF")
        ax.plot(t_hrs, hr_plot, color="#DC2626", linewidth=2.2, label="Heart Rate (bpm)")
        ax.plot(t_hrs, sp_s, color="#0284C7", linewidth=2.0, linestyle="--", label="SpO2 (%)")
        if tier == "CRITICAL":
            ax.axvspan(4.2, 6.0, color="#FEE2E2", alpha=0.55, label="High-Acuity Window")
        ax.set_xlabel("Simulated Hours", fontsize=9, color="#334155")
        ax.set_ylabel("Value", fontsize=9, color="#334155")
        ax.grid(True, linestyle=":", color="#CBD5E1", alpha=0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, fontsize=8.5, loc="upper left")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with ch2:
        st.markdown('<p class="section-label">Random Forest Class Scores (Uncalibrated)</p>', unsafe_allow_html=True)
        fig2, ax2 = plt.subplots(figsize=(4.4, 3.1), dpi=150)
        fig2.patch.set_facecolor("#FFFFFF")
        ax2.set_facecolor("#FFFFFF")
        labels = ["Stable", "Early Pre-Sepsis", "Critical Shock"]
        vals = [probs[0] * 100, probs[1] * 100, probs[2] * 100]
        clrs = ["#10B981", "#F59E0B", "#DC2626"]
        bars = ax2.barh(labels, vals, color=clrs, height=0.52)
        ax2.set_xlim(0, 114)
        ax2.set_xlabel("Model Score (%)", fontsize=9, color="#334155")
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.grid(axis="x", linestyle=":", color="#CBD5E1", alpha=0.7)
        for bar, v in zip(bars, vals):
            ax2.text(v + 2, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=9, fontweight="bold", color="#0F172A")
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

    st.markdown('<p class="section-label">Clinician Review Log (Session Audit Entry)</p>', unsafe_allow_html=True)
    with st.container(border=True):
        if not role_info["can_escalate"]:
            st.warning(f"Permission Denied (Read-Only Role): `{role_info['short_role']}` cannot log clinical escalation decisions. Authenticate as ICU Consultant or Ward Medical Officer.")
        else:
            default_note = (
                "Urgent bedside review requested per hospital deterioration protocol."
                if tier == "CRITICAL"
                else ("Increased ward observation scheduled." if tier == "WATCH" else "Routine baseline review completed.")
            )
            d1, d2 = st.columns([2.2, 1.0])
            with d1:
                note = st.text_input("Clinical Review Note", value=default_note, key=f"note_{b['code']}")
            with d2:
                st.write("")
                st.write("")
                b_col1, b_col2 = st.columns(2)
                if b_col1.button("Log Escalation", type="primary", use_container_width=True):
                    append_audit("CLINICAL_REVIEW", selected_role, b["id"], f"{b['code']} NEWS2={news2_val}/20 ML={sepsis_pct:.1f}% | {note}")
                    st.success("Logged to Session PDPA s.12 Accountability Ledger.")
                if b_col2.button("Log Override", use_container_width=True):
                    append_audit("CLINICAL_OVERRIDE", selected_role, b["id"], f"{b['code']} Override | {note}")
                    st.info("Clinical override logged.")

# ==============================================================================
# PAGE 2: HARDWARE BRIDGE (ARDUINO / BENCHTWIN)
# ==============================================================================
elif page == "2. Hardware Bridge (Arduino)":
    st.markdown("""
    <div class="page-header">
        <p class="page-title">Hardware Bridge — BenchTwin / Tinkercad Arduino Uno R3</p>
        <p class="page-sub">Manual Serial JSON import or aligned Pin A0–A4 sliders, fail-safe sensor fault suppression, and FHIR R4 Collection Bundle.</p>
    </div>
    """, unsafe_allow_html=True)

    col_in, col_out = st.columns([1.15, 1.0])
    json_valid = True
    json_error_msg = ""
    active_bed_label = "Bed-14"
    incoming_fault = False
    s_hr = s_spo2 = s_rr = s_sbp = s_temp = None

    with col_in:
        st.markdown('<p class="section-label">Simulated Bedside Sensor Inputs (Aligned to Arduino Uno R3)</p>', unsafe_allow_html=True)
        with st.container(border=True):
            use_json = st.toggle("Import 9600-Baud BenchTwin Serial JSON Packet", value=False)
            if use_json:
                raw_json = st.text_area(
                    "Paste Serial JSON Frame from BenchTwin / Tinkercad:",
                    value='{"bed":"Bed-14","hr":118,"spo2":91,"rr":23,"sbp":104,"temp":37.8,"sensor_fault":false}',
                    height=95,
                )
                try:
                    pkt_in = json.loads(raw_json)
                    required_keys = ["hr", "spo2", "rr", "sbp", "temp"]
                    missing_k = [k for k in required_keys if k not in pkt_in]
                    if missing_k:
                        raise ValueError(f"Missing required sensor fields: {', '.join(missing_k)}")
                    s_hr = int(pkt_in["hr"])
                    s_spo2 = int(pkt_in["spo2"])
                    s_rr = int(pkt_in["rr"])
                    s_sbp = int(pkt_in["sbp"])
                    s_temp = float(pkt_in["temp"])
                    active_bed_label = str(pkt_in.get("bed", "Bed-14"))
                    incoming_fault = bool(pkt_in.get("sensor_fault", False))
                    st.success(f"Parsed Serial JSON frame for `{active_bed_label}`.")
                except Exception as exc:
                    json_valid = False
                    json_error_msg = str(exc)
                    st.error(f"Invalid or incomplete JSON frame ({exc}). Clinical scoring suppressed.")
            else:
                s_hr = st.slider("Pin A1 — Heart Rate (bpm)", 45, 155, 118)
                s_spo2 = st.slider("Pin A2 — SpO2 Saturation (%)", 82, 100, 91)
                s_rr = st.slider("Pin A3 — Respiratory Rate (/min)", 8, 34, 23)
                s_sbp = st.slider("Pin A4 — Systolic BP (mmHg)", 75, 165, 104)
                s_temp = st.slider("Pin A0 — TMP36 Simulated Temp (°C)", 28.0, 44.0, 37.8, 0.1)

            hw_o2 = st.checkbox("Supplemental Oxygen (+2 NEWS2)", value=False, key="hw_o2")
            hw_acvpu = st.selectbox("Consciousness (ACVPU)", ["Alert", "CVPU (+3)"], index=0, key="hw_acvpu")

    out_of_bounds = False
    if json_valid:
        out_of_bounds = (
            s_temp < 30.0 or s_temp > 43.0
            or s_hr < 30 or s_hr > 220
            or s_spo2 < 50 or s_spo2 > 100
            or s_rr < 4 or s_rr > 50
            or s_sbp < 50 or s_sbp > 250
        )
    hw_fault = (not json_valid) or incoming_fault or out_of_bounds

    if hw_fault:
        hw_news2, hw_single_red = None, False
        hw_cls, hw_probs, hw_si, hw_ms, hw_risk = None, None, None, None, None
        hw_tier = "FAULT"
    else:
        hw_news2, hw_single_red = calculate_news2(s_rr, s_spo2, s_sbp, s_hr, s_temp, on_oxygen=hw_o2, consciousness=hw_acvpu)
        hw_cls, hw_probs, hw_si, hw_ms = predict_deterioration(s_hr, s_spo2, s_rr, s_sbp, s_temp)
        hw_risk = (hw_probs[1] + hw_probs[2]) * 100.0
        hw_tier = evaluate_escalation_tier(hw_news2, hw_single_red, hw_probs, sensor_fault=False)

    with col_out:
        st.markdown('<p class="section-label">Edge Decision Output & Actuator State</p>', unsafe_allow_html=True)
        with st.container(border=True):
            if hw_tier == "FAULT":
                reason = json_error_msg if not json_valid else "Sensor out of valid bounds (TMP36 <30°C / >43°C or physiological range fault)"
                st.error(f"TMP36 / SENSOR HARDWARE FAULT — {reason}. Pin D11 Buzzer 2400 Hz Fault Alarm Active. Clinical scoring suppressed.")
                m1, m2 = st.columns(2)
                m1.metric("Computed NEWS2", "SUPPRESSED", "Sensor Fault")
                m2.metric("ML Risk Score", "SUPPRESSED", "Inspect Sensor Lead")
            else:
                if hw_tier == "CRITICAL":
                    st.error("CRITICAL ALERT — Pin D10 Red LED HIGH + Pin D11 Piezo Buzzer 1800 Hz.")
                elif hw_tier == "WATCH":
                    st.warning("URGENT WATCH — Pin D9 Yellow LED HIGH.")
                else:
                    st.success("ROUTINE BASELINE — Pin D8 Green LED HIGH.")
                m1, m2 = st.columns(2)
                m1.metric("Computed NEWS2 (7-Param)", f"{hw_news2} / 20", f"Shock Index: {hw_si:.2f}")
                m2.metric("ML Combined Risk", f"{hw_risk:.1f}%", f"predict_proba: {hw_ms:.1f} ms")

            packet = {
                "bed": active_bed_label,
                "hr": s_hr, "spo2": s_spo2, "rr": s_rr, "sbp": s_sbp,
                "temp": round(s_temp, 1) if s_temp is not None else None,
                "news2": hw_news2 if hw_news2 is not None else -1,
                "sensor_fault": hw_fault,
            }
            st.caption("9600-Baud Serial JSON Frame:")
            st.code(json.dumps(packet), language="json")

    st.markdown('<p class="section-label">BenchTwin 3D Circuit Simulation & Aligned Pinout</p>', unsafe_allow_html=True)
    b1, b2 = st.columns([1.3, 1.0])
    with b1:
        if os.path.exists(BENCHTWIN_IMG):
            st.image(BENCHTWIN_IMG, caption="BenchTwin 3D Arduino Uno R3 Circuit (13 Parts, 26 Wires; Simulated Potentiometers + TMP36 + LEDs/Buzzer)", use_container_width=True)
    with b2:
        st.dataframe(pd.DataFrame([
            {"Pin": "A0", "Component": "TMP36 Temp Sensor", "Range / Function": "Simulated Temp (~0.49°C ADC step; Fault <30/>43°C)"},
            {"Pin": "A1", "Component": "Potentiometer 1", "Range / Function": "Heart Rate (45–155 bpm)"},
            {"Pin": "A2", "Component": "Potentiometer 2", "Range / Function": "SpO2 (82–100%)"},
            {"Pin": "A3", "Component": "Potentiometer 3", "Range / Function": "Resp. Rate (8–34 /min)"},
            {"Pin": "A4", "Component": "Potentiometer 4", "Range / Function": "Systolic BP (75–165 mmHg)"},
            {"Pin": "D8–D10", "Component": "Green / Yellow / Red LED", "Range / Function": "Routine / Watch / Critical Tier"},
            {"Pin": "D11", "Component": "Piezo Buzzer", "Range / Function": "1800 Hz Critical / 2400 Hz Fault"},
        ]), use_container_width=True, hide_index=True)

    with st.expander("View HL7 FHIR R4 Collection Bundle (LOINC & SNOMED CT Coded)"):
        tz_now = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=5, minutes=30))).isoformat(timespec="seconds")
        if hw_fault:
            fhir_bundle = {
                "resourceType": "Bundle",
                "type": "collection",
                "timestamp": tz_now,
                "entry": [
                    {
                        "resource": {
                            "resourceType": "Flag",
                            "status": "active",
                            "code": {"text": f"Sensor Hardware Fault — Clinical scoring suppressed for {active_bed_label}"},
                            "subject": {"reference": "Patient/ANON-PT-4402"},
                        }
                    }
                ],
            }
        else:
            vital_cat = [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/observation-category", "code": "vital-signs", "display": "Vital Signs"}]}]
            obs_defs = [
                ([{"system": "http://loinc.org", "code": "8867-4", "display": "Heart rate"}], s_hr, "beats/minute", "/min"),
                ([{"system": "http://loinc.org", "code": "2708-6", "display": "Oxygen saturation in Arterial blood"}, {"system": "http://loinc.org", "code": "59408-5", "display": "Oxygen saturation in Arterial blood by Pulse oximetry"}], s_spo2, "%", "%"),
                ([{"system": "http://loinc.org", "code": "9279-1", "display": "Respiratory rate"}], s_rr, "breaths/minute", "/min"),
                ([{"system": "http://loinc.org", "code": "8480-6", "display": "Systolic blood pressure"}], s_sbp, "mmHg", "mm[Hg]"),
                ([{"system": "http://loinc.org", "code": "8310-5", "display": "Body temperature"}], round(s_temp, 1), "C", "Cel"),
            ]
            entries = [
                {
                    "resource": {
                        "resourceType": "Observation",
                        "status": "final",
                        "category": vital_cat,
                        "code": {"coding": coding},
                        "subject": {"reference": "Patient/ANON-PT-4402"},
                        "effectiveDateTime": tz_now,
                        "valueQuantity": {"value": val, "unit": unit, "system": "http://unitsofmeasure.org", "code": ucum},
                    }
                }
                for coding, val, unit, ucum in obs_defs
            ]
            entries.append({
                "resource": {
                    "resourceType": "Observation",
                    "status": "final",
                    "code": {"coding": [{"system": "http://snomed.info/sct", "code": "1104051000000101", "display": "Royal College of Physicians NEWS2 total score"}]},
                    "subject": {"reference": "Patient/ANON-PT-4402"},
                    "effectiveDateTime": tz_now,
                    "valueInteger": hw_news2,
                }
            })
            entries.append({
                "resource": {
                    "resourceType": "Flag",
                    "status": "active",
                    "code": {"text": f"SepsisGuard Escalation Tier: {hw_tier} | ML Score: {hw_risk:.1f}%"},
                    "subject": {"reference": "Patient/ANON-PT-4402"},
                }
            })
            fhir_bundle = {
                "resourceType": "Bundle",
                "type": "collection",
                "timestamp": tz_now,
                "entry": entries,
            }
        st.json(fhir_bundle)

    with st.expander("View Arduino Uno R3 C++ Firmware (tinkercad_sepsis_bedside_patch.ino)"):
        if os.path.exists(INO_PATH):
            with open(INO_PATH, "r", encoding="utf-8") as ino:
                st.code(ino.read(), language="cpp")

# ==============================================================================
# PAGE 3: ML MODEL PERFORMANCE
# ==============================================================================
elif page == "3. ML Model Performance":
    st.markdown("""
    <div class="page-header">
        <p class="page-title">Machine Learning Model Performance</p>
        <p class="page-sub">Non-circular 6-feature Random Forest benchmarked against Gradient Boosting, Logistic Regression, and NEWS2-only rules.</p>
    </div>
    """, unsafe_allow_html=True)

    st.info(
        "Dataset Transparency: Trained on N = 2,500 synthetic clinical vital-signs records "
        "(62.96% Stable [1,574], 22.00% Early Pre-Sepsis [550], 15.04% Critical Shock [376]). "
        "`news2_reference_score` is excluded from model inputs X. Note: Critical-class holdout recall is 89.33% (67/75; 8 missed critical cases), "
        "probabilities from `predict_proba()` are uncalibrated, and Gini weights reflect global importance rather than patient-level explanations."
    )

    rf_acc = ml_bundle.get("test_accuracy", 0.966) * 100.0
    rf_f1 = ml_bundle.get("macro_f1", 0.9472)
    rf_cv = ml_bundle.get("cv_mean", 0.9712) * 100.0
    rf_auc = ml_bundle.get("roc_auc", 0.9691)
    n2_acc = ml_bundle.get("news2_baseline_acc", 0.846) * 100.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Random Forest Accuracy", f"{rf_acc:.2f}%", f"Macro F1: {rf_f1:.4f}")
    m2.metric("5-Fold CV (Full Dataset)", f"{rf_cv:.2f}%", "Stratified 5-Fold")
    m3.metric("Multi-Class ROC-AUC", f"{rf_auc:.4f}", "6 Non-Circular Features")
    m4.metric("NEWS2-Only Comparator", f"{n2_acc:.2f}%", f"+{rf_acc - n2_acc:.1f} pp (Synthetic)")

    st.markdown('<p class="section-label">Model Benchmark Table (N = 500 Held-Out Test Split)</p>', unsafe_allow_html=True)
    if df_benchmarks is not None:
        st.dataframe(df_benchmarks, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<p class="section-label">Confusion Matrix (N = 500 | Critical Recall 89.3%)</p>', unsafe_allow_html=True)
        if df_vitals is not None:
            feats = ml_bundle.get("feature_cols", ["heart_rate_bpm", "spo2_pct", "respiratory_rate", "systolic_bp_mmhg", "temperature_c", "shock_index"])
            _, X_te, _, y_te = train_test_split(df_vitals[feats], df_vitals["sepsis_risk_class"], test_size=0.20, random_state=42, stratify=df_vitals["sepsis_risk_class"])
            cm = confusion_matrix(y_te, ml_bundle["model"].predict(X_te))
            fig_cm, ax_cm = plt.subplots(figsize=(5.2, 3.6), dpi=150)
            fig_cm.patch.set_facecolor("#FFFFFF")
            ax_cm.imshow(cm, cmap="Blues")
            ax_cm.set_xticks([0, 1, 2]); ax_cm.set_yticks([0, 1, 2])
            ax_cm.set_xticklabels(["Stable", "Pre-Sepsis", "Shock"], fontsize=8.5)
            ax_cm.set_yticklabels(["Stable", "Pre-Sepsis", "Shock"], fontsize=8.5)
            ax_cm.set_xlabel("Predicted", fontsize=9); ax_cm.set_ylabel("Actual", fontsize=9)
            for i in range(3):
                for j in range(3):
                    ax_cm.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > 100 else "#0F172A", fontweight="bold", fontsize=11)
            plt.tight_layout()
            st.pyplot(fig_cm)
            plt.close(fig_cm)

    with c2:
        st.markdown('<p class="section-label">Global Feature Importance (Gini Weights)</p>', unsafe_allow_html=True)
        imp = ml_bundle["feature_importances"]
        names = list(imp.keys())
        vals = [imp[k] for k in names]
        order = np.argsort(vals)
        fig_fi, ax_fi = plt.subplots(figsize=(5.2, 3.6), dpi=150)
        fig_fi.patch.set_facecolor("#FFFFFF")
        ax_fi.barh([names[i] for i in order], [vals[i] for i in order], color="#0F766E")
        ax_fi.set_xlabel("Global Relative Importance (Not Patient-Level)", fontsize=8.5)
        ax_fi.spines["top"].set_visible(False)
        ax_fi.spines["right"].set_visible(False)
        ax_fi.grid(axis="x", linestyle=":", color="#CBD5E1", alpha=0.7)
        plt.tight_layout()
        st.pyplot(fig_fi)
        plt.close(fig_fi)

    if os.path.exists(EXCEL_PATH):
        with open(EXCEL_PATH, "rb") as xf:
            st.download_button(
                "Download Full 3-Sheet Excel ML Workbook (.xlsx)",
                data=xf.read(),
                file_name="Suwa_Setha_ML_Vitals_Dataset.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )

# ==============================================================================
# PAGE 4: SECURITY & PDPA AUDIT
# ==============================================================================
else:
    st.markdown("""
    <div class="page-header">
        <p class="page-title">Security & Sri Lanka PDPA Governance Audit</p>
        <p class="page-sub">Prospective alignment to PDPA No. 9 of 2022 (as amended by Act No. 22 of 2025; Gazette 2498/16 Parts I & III commencing 1 Jan 2027).</p>
    </div>
    """, unsafe_allow_html=True)

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Special Category & Min.", "PDPA s.5(b) & s.7", "Schedule II (s.56)")
    p2.metric("Security & Accountability", "PDPA s.10 & s.12", "HMAC-SHA256 Session Chain")
    p3.metric("DPO, Breach & DPIA", "s.20 / s.23 / s.24–25", "Amended Act No. 22/2025")
    p4.metric("Commencement & Transfer", "1 Jan 2027 (Gaz. 2498/16)", "PDPA s.26 & s.9 Policy")

    st.markdown('<p class="section-label">Session-Isolated Cryptographic Audit Ledger (Cloud Demo)</p>', unsafe_allow_html=True)
    st.caption("Cloud deployment isolates each visitor's ledger in session memory with signed JSON download; production hospital deployment writes to an immutable PostgreSQL WORM database.")
    st.dataframe(
        pd.DataFrame(st.session_state.audit_log)[["index", "timestamp", "action", "user", "patient_id", "details", "hmac_sig"]],
        use_container_width=True,
        hide_index=True,
    )

    b1, b2, b3, b4 = st.columns(4)
    if b1.button("Verify Integrity", type="primary", use_container_width=True):
        ok, msg = verify_ledger()
        st.success(msg) if ok else st.error(msg)

    if b2.button("Simulate Tamper (TC-06b)", use_container_width=True):
        if not role_info["can_manage_audit"]:
            st.error(f"Permission Denied (Read-Only Role): `{role_info['short_role']}` cannot modify ledger controls.")
        elif len(st.session_state.audit_log) > 1:
            st.session_state.audit_log[1]["details"] = "TAMPERED_PAYLOAD_UNAUTHORIZED_EDIT"
            _, msg_t = verify_ledger()
            st.error(f"TC-06b Tamper Alarm: {msg_t}")

    if b3.button("Reset Demo Ledger", use_container_width=True):
        if not role_info["can_manage_audit"]:
            st.error(f"Permission Denied (Read-Only Role): `{role_info['short_role']}` cannot reset the ledger.")
        else:
            reset_demo_ledger()
            st.info("Reinitialized clean demonstration ledger.")

    if b4.button("Export Ledger (JSON)", use_container_width=True):
        if not role_info["can_manage_audit"]:
            st.error(f"Permission Denied (Read-Only Role): `{role_info['short_role']}` cannot export audit logs.")
        else:
            ok_exp, msg_exp = verify_ledger()
            if not ok_exp:
                st.error(f"Export Blocked — Integrity check failed: {msg_exp}")
            else:
                st.download_button(
                    "Download Verified JSON",
                    data=json.dumps(st.session_state.audit_log, indent=2),
                    file_name=f"sepsisguard_audit_{datetime.date.today()}.json",
                    mime="application/json",
                )

    with st.expander("Illustrative Identifier Minimisation Demonstration (PDPA s.7 / HIPAA Safe Harbor Benchmark)"):
        sanitized_payload, safe_harbor_df = strip_safe_harbor_18_identifiers(SAMPLE_RAW_ADMISSION, "ANON-PT-4402")
        st.caption(f"Demonstrates `strip_safe_harbor_18_identifiers()` on a sample admission record -> `{sanitized_payload['1. Full Name']}` | MRN: `{sanitized_payload['8. Medical Record No.']}` (Illustrative PoC only; not certified anonymisation).")
        st.dataframe(safe_harbor_df, use_container_width=True, hide_index=True)

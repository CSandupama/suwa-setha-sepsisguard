# Suwa Setha SepsisGuard — Cloud Prototype

Inpatient Ward Deterioration Risk Classification & Monitoring Prototype (Academic Synthetic Demonstration).

## Features
- **7-Parameter UK RCP NEWS2 (Scale 1, max 20)** including Supplemental Oxygen (+2), ACVPU (+3), and Single Red Parameter escalation.
- **SHA-256 Checksum-Verified Random Forest** (6 non-circular synthetic vital features, fail-closed load verification).
- **Hardware Bridge:** BenchTwin / Tinkercad Arduino Uno R3 Serial JSON import with fail-safe sensor fault suppression and valid **HL7 FHIR R4 Collection Bundle** (LOINC & SNOMED CT coded).
- **Governance & Security:** Application-level 4-Role PBKDF2-SHA256 RBAC (secrets injected via `st.secrets`), HMAC-SHA256 hash-chained audit ledger (`TC-06b` tamper check), and illustrative Sri Lanka PDPA No. 9 of 2022 (as amended by Act No. 22 of 2025) s.7 minimisation demo.

> **Disclaimer:** Trained strictly on synthetic clinical vital-signs data for academic demonstration. Not a certified clinical diagnostic device.

## Streamlit Community Cloud Secrets Setup
Configure `.streamlit/secrets.toml` (or Streamlit Cloud App Settings -> Secrets):
```toml
SEPSISGUARD_HMAC_KEY = "replace-with-strong-random-hex-secret"

[roles]
icu = "your-icu-passcode"
wmo = "your-wmo-passcode"
nurse = "your-nurse-passcode"
auditor = "your-auditor-passcode"
```

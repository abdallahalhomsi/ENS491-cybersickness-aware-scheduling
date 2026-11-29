
from pathlib import Path
from zipfile import ZipFile
import re

import pandas as pd

ARCHIVE = (
    Path.home()
    / "Desktop/Grad/DENSE FMS"
    / "2025_Cybersickness_dataset-main.zip"
)

OUT = Path("results/tables")
OUT.mkdir(parents=True, exist_ok=True)

rows = []

with ZipFile(ARCHIVE) as archive:
    files = sorted(
        name for name in archive.namelist()
        if "/Dataset/" in name
        and name.lower().endswith(".csv")
    )

    for filename in files:
        basename = Path(filename).name
        match = re.match(r"PA[0-9]+", basename, re.I)

        if not match:
            raise ValueError(basename)

        with archive.open(filename) as handle:
            df = pd.read_csv(handle, header=None)

        gender = (
            df.iloc[:, 8]
            .dropna()
            .astype(str)
            .str.lower()
            .str.strip()
            .mode()
        )

        age = pd.to_numeric(
            df.iloc[:, 10], errors="coerce"
        ).median()

        mssq = pd.to_numeric(
            df.iloc[:, 9], errors="coerce"
        ).median()

        rows.append({
            "file": basename,
            "filename_id": match.group().upper(),
            "gender": (
                gender.iloc[0]
                if not gender.empty else "unknown"
            ),
            "age": age,
            "mssq": mssq,
        })

data = pd.DataFrame(rows)

# Provisional identity grouping.
# Do not treat this as verified participant identity.
data["candidate_identity"] = (
    data["filename_id"].astype(str)
    + "|"
    + data["gender"].astype(str)
    + "|"
    + data["age"].round(3).astype(str)
    + "|"
    + data["mssq"].round(3).astype(str)
)

# Check whether demographic profiles occur under
# multiple filename identifiers.
data["demographic_signature"] = (
    data["gender"].astype(str)
    + "|"
    + data["age"].round(3).astype(str)
    + "|"
    + data["mssq"].round(3).astype(str)
)

identity_summary = data.groupby(
    "candidate_identity"
).agg(
    recordings=("file", "size"),
    filename_id=("filename_id", "first"),
).reset_index()

cross_id = data.groupby(
    "demographic_signature"
)["filename_id"].nunique()

print("=== IDENTITY AUDIT ===")
print("Recordings:", len(data))
print(
    "Distinct filename IDs:",
    data.filename_id.nunique()
)
print(
    "Candidate identities:",
    data.candidate_identity.nunique()
)
print(
    "Candidates with multiple recordings:",
    int((identity_summary.recordings > 1).sum())
)
print(
    "Demographic signatures shared across IDs:",
    int((cross_id > 1).sum())
)

print("\n=== CANDIDATE GROUP SIZES ===")
print(
    identity_summary.recordings.describe()
    .round(2).to_string()
)

print("\n=== PA14 RECONSTRUCTION ===")
print(
    data[data.filename_id == "PA14"]
    .sort_values("candidate_identity")
    .to_string(index=False)
)

print("\n=== SHARED DEMOGRAPHIC SIGNATURES ===")
print(
    cross_id[cross_id > 1]
    .sort_values(ascending=False)
    .head(15)
    .to_string()
)

data.to_csv(
    OUT / "dense_fms_identity_audit.csv",
    index=False,
)

print("\nSaved: results/tables/dense_fms_identity_audit.csv")

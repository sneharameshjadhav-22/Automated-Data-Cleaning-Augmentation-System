import os
import uuid
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from app import cleaning, transform, augment, utils, report_utils

# -------------------------------
# DIRECTORY SETUP
# -------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "app", "uploads")
EXPORT_DIR = os.path.join(BASE_DIR, "app", "exports")
REPORT_DIR = os.path.join(BASE_DIR, "app", "reports")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(EXPORT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

# -------------------------------
# CREATE FASTAPI APP FIRST
# -------------------------------
app = FastAPI(title="AutoDataCleaner API", version="1.0")

# -------------------------------
# ENABLE CORS (MUST BE AFTER app = FastAPI)
# -------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],   # React frontend
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------------
# CLEAN OPTIONS MODEL
# -------------------------------
class CleanOptions(BaseModel):
    impute_numeric: str = "median"
    impute_categorical: str = "most_frequent"
    outlier_strategy: str = "iqr"
    scaling: Optional[str] = None
    encode: Optional[str] = "auto"
    apply_smote: bool = False
    smote_target: Optional[str] = None
    sample_seed: Optional[int] = 42


# -------------------------------
# API: UPLOAD FILE
# -------------------------------
@app.post("/api/upload")
async def upload_csv(file: UploadFile = File(...)):
    if not file.filename.endswith((".csv", ".xlsx", ".txt", ".tsv", ".json", ".parquet", ".feather")):
        raise HTTPException(
            status_code=400,
            detail="Allowed formats: CSV, TXT, TSV, XLSX, JSON, PARQUET, FEATHER."
        )

    file_id = str(uuid.uuid4())
    ext = os.path.splitext(file.filename)[1]
    save_path = os.path.join(UPLOAD_DIR, f"{file_id}{ext}")

    with open(save_path, "wb") as f:
        f.write(await file.read())

    df = utils.load_dataframe(save_path)
    summary = utils.summarize_dataframe(df)

    return {
        "file_id": file_id,
        "filename": file.filename,
        "summary": summary
    }


# -------------------------------
# API: CLEAN & TRANSFORM
# -------------------------------
@app.post("/api/clean")
async def clean_data(file_id: str, options: CleanOptions):
    input_file = utils.find_uploaded_file(UPLOAD_DIR, file_id)
    if not input_file:
        raise HTTPException(status_code=404, detail="File not found.")

    df = utils.load_dataframe(input_file)
    pre_summary = utils.summarize_dataframe(df)

    df1, log1 = cleaning.basic_clean(
        df,
        impute_numeric=options.impute_numeric,
        impute_categorical=options.impute_categorical
    )

    df2, log2 = transform.apply_transformations(
        df1,
        outlier_strategy=options.outlier_strategy,
        scaling=options.scaling,
        encode=options.encode
    )

    log3 = {}
    if options.apply_smote:
        if not options.smote_target:
            raise HTTPException(status_code=400, detail="smote_target required for SMOTE.")
        df2, log3 = augment.apply_smote(
            df2,
            target_col=options.smote_target,
            random_state=options.sample_seed
        )

    cleaned_path = os.path.join(EXPORT_DIR, f"{file_id}_cleaned.csv")
    df2.to_csv(cleaned_path, index=False)

    report = report_utils.generate_report(
        file_id,
        original_summary=pre_summary,
        cleaned_summary=utils.summarize_dataframe(df2),
        steps_log={**log1, **log2, **log3}
    )

    report_path = os.path.join(REPORT_DIR, f"{file_id}_report.json")
    report_utils.save_report(report, report_path)

    return {
        "file_id": file_id,
        "cleaned_csv": f"/api/download/{file_id}/cleaned",
        "report": f"/api/download/{file_id}/report",
        "steps": report["steps"]
    }


# -------------------------------
# API: DOWNLOAD CLEANED FILE
# -------------------------------
@app.get("/api/download/{file_id}/cleaned")
def download_cleaned(file_id: str):
    path = os.path.join(EXPORT_DIR, f"{file_id}_cleaned.csv")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Cleaned file does not exist.")
    return FileResponse(path, filename=f"{file_id}_cleaned.csv")


# -------------------------------
# API: DOWNLOAD REPORT
# -------------------------------
@app.get("/api/download/{file_id}/report")
def download_report(file_id: str):
    path = os.path.join(REPORT_DIR, f"{file_id}_report.json")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Report does not exist.")
    return FileResponse(path, filename=f"{file_id}_report.json")

import json
from typing import Dict

def generate_report(file_id: str, original_summary: Dict, cleaned_summary: Dict, steps_log: Dict) -> Dict:
    return {
        "file_id": file_id,
        "original_summary": original_summary,
        "cleaned_summary": cleaned_summary,
        "steps": steps_log
    }

def save_report(report: Dict, path: str):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

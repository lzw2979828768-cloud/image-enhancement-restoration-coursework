"""Execute the new notebook in a fresh kernel; preserve source and old notebooks."""
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import os
import json
import traceback
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / "notebooks/02_handwriting_edge_models.ipynb"
stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
run = ROOT / "results/experiments" / (stamp + "_img_1_2_edge_models")
run.mkdir(parents=True)
os.environ["HANDWRITING_EDGE_RUN_DIR"] = str(run)
notebook = nbformat.read(source, as_version=4)
destination = run / source.name
try:
    NotebookClient(notebook, timeout=300, kernel_name="python3",
                   resources={"metadata": {"path": str(ROOT)}}).execute()
except Exception:
    manifest_path = run / "manifest.json"
    record = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    record.update(status="failed", finished=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat())
    manifest_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    (run / "run.log").write_text(traceback.format_exc(), encoding="utf-8")
    raise
finally:
    nbformat.write(notebook, destination)
    print(destination)
print("Fresh-kernel execution completed.")

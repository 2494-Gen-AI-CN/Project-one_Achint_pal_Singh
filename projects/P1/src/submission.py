"""Portable reading/verification of genuine saved research results."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
from IPython.display import display, Image as DisplayImage

_project = None


def load_evidence(project):
    global _project
    _project = Path(project)
    return json.loads((_project / "assets/results.json").read_text(encoding="utf8"))


def figure(name):
    path = _project / "assets" / name
    if not path.is_file(): raise FileNotFoundError(path)
    display(DisplayImage(filename=str(path)))


def metrics_table(data):
    lines=["| Metric | Train | Validation | Historical test |", "|---|---:|---:|---:|"]
    for key in ["accuracy","balanced_accuracy","precision","recall","f1","specificity","roc_auc","pr_auc","false_positives","false_negatives"]:
        lines.append("| "+key+" | "+" | ".join(f"{data['metrics'][s][key]:.6g}" for s in ["train","validation","test"])+" |")
    return "\n".join(lines)


def training_table():
    return """| Setting | Global adaptation | Local head |
|---|---|---|
| Adam LR | 0.000003 | 0.001 |
| Batch | 8 | 16 |
| Completed / best epoch | 6 / 6 | 7 / 4 |
| Patience | 2 | 3 |
| Objective | BCE + L2 | bag BCE + 0.5 masked patch BCE + L2 |
| Encoder | upper40 eligible, BN frozen | frozen |
| Seed | 42 | 42 |"""


def verify_metrics(project, data):
    from .metrics import classification_report
    with (Path(project)/"assets/predictions.csv").open(encoding="utf8") as f:
        rows=list(csv.DictReader(f))
    for split in ["train","validation","test"]:
        selected=[r for r in rows if r["split"]==split]
        report=classification_report([int(r["label"]) for r in selected],
            [float(r["score"]) for r in selected],data["threshold"])
        for key in ["accuracy","balanced_accuracy","precision","recall","f1","specificity","roc_auc","pr_auc"]:
            if abs(report[key]-data["metrics"][split][key])>1e-10: raise ValueError("Metric mismatch: "+split+"/"+key)
    print("Saved prediction metrics independently verified; no model/test inference.")


def infer(project, checkpoint):
    from .models import tensorflow
    from .preprocessing import local_patches
    project=Path(project)
    info=json.loads((project/"assets/results.json").read_text())
    if hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()!=info["selected_model"]["sha256"]:
        raise ValueError("Checkpoint differs from the measured selected model")
    image=project/"assets/demo_input.jpg"
    # This permitted demo copy is re-encoded; its own bytes are hashed for preparation.
    views,_,full=local_patches({"path":str(image),"sha256":hashlib.sha256(image.read_bytes()).hexdigest()},include_global=True)
    tf=tensorflow();model=tf.keras.models.load_model(checkpoint,compile=False)
    return float(np.asarray(model({"full_rgb":full[None],"local_rgb":views[None]},training=False)).reshape(-1)[0])

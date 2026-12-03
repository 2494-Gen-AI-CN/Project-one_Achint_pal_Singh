"""Optional historical scratch-CNN experiment, disabled by the notebook default."""
from pathlib import Path
import json
import numpy as np
from .data import prepare_public_data
from .models import tensorflow, scratch_cnn
from .metrics import classification_report


def run_historical_scratch(output):
    """New explicit run of the old320cohort, not reproduction of selected fusion."""
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    parts, receipt=prepare_public_data(output/"data")
    tf=tensorflow();records=[];models=[]
    for dropout in [0.0,0.4]:
        model=scratch_cnn(dropout)
        h=model.fit(parts["train"]["x"],parts["train"]["y"],
            validation_data=(parts["validation"]["x"],parts["validation"]["y"]),
            epochs=6,batch_size=16,callbacks=[tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",patience=2,restore_best_weights=True)],verbose=2).history
        scores=np.asarray(model(parts["validation"]["x"],training=False)).reshape(-1)
        report=classification_report(parts["validation"]["y"],scores)
        records.append(dict(dropout=dropout,history=h,validation=report));models.append(model)
    index=max(range(2),key=lambda i:(records[i]["validation"]["balanced_accuracy"],-min(records[i]["history"]["val_loss"]),-i))
    # Test is accessed only after choosing the model; never tune on these results.
    selected=models[index];scores=np.asarray(selected(parts["test"]["x"],training=False)).reshape(-1)
    result=dict(scope="new historical320scratch comparison; not selected fusion",candidates=records,
        selected=index,test=classification_report(parts["test"]["y"],scores))
    selected.save(output/"scratch_model.keras")
    (output/"result.json").write_text(json.dumps(result,indent=2))
    return result

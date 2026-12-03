# HydraGrid AI — Neural Network Families

HydraGrid studies whether a CNN can distinguish conductor photographs with publisher-marked visible issues from photographs without those marks. Intended users are utility inspection-image reviewers. Outputs support human review; they do not determine electrical safety, severity, outage probability or maintenance action.

## Submission

- `HydraGrid_P1.ipynb`: the complete technical walkthrough, adapted for portable public evidence replay. It preserves original recorded outputs, charts, histories, model summary and evaluation. Default execution performs no training or data download.
- `HydraGrid_Presentation.pptx`: the curated 10-slide showcase deck.
- `src/`: architecture, preprocessing, metric verification and optional historical baseline training.
- `assets/`: only the numerical evidence and permitted visuals required by the notebook.
- `model/README.md`: trained-checkpoint exclusion and authorized local inference instructions.

## Dataset and attribution

The condition cohort is **CableInspect-AD, Hydro-Québec/IREQ and Mila**: [utility source](https://www.hydroquebec.com/documents-data/open-data/images-defects-electrical-conductor/), [original project](https://mila-iqia.github.io/cableinspect-ad/). Of 4,798 source photos, 82 invalid-box frames were excluded, leaving 4,716 eligible photos.

| Split | Physical specimen | No issue marked (0) | Issue marked (1) | Total |
|---|---|---:|---:|---:|
| Training | Cable 1 | 893 | 1,104 | 1,997 |
| Validation | Cable 2 | 743 | 814 | 1,557 |
| Historical test | Cable 3 | 523 | 639 | 1,162 |

Labels are publisher appearance annotations, not independently certified health. Seven overlapping categories are merged into a binary label: broken strand, welded strand, bent strand, long scratch, crushed, spaced strand and deposit. Three physical specimens and correlated frames limit independence. Entire cables remain in separate splits; recorded byte/RGB identities have no cross-split exact matches. Perceptual screening is not exhaustive duplicate clearance.

The broader retained collection contains 10,219 files: CableInspect-AD 4,798; [PD-Defect](https://doi.org/10.6084/m9.figshare.34329402) 1,781; [TTPLA](https://github.com/r3ab/ttpla_dataset) 1,227; [GridNet HD](https://huggingface.co/datasets/heig-vd-geo/GridNet-HD) 1,008; [TIC](https://github.com/Elizbellou/Powerline-TIC-Dataset-and-Detection-Models) 873; [VEPL](https://zenodo.org/records/7800234) 532. Other sources supply presence/segmentation context and were not substituted as cable-condition labels. Neither the collection nor any raw dataset is uploaded here.

## Preprocessing and architectures

Original condition photos are 1920×1080 RGB. File checks, EXIF correction, RGB conversion and aspect-preserving black letterboxing precede inference. Current global input is 224×224; four pixel-located native 512×512 windows are resized to 224×224. The fixed neutral-band locator assumes the green laboratory background and is not validated as a field detector. MobileNet rescales raw 0–255 pixels internally using `x/127.5 − 1`.

The original scratch CNN uses 96×96 inputs, `x/255`, Conv16/ReLU/pool, Conv32/ReLU/pool, Flatten, Dense32/ReLU, dropout and a sigmoid output (594,977 parameters). Its controlled dropout comparison showed no validation gain.

The expanded baseline uses frozen ImageNet MobileNetV2 at 160 pixels with 1,280 pooled features and a linear sigmoid head. The selected model combines a fine-tuned global MobileNetV2 with a separately retained local encoder shared across four windows. Both use global average pooling, unit normalization and sigmoid heads. MobileNetV2 uses depthwise convolutions, inverted residual blocks and ReLU6.

`score = 0.5 × global_score + 0.5 × max(local_window_scores)`; threshold **0.49**. The packaged inference graph has **4,518,530 parameters**, intentionally frozen for deployment. `src/models.py` reconstructs this architecture with random weights; it is not a trained replacement.

Transfer learning started from ImageNet weights. Upper-layer adaptation used small learning rates with batch normalization frozen. The selected global illumination stage used Adam 3e-6, batch 8, six epochs, patience 2. Local head training used Adam 0.001, batch 16, seven epochs (best epoch 4), patience 3, image-bag BCE + 0.5 masked patch BCE + L2. Train-only flips, rotation, brightness and contrast addressed appearance variation. Saved component curves are not final fused-model epoch metrics.

## Verified results

Positive means publisher issue marked. AP is average precision (step integral), separately from trapezoidal PR area.

| Metric | Validation (1,557) | Historical test (1,162) |
|---|---:|---:|
| Accuracy | 77.20% | 65.23% |
| Balanced accuracy | 77.20% | 62.68% |
| Precision | 78.72% | 63.16% |
| Recall | 77.27% | 88.26% |
| F1 | 77.99% | 73.63% |
| Specificity | 77.12% | 37.09% |
| ROC-AUC | 0.8447 | 0.7568 |
| Average precision | 0.8854 | 0.8161 |
| False positives / false negatives | 170 / 185 | 329 / 75 |

Confusion matrices, actual rows/predicted columns, order `[0,1]`: validation `[[573,170],[185,629]]`; historical test `[[194,329],[75,564]]`.

The preserved expanded baseline had 72.30% validation balanced accuracy on the same validation cohort, versus 77.20% for the selected pipeline at their recorded operating points. Multiple settings/threshold policies changed, so this does not isolate a single causal improvement. On the same historical test, baseline FP/FN were 208/169 and BA 66.89%. The selected model reduces misses but adds false alarms and lowers balanced accuracy. This is a tradeoff, not an overall improvement.

Later validation-only threshold and relative-feature comparisons were not promoted; no new test result is attached to them. Targets were not achieved. Cable 3 has prior development exposure and is not a fresh independent field holdout.

## Installation and execution

Use Python 3.11 or 3.12 in an isolated environment. These instructions describe local replay; fresh Google Colab compatibility of this curated submission has **not** been verified.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r projects/P1/requirements.txt
python -m jupyterlab projects/P1/HydraGrid_P1.ipynb
```

Run cells from top to bottom. Paths resolve from the repository root or `projects/P1/`. Default execution reads included saved predictions, recomputes their metrics, displays original figures and reports the recorded demo. It does not retrain or evaluate a new test set. Original embedded outputs are historical research outputs; adapted replay output clearly labels checkpoint omission and recorded inference.

The optional final cells expose automated loading and six-epoch scratch/dropout training for the **older 320-photo cohort**, disabled by default. Review and accept the original publisher terms before enabling them. Network setup can be large; that workflow does not reproduce the final fused model. Full optimized-model training requires the original licensed data and preparation/training stages, is not included as a complete one-click pipeline here, and exceeded a few CPU minutes. Repeated test-based tuning is prohibited.

For authorized local fresh inference, place the matching trained checkpoint at `model/model.keras` and follow its README. Git ignores it. Otherwise, the TTPLA demo displays the genuine recorded score 0.895502 with unknown condition truth. The included JPEG is a re-encoded presentation copy and may produce slightly different fresh scores; do not treat a mismatch as new model performance. Grad-CAM is an existing local-branch attribution overlay, not a verified defect box.

## Licensing and redistribution

CableInspect-AD's embedded archive states CC BY-NC-SA 4.0; utility-page wording differs. This project does not establish blanket commercial/model redistribution rights. Consequently trained checkpoints, raw images, annotations, restricted condition/error photographs and their photo-derived galleries are not distributed here. Aggregate metrics and photo-free numerical error scorecards remain included.

The included field-context/demo imagery is TTPLA author-release Apache-2.0 material credited to Rabab Abdelfattah, Xiaofeng Wang and Song Wang (ACCV 2020). Images are re-encoded/cropped and Grad-CAM is a derived overlay. Preserve `THIRD_PARTY_NOTICES.txt`. ImageNet/Keras model/software origins are attributed; no utility or Cognizant endorsement is implied.

## Limitations and next steps

Independent condition-label review, additional specimens/sites, a new field holdout, calibration, uncertainty routing and source/model rights clarification are still needed. The corporate-safe package cannot supply a condition-photo error grid without resolving redistribution rights; numerical examples are explicitly labeled instead.

Proposed drone integration is camera → capture → CNN inference → suspected finding → GPS map → human dashboard. Drone/GPS deployment, real-time field accuracy, electrical diagnosis, automatic maintenance and customer ROI have not been demonstrated.

The submission includes an executed-output technical notebook and a 10-slide deck. Current optimized-model cold Colab reproduction, few-minute full training and independent test evidence remain limitations, not claimed rubric passes. The planned presentation is approximately five minutes plus questions; rehearse the timing.

# Trained checkpoint excluded from public redistribution

The selected inference model has 4,518,530 parameters, two MobileNetV2 branches, equal global/local-max score fusion and threshold 0.49. The original trained checkpoint remains preserved locally by the author.

This public submission does not redistribute it because the CableInspect-AD embedded CC BY-NC-SA 4.0 terms and differing utility-page wording do not establish the intended public/model redistribution scope. No general commercial license is claimed. Its omission is a licensing decision, not a GitHub size limit.

For authorized local inference, provide the owner's matching checkpoint as `model.keras` in this directory and verify its SHA256 against `assets/results.json`. Git ignores checkpoint files. Default notebook replay requires no checkpoint. `src/models.py` reconstructs the architecture using random weights and is explicitly not a trained substitute.

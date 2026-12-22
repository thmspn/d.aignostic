# d.aignostic
> Use for Educational Project and Research, not licensed officially as a medical device
A machine learning model for Chest X-rays that includes image analysis and LLM. The classifer will include a calibrated uncertainty and Grad-CAM heatmaps.
Status: first baseline trained (DenseNet-121 on NIH ChestX-ray14, validation macro AUROC 0.823; test set not used yet). Grad-CAM, chat and UI are planned.

## Quick start
```
pip install -e ".[dev]"
pytest
python -m daignostic.run configs/densenet_v2_seed0.json
```
See `docs/SPEC.md` for the design, data rules and change log.

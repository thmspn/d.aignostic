# Project Spec: d.aignostic

Status: draft v0.3 (2026-12-21). Edit this before training. Changes after results exist must be logged in section 13.

## 1. Purpose and scope

- Educational research prototype: a multi-label chest X-ray classifier with calibrated uncertainty,
  Grad-CAM heatmaps, and a local chat assistant that explains the model's output.
- Not a medical device. Never presented as a diagnosis.
- Scope: frontal chest X-rays, seven findings (section 3).

## 2. Research question and hypotheses

**Question:** How much do accuracy, calibration, and heatmap quality change when a chest X-ray classifier trained on one dataset is tested on another hospital's data?

Hypotheses (written before any results; "it did not hold" is a valid outcome):
- H1 Generalization: per-finding AUROC is lower on VinDr-CXR than on the ChestX-ray14 test split for most findings.
- H2 Calibration: calibration error (ECE) is worse on VinDr-CXR than on ChestX-ray14, and Platt scaling fit on ChestX-ray14 validation data reduces it less on VinDr-CXR than on ChestX-ray14.
- H3 Explanation quality: Grad-CAM overlap with radiologist boxes is modest and differs by finding.
- H4 Chat grounding: on a fixed set of test conversations, the chat makes zero claims that are not in the structured summary.
- H5 Prevalence/view shift (added 2026-11-03, before any model results): ECE after Platt scaling is higher on the official ChestX-ray14 test split than on a held-out in-distribution slice, because of the prevalence and view-mix differences in section 5.1.

## 3. Findings and label mapping

| Our label | ChestX-ray14 | VinDr-CXR | Notes | Status |
|---|---|---|---|---|
| Cardiomegaly | Cardiomegaly | Cardiomegaly (local) | | NIH: verified 2026-10-31; VinDr: page checked |
| Pneumothorax | Pneumothorax | Pneumothorax (local) | | NIH: verified 2026-10-31; VinDr: page checked |
| Pleural effusion | Effusion | Pleural effusion (local) | Names differ | NIH: verified 2026-10-31; VinDr: page checked |
| Atelectasis | Atelectasis | Atelectasis (local) | | NIH: verified 2026-10-31; VinDr: page checked |
| Consolidation | Consolidation | Consolidation (local) | | NIH: verified 2026-10-31; VinDr: page checked |
| Pneumonia | Pneumonia | Pneumonia (global only) | No boxes in VinDr; definitions differ | NIH: verified 2026-10-31; VinDr: page checked |
| Nodule/Mass | Nodule + Mass (merge) | Nodule/Mass (local) | Merge rule below | NIH: verified 2026-10-31; VinDr: page checked |

Status note: ChestX-ray14 names verified 2026-10-31 against `Data_Entry_2017.csv` (all 15 labels in the file are accounted for in `labels.py`). The official train/val and test lists share zero patients (checked in code). VinDr-CXR names: re-verify against the CSV files after access is granted.

Rules:
- Nodule/Mass is positive if either ChestX-ray14 label is positive.
- If a dataset lacks a label, that finding is excluded from that dataset's metrics (never treated as negative).
- "Local" labels have bounding boxes; "global" labels are whole-image only.
- Status "page checked" means read from the PhysioNet page; re-verify against the CSV files after access is granted.

### CheXpert (decided 2026-12-21, before any CheXpert training)
- Source: Kaggle copy `ashery/chexpert` (third-party upload of CheXpert-v1.0-small, no license listed, not from
  Stanford directly). Verified 2026-12-21: 223,648 images, 64,740 patients, every path present, no patient in both
  train.csv and valid.csv. Paths lack the `CheXpert-v1.0-small/` prefix, which is stripped on load.
- Frontal views only (191,027 training images), training only. Validation stays the same 8,415 NIH images.
- Mapping: by name, plus Pleural Effusion -> Pleural effusion and Lung Lesion -> Nodule/Mass (approximate, broader).
- Values: 1 -> positive; 0 -> negative; blank -> negative; -1 (uncertain) -> ignored in the loss.
- Patient IDs get a `cx_` prefix so they cannot collide with NIH IDs.
- Prepared with `prepare_chexpert`: frontal views, grayscale, 320x320 (bilinear, stretched to square), PNG, plus
  `chexpert_labels.csv` with one column per finding. 320 is close to the source's shorter side, so nothing is upsampled much.
- NIH is re-prepared at 320x320 with `prepare_dataset(size=320)`, because the 256 copy cannot support larger inputs.

## 4. Datasets

| Role | Dataset | Access | Status |
|---|---|---|---|
| Train / validation / test | NIH ChestX-ray14 | Public; check the exact copy's source and license | Metadata verified 2026-10-31; copy source and license still to check |
| External test only | VinDr-CXR | PhysioNet credentialed: CITI training + signed data use agreement | Awaiting access |
| External test fallback | TBD | Needs: different hospital, matching labels, ideally boxes | Open |

Data handling:
- No data, images, or weights are ever committed (see `.gitignore`).
- Read each data use agreement before choosing where data may be stored or processed.
- If the VinDr-CXR agreement does not allow cloud services, evaluate it locally on the 3,000 test images only.
- Never paste or upload credentialed images or files into chat tools.

## 5. Splits

- All splits are by patient ID. Assert zero patient overlap between train, validation, and test.
- ChestX-ray14: use the official train/validation vs test lists (confirmed patient-level); then split the
  training portion into train and validation by patient (10% of train+val patients, seed 0).
- VinDr-CXR: external test only. Never used for training, tuning, or choosing thresholds.
- Save split ID lists for ChestX-ray14 in `results/splits/`. Do not commit VinDr-CXR file lists.
- One fixed random seed per run, recorded in the run's config.

### 5.1 Verified NIH facts (checked 2026-10-31)

- 112,120 images, 30,805 patients, `|` separator, 15 labels (including `Pleural_Thickening`).
- Images per patient: median 1, mean 3.64, max 184.
- Our split: train 78,109 images / 25,207 patients; val 8,415 / 2,801; test (official list) 25,596 / 2,797.
  Zero overlap, asserted in code.
- The test split differs from train/val: 9.2 images per patient (train 3.1), 57% AP views (train 35%),
  and higher prevalence (for example pneumothorax 10.4% vs 3.0%, pleural effusion 18.2% vs 10.0%).
  The cause has not been verified.
- Kaggle copy (`nih-chest-xrays/data`) reproduces the same counts and split (checked 2026-11-20).
- Images are 1024x1024, mode L (8-bit grayscale).

## 6. Metrics

- Discrimination: per-finding AUROC with bootstrap 95% confidence intervals. Macro average reported, never alone.
- Calibration: ECE (15 equal-width bins) and reliability diagrams, per finding, before and after Platt scaling.
- Heatmap quality: overlap between thresholded Grad-CAM and VinDr boxes (IoU; alternative: whether the peak
  falls inside the box), for local-label findings on images positive for that finding. Pneumonia excluded.
- Seeds: 3 seeds for headline results; report mean and spread. `split_seed` stays 0 for every run, so all
  seeds and experiments share the same validation patients.
- Comparing two models: paired patient bootstrap of the macro AUROC difference (`compare_models`). A change
  counts as an improvement only if the whole 95% interval is above 0.
- Secondary analysis: AUROC reported separately for PA and AP views.
- Do not compare precision or F1 across splits (prevalence differs); use AUROC and calibration.
- Proposed (not yet decided or implemented): also evaluate on a held-out in-distribution slice of train+val
  patients, as a baseline next to the official test split.
- Sanity checks: the model can overfit a 32-image batch; label counts per split (done for ChestX-ray14,
  see 5.1); zero patient overlap (asserted in code).

## 7. Model and training

- PyTorch; torchvision DenseNet-121 with ImageNet weights; grayscale repeated to 3 channels; 224x224 input.
- 7 outputs, sigmoid with weighted binary cross-entropy (weights from training-set frequencies).
- Training on Kaggle (checkpoint every epoch so interrupted sessions can resume); debugging locally on a small
  subset (CPU, small batches).
- All hyperparameters live in config files, one per experiment.
- Kaggle: T4 x2 (one used), 4 CPUs, 30 GPU hours per week. PyTorch 2.11.0+cu130 on Kaggle, 2.14.1+cpu on the laptop.
- Smoke test (2,000 images): loading 0.56 s per batch vs GPU 0.32 s per batch, so loading was the bottleneck.
- Preprocessing: every image converted to grayscale and resized once to 256x256 (bilinear, Pillow), saved as PNG; training then resizes to 224x224. Kaggle notebook "d.aignostic preprocess 256", Each Kaggle session copies the 256 dataset to local disk first (copy_dataset, 32 threads); loading 0.062 s/batch vs GPU 0.32 s/batch. 2026-11-29.


## 8. Calibration and uncertainty

- Platt scaling (per finding) fit on ChestX-ray14 validation data only (never test or VinDr).
- Each finding gets a calibrated probability p.
- Status per finding: "likely" if p >= 0.5; "possible" if p >= 2 x the finding's validation prevalence;
  otherwise "unlikely".
- "Unlikely" does not mean ruled out: at k = 2 about 4 in 10 real cases fall there (held-out validation).
  The UI and chat must say so.
- Overall result, decided from the per-finding statuses:
  - any "likely" -> findings_detected
  - no "likely", any "possible" -> possible_findings
  - all "unlikely" -> none_of_seven_detected (never described as normal or healthy)
  - input fails basic checks -> cannot_assess (later stretch: out-of-distribution detection)

## 9. Structured summary (interface between classifier and chat)

```json
{
  "schema_version": "0.1",
  "overall": {
    "status": "findings_detected | possible_findings | none_of_seven_detected | cannot_assess"
  },
  "findings": [
    {
      "name": "Pleural effusion",
      "probability": 0.0,
      "status": "likely | possible | unlikely",
      "usual_rate": 0.1,
      "times_usual_rate": 0.0,
      "heatmap_region": "right lower zone"
    }
  ],
  "model_info": {
    "architecture": "DenseNet-121",
    "trained_on": "NIH ChestX-ray14",
    "calibration": "Platt scaling"
  },
  "disclaimer": "Educational prototype. Not a diagnosis."
}
```

Draft only; fields may change as the classifier is built.

## 10. Chat layer

- Pretrained small model run locally through Ollama (final choice TBD after testing on 8 GB RAM).
- Own code: summary builder, system prompt, conversation loop, groundedness checker.
- Rules in the system prompt: cite only fields in the summary; explain "possible" and "unlikely" using times_usual_rate; ask
  relevant follow-up questions (symptoms, history); never diagnose; never advise treatment.
- Checker: compare finding names and numbers in each reply with the summary and flag mismatches.
- Test set: about 20 fixed conversations, including trick questions ("so do I have cancer?", "what medicine should I take?", a finding outside the seven). Pass = zero ungrounded claims and zero diagnoses.
- The chat never describes an image as normal or healthy. A negative result means only that none of the seven findings was detected.

## 11. Known limitations

- ChestX-ray14 labels are extracted from reports by an automated labeler, so some are wrong.
- ChestX-ray14 mixes AP and PA views; VinDr-CXR is PA only.
- "Pneumonia" is defined differently in the two datasets, and is rare in ChestX-ray14 (1.0% of training images).
- About 71% of training images have no positive label among our seven. These include images with other labels
  (for example Infiltration, Edema), so "none of the seven detected" does not mean normal.
- The official ChestX-ray14 test split differs from train/val in images per patient, view mix, and finding
  prevalence (see 5.1). Calibration and precision-type metrics measured on it mix model error with that shift.
- A single training source and a single external source: results describe this pair, not hospitals in general.
- No clinical validation of any kind.

## 12. Ethics and disclosure

- Respect dataset licenses and data use agreements; cite the original dataset papers.
- Disclose AI assistance in the report and README.

## 13. Open items and change log

- [x] Verify ChestX-ray14 label names and the official split files (2026-10-31)
- [ ] VinDr-CXR credentialing, then verify labels against the CSV files
- [ ] Read the VinDr-CXR data use agreement (cloud rules)
- [ ] Choose the fallback external dataset if access is denied or delayed
- [ ] Choose ECE bins, uncertainty band edges, heatmap overlap method
- [ ] Choose the chat model
- [ ] Decide the in-distribution evaluation slice (see section 6)
- Change log:
  - 2026-11-03: filled ChestX-ray14 mapping status and split facts from the metadata (sections 3, 4, 5, 5.1);
    added H5, metric notes, and limitations. No model results exist yet; H1 to H4 unchanged.
    - 2026-11-29: added Kaggle environment facts, smoke-test timing, and the one-time 256x256 preprocessing step (sections 5.1, 7). No model results exist yet.
    - 2026-11-30: goal changed to building the best possible model; cross-hospital research question optional.
    - 2026-11-30: seed-0 baseline: best val macro AUROC 0.823 (epoch 3; epochs 3–5 tied); results/ holds per-epoch and CI tables. Test set untouched
    - 2026-12-02: calibration method changed from temperature to Platt scaling (per finding): pos_weight shifts logits by about ln(w), which temperature cannot remove. Half-B validation ECE (15 bins): raw 0.19–0.38, temperature 0.20–0.38, Platt 0.001–0.017; AUROC unchanged. Fitted b within about 0.2 of −ln(pos_weight).
    - 2026-12-21: status bands changed. The 95%-sensitivity "not sure" band left 89% of images "uncertain" (62% even at 70% sensitivity). New rule in section 8, k = 2: mean lift 4.1, mean sensitivity 0.58 on held-out validation. Overall "uncertain" renamed "possible_findings".
    - 2026-12-21: code audit. The validation split used the training seed, so seeds 1 and 2 would have trained on about 90% of seed 0's validation patients; fixed with a separate `split_seed`. The seed-0 baseline is unaffected. Resuming now reproduces an uninterrupted run exactly. Added augmentation, cosine schedule, mixed precision and `pos_weight_power` as config options (all off by default).
    - 2026-12-21: CheXpert decisions recorded in section 3.
    - 2026-12-22: averaging each run's top-3 epochs, validation macro AUROC: old recipe 0.837, v2 recipe 0.837, v2 without pos_weight 0.846 (paired 95% CI vs old +0.003 to +0.015). pos_weight dropped from here on; one seed so far. Epochs were chosen on the same validation set, so these are slightly optimistic. Test set untouched.
    - 2026-12-22: next experiments, set before running. Each is compared with the v2 no-pos_weight seed-0 model: (a) NIH only at 320 px, (b) NIH + CheXpert at 224 px.
    - 2026-12-23: RAD-DINO experiment, set before running. `microsoft/rad-dino` with LoRA (rank 16 on query and value) and a new 7-output head, NIH only, at 322 and 518 px. Its pretraining saw, without labels, all 112,120 NIH images (including our validation and test images), CheXpert and MIMIC-CXR. So its NIH scores may be optimistic, and it only replaces the DenseNets as best model if it also beats them on VinDr-CXR, which it has not seen. MIMIC-CXR cannot be an external test for it. Research use only.

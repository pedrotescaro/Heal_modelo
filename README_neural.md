# HEAL+ Neural Experimental Layer

This folder adds an experimental PyTorch layer for ROI assistance, tissue
probability proposals, self-supervised pretraining and adversarial domain
adaptation. It does not replace the explainable clinical CV pipeline.

Clinical warning kept in all neural metadata:

> Análise assistiva/experimental para apoio, validação e discussão com especialista. Não substitui avaliação clínica, diagnóstico médico ou decisão terapêutica profissional.

## Data Layout

Recommended sources:

- ROI: CO2Wounds-V2 in `neural/datasets/raw/co2wounds_v2`.
- Probable wound type: AZH/UWM wound-type folders or CSV labels, kept separate from tissue masks.
- Tissue labels: WoundTissue when downloaded into `neural/datasets/raw/wound_tissue`.
- Domain target: local HEAL+ images without labels, for self-supervised and adversarial target training.

Expected supervised folders:

```text
images/
  IMG1000.jpg
masks/
  IMG1000.png
```

HEAL+ weak tissue labels can be generated from previous outputs:

```bash
python -m neural.training.generate_heal_pseudo_labels --heal-output outputs --output neural/datasets/processed/heal_pseudo
```

Gray unclassified pixels from HEAL+ tissue maps are ignored during pseudo-label
training.

AZH/UWM wound-type classification expects labels only for probable wound type,
never internal tissue classes:

```text
neural/datasets/raw/azh_wound_type/
  venous/
  diabetic/
  pressure/
  surgical/
```

or a CSV manifest with `image,label` columns where label is one of
`venous`, `diabetic`, `pressure`, `surgical`.

## ROI Training

```bash
python -m neural.training.train_roi ^
  --images neural/datasets/raw/co2wounds_v2/split/train ^
  --masks neural/datasets/raw/co2wounds_v2/split/train_anns ^
  --val-images neural/datasets/raw/co2wounds_v2/split/val ^
  --val-masks neural/datasets/raw/co2wounds_v2/split/val_anns ^
  --output neural/experiments/roi_unet ^
  --model unet --epochs 30 --batch-size 4 --image-size 256
```

## WSEG / WSNet-style ROI Training

This trains the architecture from the WSNet slide: a global 192x192 U-Net,
a 4x4 grid of 48x48 patch U-Nets with shared patch weights, concatenation,
and a 1x1 fusion convolution.

```bash
python -m neural.training.train_wsnet_roi ^
  --images datasets/wseg_dataset/extracted/wseg_dataset/sample ^
  --masks datasets/wseg_dataset/extracted/wseg_dataset/mask ^
  --output neural/experiments/wseg_wsnet_roi ^
  --epochs 20 --batch-size 4 --image-size 192 --base 16
```

The WSEG masks are JPG files, so this script thresholds ROI masks at 127 by
default before resizing with nearest-neighbor interpolation.

## Self-Supervised Pretraining

```bash
python -m neural.training.pretrain_self_supervised ^
  --images neural/datasets/raw/co2wounds_v2/imgs ^
  --output neural/experiments/self_supervised ^
  --epochs 30 --batch-size 8 --image-size 256
```

This trains a denoising autoencoder with noise, illumination jitter and cutout.
It is meant for representation warm-up, not for direct clinical output.

## Tissue Proposal Training

With HEAL+ pseudo-labels as source and local unlabeled images as target:

```bash
python -m neural.training.train_tissue_adversarial ^
  --source-images neural/datasets/processed/heal_pseudo/images ^
  --source-masks neural/datasets/processed/heal_pseudo/masks ^
  --target-images outputs ^
  --output neural/experiments/tissue_adversarial ^
  --source-format heal_pseudo ^
  --epochs 30 --batch-size 4 --image-size 256
```

With WoundTissue after download:

```bash
python -m neural.training.train_tissue_adversarial ^
  --source-images neural/datasets/raw/wound_tissue/image ^
  --source-masks neural/datasets/raw/wound_tissue/label ^
  --target-images outputs ^
  --output neural/experiments/tissue_woundtissue_adapted ^
  --source-format wound_tissue
```

Validate real tissue pairs before training:

```bash
python -m neural.training.train_tissue_adversarial ^
  --source-images neural/datasets/raw/wound_tissue/image ^
  --source-masks neural/datasets/raw/wound_tissue/label ^
  --source-format wound_tissue ^
  --output neural/experiments/tissue_woundtissue_check ^
  --validate-only
```

Use `heal_pseudo` only as weak/comparative data. It must not be reported as
clinical ground truth.

The adversarial branch uses a gradient reversal layer and a domain
discriminator. The target domain is unlabeled and only contributes domain,
consistency and cautious entropy losses.

## Probable Wound Type Classification

AZH/UWM is used only for probable wound type classification:

```bash
python -m neural.training.train_wound_type_classifier ^
  --data neural/datasets/raw/azh_wound_type ^
  --output neural/experiments/azh_wound_type ^
  --epochs 20 --batch-size 16 --image-size 224
```

The output classes are `venous`, `diabetic`, `pressure`, `surgical`. This
checkpoint must not be used as tissue supervision for granulation, slough,
necrosis or epithelialization.

## Inference

ROI only:

```bash
python -m neural.inference.predict_roi ^
  --checkpoint neural/experiments/roi_unet/best_roi.pt ^
  --input outputs/stage_3_1192_original.jpg ^
  --output neural/experiments/roi_unet/infer
```

Tissue probabilities:

```bash
python -m neural.inference.predict_tissue_proposals ^
  --checkpoint neural/experiments/tissue_adversarial/best_tissue_proposal.pt ^
  --input outputs/stage_3_1192_original.jpg ^
  --output neural/experiments/tissue_adversarial/infer
```

Integrated HEAL+ run:

```bash
python heal_model_standalone.py ^
  --input outputs/stage_3_1192_original.jpg ^
  --output outputs/_neural_roi_smoke ^
  --preprocess gaussian_clahe ^
  --neural-mode roi_only ^
  --roi-assist-unet-pytorch neural/experiments/roi_unet/best_roi.pt
```

With WSNet ROI, tissue proposal and optional AZH/UWM wound type classifier:

```bash
python heal_model_standalone.py ^
  --input outputs/stage_3_1192_original.jpg ^
  --output outputs/_neural_primary_smoke ^
  --preprocess gaussian_clahe ^
  --neural-mode neural_primary ^
  --roi-assist-unet-pytorch neural/experiments/wseg_wsnet_roi_full/best_wsnet_roi.pt ^
  --tissue-proposal-model neural/experiments/tissue_smoke/best_tissue_proposal.pt ^
  --wound-type-model neural/experiments/azh_wound_type/best_wound_type.pt
```

If the wound-type checkpoint is absent, the JSON keeps
`tipo_provavel_ferida.status = modelo_nao_carregado` and the rest of the
pipeline continues normally.

Configurable neural safety thresholds:

- `--unet-threshold`: ROI probability threshold before post-processing. Default: `0.50`.
- `--neural-roi-confidence-threshold`: minimum mean confidence to accept neural ROI. Default: `0.35`.
- `--neural-tissue-confidence-threshold`: minimum tissue confidence to use neural tissue as final. Default: `0.50`.
- `--neural-uncertainty-threshold`: maximum mean uncertainty to use neural tissue as final. Default: `0.60`.

When tissue confidence is below threshold or uncertainty is above threshold,
HEAL+ keeps the WSNet ROI if valid, rejects neural tissue as final, uses classic
tissue as fallback/comparison and marks `status_analise` as `revisar` or
`baixa_confiança`.

Modes:

- `off`: classic OpenCV/NumPy only.
- `roi_only`: PyTorch U-Net proposes ROI geometry; tissue decision remains CV rules.
- `proposal`: neural tissue probabilities are saved as auxiliary evidence.
- `experimental`: neural outputs are saved separately and marked experimental.

## Evaluation

ROI:

```bash
python -m neural.evaluate_neural --task roi ^
  --checkpoint neural/experiments/roi_unet/best_roi.pt ^
  --images neural/datasets/raw/co2wounds_v2/split/val ^
  --masks neural/datasets/raw/co2wounds_v2/split/val_anns ^
  --output neural/experiments/roi_unet/eval
```

ROI evaluation also writes `roi_metrics.csv`, `roi_ranking.json`,
`roi_threshold_sweep.csv` and visual panels under `eval_roi_debug/` with:
original image, ground-truth mask, raw prediction, post-processed prediction and
overlay.

Tissue:

```bash
python -m neural.evaluate_neural --task tissue ^
  --checkpoint neural/experiments/tissue_adversarial/best_tissue_proposal.pt ^
  --images neural/datasets/processed/heal_pseudo/images ^
  --masks neural/datasets/processed/heal_pseudo/masks ^
  --mask-format heal_pseudo ^
  --output neural/experiments/tissue_adversarial/eval
```

## Clinical Limitations

The neural layer is an experimental assistive layer. A model trained from weak
pseudo-labels can reproduce the errors of the classical pipeline. Domain
adaptation can improve robustness to camera and illumination, but it does not
create clinical ground truth. Specialist annotation is still required for
threshold calibration, tissue validation and reporting decisions.

Next validation steps:

- annotate 5-10 local HEAL+ images for ROI and tissue masks;
- compare classic CV, U-Net ROI, neural proposal and hybrid modes;
- review false positives for maceration vs slough and shadow vs necrosis;
- expand specialist labels before any clinical use.

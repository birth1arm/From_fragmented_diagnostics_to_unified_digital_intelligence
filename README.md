# From Fragmented Diagnostics to Unified Digital Intelligence

This repository contains the training and evaluation implementation for a unified chest-radiograph vision-language model spanning tuberculosis, COVID-19, and pneumonia. The system combines Site-Anchored Visual Tokens, a subgroup calibration-parity objective, and a learnable dual-threshold clinical decision layer.

## Architecture

The primary configuration uses a BiomedCLIP-PubMedBERT-Large ViT-L/14 visual encoder, an LLaVA-Next-Med projection, and rank-128 QLoRA adaptation of Llama-3.3-70B-Instruct. Twelve acquisition-coherent anchor tokens are routed by entropic Wasserstein-1 distance in a frozen 256-dimensional orthogonal projection. The full objective combines binary cross-entropy, soft equal-mass calibration variance, subgroup Brier variance, and integrated Vickers net benefit.

The implementation is organized as a flat research package under `code/unified_infectious_vlm`. Its modules cover data preparation, image transforms, patient-disjoint splitting, transport, model components, objectives, distributed training, statistical analysis, experiment selection, and reviewer-facing result tables.

## Installation

Python 3.11, CUDA 12.4, and a recent NVIDIA driver are required for the primary run.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Conda users can install the same environment with:

```bash
conda env create -f environment.yml
conda activate unified-infectious-vlm
```

The container image is built with:

```bash
docker build -t unified-infectious-vlm .
```

## Data

Verified dataset landing pages are collected in `dataset_links.txt`. MIMIC-CXR-JPG, MIMIC-IV, BRAX, and VinDr-CXR require PhysioNet access conditions. CheXpert, BIMCV-COVID19+, PadChest, and the Kaggle challenges require registration. TB Portals requires its data-use agreement. The NIH ChestX-ray14 and NLM tuberculosis collections are open releases.

Prepare one manifest row per image with the fields `image_path`, `patient_id`, `label`, `cohort`, `geography`, `disease`, `sex`, `age_stratum`, `severity`, and `source_id`. Images remain outside version control under `data/images`. The preparation module creates 384 by 384 grayscale PNG files, anonymized identifiers, image SHA-256 values, and patient-disjoint split assignments.

The twelve source identifiers follow the acquisition partition used for training: three MIMIC-CXR acquisition modes, three ChestX-ray14 eras, two RSNA age partitions, and four joint-training folds.

## Training

The reported schedule uses three frozen-encoder warmup epochs followed by seven joint epochs. AdamW learning rates are `1e-4` for the visual backbone, `5e-5` for decoder adapters, and `3e-4` for anchors and projection. The micro-batch is 4 with 8 accumulation steps. The schedule includes 1,500 linear warmup steps, cosine decay, bfloat16, FlashAttention-2, activation recomputation, FSDP-2, and tensor parallelism across eight devices.

```bash
torchrun --nproc-per-node=8 tools/train.py --config configs/main.yaml --run-directory runs/main
```

The calibration term ramps over its first 1,000 optimizer steps. During the warmup phase, the visual encoder is frozen and anchors remain trainable. During joint training, the visual encoder is unfrozen and anchors are fixed while the projection and decoder adapters continue updating.

## Evaluation

Primary measures are AUROC, F1, sensitivity at 95% specificity, Brier score, expected calibration error, calibration slope, and calibration intercept. Cohort uncertainty uses 1,000 stratified BCa bootstrap resamples. Pairwise AUROC comparisons use DeLong covariance, binary operating-point comparisons use mid-p McNemar tests, LOCO comparisons use Holm adjustment, and subgroup comparisons use Benjamini-Hochberg adjustment at `q=0.10`.

The evaluation package also provides decision curves over thresholds 0.05 to 0.25, net reclassification improvement, integrated discrimination improvement, Cochran Q, I-squared heterogeneity, random-effects pooling, subgroup parity summaries, and CSV or JSON result bundles.

## Experiment matrix

`configs/ablations.yaml` records the component removals and sensitivity values. The Python experiment index expands the main run, seven component combinations, six SAVT temperatures, eight calibration-weight pairs, five ordering weights, five anchor learning rates, ten seeds, twelve leave-one-cohort-out runs, and eleven baseline recipes.

## Compute budget

The primary training budget is 205 GPU-hours on eight NVIDIA H100 80 GB devices. The complete system has approximately 70.322 billion parameters, of which 378 million are trainable, and requires about 8.523 trillion operations per forward pass. Reported single-H100 latency is 162 ms per 384 by 384 radiograph with FlashAttention-2 enabled. Storage requirements depend on completion of each dataset's access process and local image format.

## Clinical scope

This software supports retrospective research on de-identified public databases. It is not a medical device and must not be used for patient care without prospective validation, local governance, calibration monitoring, and appropriate regulatory review.

# F459 Team 12 — Shrinking the Giants

Research code and Colab notebooks for the Term II study of compression, calibration, and corruption shift in DeiT vision transformers.

## Reproducibility status

The supplied run covers **seed 0**. It evaluates eight model labels on a fixed, class-balanced subset of 2,000 CIFAR-100 test images and all 75 CIFAR-100-C corruption/severity conditions (608 model-condition evaluations). The original three-seed/full-test and device-latency plan was not completed. All reported results are descriptive for this one seed and subset.

The Colab notebooks are numbered and should be run in order when reproducing from a fresh Drive project. The supplied run files are kept on the team's shared Google Drive, not committed here. Set `PROJECT_ROOT` to the actual folder or Drive-shortcut path in your Colab account. Do not put the dataset, checkpoints, raw logits, or other large run outputs in this repository.

## Contents

- `notebooks/`: complete Steps 1–7 notebooks. Steps 1, 2, and 7 come from the supplied Drive archive; Steps 3–6 are the saved project notebooks. Notebook outputs have been cleared.
- `implementation/`: reusable Python modules embedded or used by each notebook.
- `scripts/reproduce_table.py`: CPU utility that recreates the raw/scaled summary tables from the locked manifest and saved logits.
- `scripts/demo.py`: offline Streamlit inference demo. The repository does not include TorchScript model exports or `deployment.json`; live inference must be verified after those are supplied.
- `paper/`: CVPR paper and supplementary sources, bibliography, generated results table.
  The current `main.tex` includes the final abstract, RQ3 wording, full workflow figure caption, measured table, and latest findings. It compiles in the Codex LaTeX editor. The final main paper and supplementary PDFs are included at the repository root.
- `F459_TermII_Team_12_final.pptx` and `F459_TermII_Team_12_slides.pdf`: final editable presentation and matching PDF export.
- `F459_TermII_Team_12.pdf` and `F459_TermII_Team_12_supplementary.pdf`: final main paper and supplementary PDF.
- `environment/seed0_training_environment.json`: recorded teacher-training environment from the supplied Drive archive.

## Run the notebooks

1. Upload `notebooks/Team12_Step1_GPU_Smoke_Test.ipynb` to Colab, select a GPU runtime, and run cells in order.
2. Continue with Steps 2–7 in numeric order, using the same shared Drive project. On another account, update each notebook's `PROJECT_ROOT` cell to the actual shared-folder or shortcut path. Preserve the existing split, seed, and run configuration.
3. Step 7 requires the completed model exports, CIFAR-100-C arrays, and Drive manifests. Its locked evaluation uses the fixed 2,000-image test subset and all 75 corruption/severity conditions. Raw scores are primary; temperature-scaled scores are secondary diagnostics fitted on a CIFAR-100 training-development partition.

The saved student and RGP results are summarized in the README and `results/summary.csv`. Development-selection metrics must not be described as test metrics.

## Reproduce the main results table

Install the lightweight CPU dependency:

```bash
python -m pip install -r requirements-table.txt
```

After mounting the shared Drive in Colab and setting `PROJECT_ROOT` to its actual path, run:

```bash
python scripts/reproduce_table.py \
  --manifest "$PROJECT_ROOT/final_evaluation/seed_0/raw_manifest.csv" \
  --out "$PROJECT_ROOT/final_evaluation/seed_0/reproduced_raw"
```

The script needs the manifest and every referenced per-condition NPZ logit file on Drive. It validates the common IDs and labels, clean plus all 75 corruption conditions, and artifact metadata before writing CSV and LaTeX tables. To reproduce the secondary temperature-scaled table, use `scaled_manifest.csv` and a separate output directory. Table analysis is CPU-only; rerunning the locked model inference requires the GPU notebook.

## Recorded environment

The saved seed-0 teacher run records Python 3.13.16, PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130, timm 1.0.31, NumPy 2.4.6, Pillow 11.3.0, CUDA 13.0, and a Tesla T4. This is the environment record included in the supplied Drive archive; consult the run's Step 7 experiment lock on Drive for the final evaluation environment. Install a compatible PyTorch/torchvision pair for the chosen Colab runtime rather than installing arbitrary versions.

## Main results and limitations

- Dense teacher: 86,869,357 exported bytes, 88.60% clean accuracy, 68.24% mean accuracy over 75 corruption conditions.
- Weight-only INT8 PTQ: 22,349,959 bytes, 88.60% clean accuracy, 68.23% mean corruption accuracy. This was the strongest compression result in this run.
- Recovered global pruning: 21,717,338 bytes and 44.75% clean accuracy.
- The RGP and random-control exports have identical survivor counts, SHA256 (`3706a1fda0db35d4c7ea2b6f7098ee3e10474c6debf11c3a32f5e672f7d22283`), and logits across all 76 conditions. They are one predictor, not independent arms. RGP did not improve held-out accuracy or Brier over the recovered global/clean-only model.
- Sparse and quantized artifacts were reloaded into dense FP32 execution for evaluation. The measured file-size savings do not establish lower latency or hardware acceleration.

## Data and citation

CIFAR-100 is available from the [official CIFAR site](https://www.cs.toronto.edu/~kriz/cifar.html). CIFAR-100-C is distributed on [Zenodo](https://doi.org/10.5281/zenodo.3555552); the corruption benchmark paper is [Hendrycks and Dietterich, ICLR 2019](https://openreview.net/forum?id=HJz6tiCqYm). See `paper/references.bib` for the verified bibliography. Respect dataset/checkpoint terms. No dataset images, checkpoints, or raw logits are included here.

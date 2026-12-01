# Five-minute demonstration plan

## Goal

Demonstrate live inference with the same input across the Dense teacher and INT8 PTQ models. Presenter 2 operates the demo; Presenter 1 explains the results and RGP limitation. An unlabeled image prediction is not a calibration measurement.

## Before the presentation

1. Export TorchScript versions of the exact final **Dense teacher** and **INT8 PTQ** checkpoints. Copy them onto the laptop and add their paths to `outputs/termii_starter/deployment.json` using `deployment.example.json`.
2. Run `streamlit run scripts/demo.py`; confirm both checkpoints load, produce finite `[1,100]` logits, and match stored reference logits on several CIFAR-100 examples. Rehearse the full sequence with the presentation laptop.
3. Prepare a new local input and one saved corrupted **image**. The corrupted image may be precomputed; the demo must run each checkpoint on it during the presentation.
4. The package currently contains **no TorchScript checkpoint exports or `deployment.json`**, so no model is verified loadable from this package yet. Do not describe live inference as ready until steps 1–2 pass.
5. Keep the Step 7 manifest/logits available as a clearly labeled backup replay, and test the room laptop, display adapter, and local files.

## Five-minute run-of-show

- **0:00–0:45 — Presenter 1:** State the task and introduce the Dense vs PTQ live comparison.
- **0:45–1:30 — Presenter 2:** Choose a new input and run both preloaded checkpoints live; Presenter 1 explains top-1 and confidence.
- **1:30–2:30 — Both:** Select the same saved corrupted image and run both checkpoints again live. Presenter 1 interprets the outputs.
- **2:30–3:30 — Presenter 1:** Show the measured aggregate: dense 86.87 MB and PTQ 22.35 MB; both have 88.60% clean accuracy, and mean 75-condition corruption accuracy is 68.24% vs 68.23%.
- **3:30–4:20 — Presenter 1:** State the negative result: RGP did not beat clean-only control. RGP and random-labelled are identical artifacts with identical logits, so they are not independent arms.
- **4:20–5:00 — Both:** Close with one seed, 2,000 clean test images, and no runtime-acceleration claim; invite questions.

## If model exports are unavailable

If the model exports are unavailable, use the saved raw logits as a backup replay of recorded predictions and say so on screen. A saved corrupted image is still compatible with live inference if the checkpoints run on it during the presentation. Do not call saved logits live inference or treat arbitrary web images as benchmark evidence. If neither checkpoints nor logits are available, use the final table and disclose the missing artifact.

## Likely questions

- **Did RGP work?** No measured advantage was found over clean-only control, and RGP/random were the exact same exported model.
- **Why did PTQ retain accuracy?** The measured weight-only INT8 export retained accuracy on this seed/subset; more seeds and full test evaluation are needed before generalizing.
- **Does a smaller file run faster?** Not established. Sparse/quantized artifacts were evaluated after reload into dense FP32 execution.
- **Is ECE alone enough?** No. Interpret it with accuracy, NLL, Brier score, and AURC; low ECE on a weak model is not a reliability win.
- **What is still needed?** Independent seeds, the full clean test set, an independent calibration set, distinct controls, and actual sparse/quantized hardware timing.

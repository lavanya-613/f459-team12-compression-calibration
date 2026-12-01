# Protocol and scope

- Dataset: CIFAR-100, with CIFAR-100-C common corruptions.
- Training seed: 0 only. The intended three-seed/full-test protocol and device-latency experiment were not completed.
- Clean test evaluation: fixed, class-balanced 2,000-image subset (20 per class), not the full 10,000-image test set.
- Corruption evaluation: all 15 corruption types at five severities, 75 conditions; 2,000 images per condition.
- Search/development inputs: clean plus three Gaussian-noise and three Gaussian-blur settings. Weather/digital conditions were held out from search.
- Calibration: fitted on a 1,500-image CIFAR-100 training-development partition; this is not a separate independent calibration/test split.
- Export size: measured on saved files. Sparse/INT8 artifacts were evaluated after FP32 reload, so runtime acceleration was not measured.
- RGP protocol: post-recovery forward-only search with fixed K=2,448,888, a one-percentage-point clean-development accuracy floor relative to the recovered parent, seven search conditions, and zero additional training epochs.
- Control audit: RGP and random-control artifacts are identical. They must not be reported as an independent method comparison.

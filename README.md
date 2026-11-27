# Transformer-Mamba-LMTF-Reproduction

Version 1.0 · Maintainer: Jiawei Zhang

This repository contains the reader implementation and the complete compact ETTh1 scientific records for *Transformer and Mamba Models for Long-Term Multivariate Time-Series Forecasting: A Review*. From the repository root, run the standard-library statistics check:

    cd candidate
    python -B record_stats.py

See [the reader manual](candidate/README.md) for the 17 pinned upstream source files, environment checks, forecast error recomputation, original-checkpoint replay, training, timing and diagnostics. The candidate/science directory is already populated in this repository. For larger resources use [release v1.0](https://github.com/zhangjiawei721/Transformer-Mamba-LMTF-Reproduction/releases/tag/v1.0). Extract the weights or predictions beside candidate/ and preserve their directories. Verify downloads with PACKAGE_SHA256.sha256. The five archives and endpoint map are described in the reader manual.

Study-authored experimental code is available under MIT to the extent covered by the author's rights. Scientific records, forecasts and 32 model weights are licensed under CC BY 4.0. Third-party components retain their own terms. See [LICENSE](LICENSE), [file-level scope](LICENSE_SCOPE.tsv), [third-party notices](THIRD_PARTY_NOTICES.md) and [citation](CITATION.cff).

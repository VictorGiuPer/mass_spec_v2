# Peak separation in LC-MS data

Code from my bachelor thesis at the University Medical Center Groningen: separating overlapping peaks in two-dimensional liquid chromatography–mass spectrometry (LC-MS) data.

## Pipeline

1. **Generate:** simulate LC-MS data on irregular retention-time × m/z grids with known Gaussian peaks (`src/generation`), so every method can be scored against a ground truth.
2. **Detect:** find regions above an intensity threshold, grow them with flood fill and flag suspicious regions that may hide overlapping peaks (`src/detection`).
3. **Deconvolve:** separate overlapping peaks with three unsupervised methods (`src/deconvolution/methods`):
   - Gaussian mixture models with BIC-based model selection
   - Wavelet-based peak finding
   - Ridge walking
4. **Compare:** benchmark the methods on accuracy, precision and runtime (the `real_LCMS_*` scripts and the notebook).

Module documentation is in `docs/`; tests are in `tests/`.

Stack: Python, NumPy, SciPy, scikit-learn, Jupyter.

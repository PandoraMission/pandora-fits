# Demos

Example notebooks that use `pandorafits` on real Pandora Level 2 and Level 3 files. The data are not included in this repository; set the file or folder path near the top of each notebook (the saved outputs come from the files named in each notebook).

| Notebook | What it shows | Input |
|---|---|---|
| `01_visda_reduction.ipynb` | VISDA photometry of one file: aperture flux, frame flags (pointing settle, off-target co-adds), the target's centroid against the position predicted from the pointing, decorrelation against the centroid, and the measured precision against the expected photon, background and read noise for single co-adds and binned in time. Saved outputs: HD 189733 b, 2026-09-22 01:10 UTC. | One VISDA Level 2 file (`*_VisSci_*_l2.fits`) |
| `02_nirda_reduction.ipynb` | NIRDA spectra of one file: bad pixels masked and filled from the trace profile instead of dropping whole rows, temporal outlier replacement, contaminated rows marked, median and flux-calibrated spectra, white light curve, and the measured precision per wavelength against the expected noise. Saved outputs: the same HD 189733 b observation. | One NIRDA Level 2 file (`*_InfImg_*_l2.fits`) |
| `03_level3_products.ipynb` | One Level 3 file: frame QUALITY bits and thresholds, NIRDA spectra (median spectrum, aperture width, filled fraction, white light curve), VISDA photometry, centroids and pixel stamp, and the per-frame vectors (background, widths, attitude-predicted positions). Saved outputs: HD 209458 b, 2026-11-26 01:38 UTC, in transit. | One Level 3 file (`*_l3.fits`) |

The per-file methods were chosen by testing on the 2026 data: for NIRDA, masking and filling bad pixels from neighboring rows of the same frame recovers wavelengths without adding noise; for VISDA, masking pixels inside the moving image of the star increases the scatter, so flagged pixels are kept and the jitter is removed by decorrelation instead.

The analysis of a visit or several visits (light curves, systematics, depths, spectra) is in pandora-analysis, with its demos; `level2_visit_analysis.ipynb` there is the earlier Level 2 version of that analysis.

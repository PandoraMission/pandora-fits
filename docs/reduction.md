# Reduction: what each level does

`pandorafits` takes one observation from raw files to Level 3. An observation is the data of one target that is continuous in time: one file from each detector, the near-infrared detector assembly (NIRDA, a slitless spectrograph) and the visible detector assembly (VISDA, an imager). Levels 0 to 3 use only the science files, their headers and the pointing database. They use no telemetry or engineering data, and they need no knowledge of a transit.

```python
import pandorafits as pf

level2 = {
    name: pf.open(path).to_level1().to_level2()
    for name, path in [("NIRDA", nirda_path), ("VISDA", visda_path)]
}
level3 = level2["NIRDA"].to_level3(level2["VISDA"])
```

| Level | Content |
|---|---|
| 0 | Raw files from the spacecraft |
| 1 | The same counts, reorganized, with full headers |
| 2 | Calibrated count rates per frame, with QUALITY, BACKGROUND, the world coordinate system (WCS) and per-frame pointing |
| 3 | One file per observation: NIRDA spectra, VISDA photometry and pixel stamps, per-frame shapes and frame flags |
| E | Engineering and payload telemetry around each Level 0 file (separate, used by `pandora-analysis`) |

## Level 1

- **NIRDA:** only complete integrations are kept (truncated files lose their last partial one). Frames are reshaped to integrations by groups by reads, with the time and exposure time of each read. The counts stay 16-bit integers, so they are stored without loss.
- **VISDA:** the regions of interest (ROIs) are cut out of the downlinked frames into a cube per ROI.

## Level 2

Common steps: target and pointing from the Level 0 database, the WCS, the onboard attitude samples (ASTROMETRY), Gaia catalog values, per-frame pointing (VECTORS), QUALITY, the scene aperture (APERTURE) and BACKGROUND.

- **VECTORS:** the attitude samples within each exposure are averaged. Single-sample glitches (more than 60 arcsec in RA or Dec, or 1 deg in roll, from the median of 5 neighboring samples) are left out first.
- **QUALITY:** the pandoraref bad-pixel map.

**VISDA**

1. Field ROIs with a star detected at 10 sigma are kept in `FIELD_*` extensions, calibrated like the target.
2. The target ROI is the one that holds the target's catalog position.
3. Bias subtracted (pandoraref, times the frames per co-add), then divided by the exposure time: ct/s.
4. BACKGROUND: per frame, the median of pixels outside the aperture, unflagged and below 5 sigma in the median image.

**NIRDA**

1. Rates from consecutive groups (difference sampling). In files with every read saved, the reads of each group are averaged first, as done onboard for the other files.
2. Classical nonlinearity corrected with the pandoraref coefficient.
3. Divided by the pandoraref flat (the 120 K Penguin flat).
4. Wavelength of each row: the pandoraref table, shifted to the measured red filter edge of the trace (at most 6 rows).
5. BACKGROUND: per frame and row, the median of that row's sky pixels, without the two edge columns on each side.
6. Temporal outliers (cosmic rays, jumps) more than 7 robust standard deviations from a 7-frame running median, after BACKGROUND is removed, are replaced by that median; their number is in `NOUTLIER`.

## Level 3

One file per observation, from the two Level 2 files alone. An incomplete observation has only one detector's extensions.

**NIRDA spectra** (NIRDA_FLUX, frames by rows; NIRDA_TRACE per row)

1. Trace: a quadratic fit to the flux-weighted centroids of the median image, over the rows between 0.9 and 1.6 um.
2. Aperture: the point spread function (PSF) has two lobes. The aperture keeps both: the lobe separation plus 3 lobe widths beyond each lobe center at mirror temperature difference 2.7 K, the in-flight 99th percentile (pandorapsf `lobe_aperture_width`). It is 12.2 columns wide at 0.95 um and 8.4 at 1.55 um. Edges are fractional.
3. Masked pixels (flagged pixels and the 4 neighbors of each, once, and telegraph pixels whose scatter is 5 times the expected noise) are filled from up to 3 rows above and below, or else from the spatial profile. Rows where filled pixels carry more than 60% of the flux are NaN.
4. The flux in each row is the sum of SCIENCE minus BACKGROUND over the aperture.

**VISDA photometry** (VISDA_FLUX)

- Circles of radius 10, 12 and 15 pixels about the median centroid: `FLUX_U*` keep every pixel; `FLUX_R*` leave out flagged pixels farther than 9 pixels from the star.
- `FLUX_A`: the APERTURE target pixels grown by 2 pixels.
- VISDA_STAMP: SCIENCE minus BACKGROUND, 33 by 33 pixels about the target, per frame, for pixel-level decorrelation (PLD).
- Field stars: the same photometry and shapes per field ROI (VISDA_FIELDS, VISDA_FIELD_FLUX).

**Per-frame vectors** (`NIRDA_FRAMES`, `VISDA_FRAMES`)

These are the regressors that `pandora-analysis` uses for systematics.

| Column | NIRDA | VISDA |
|---|---|---|
| `COLUMN` | Flux-weighted trace column | Centroid column |
| `ROW` | | Centroid row |
| `ROWSHIFT` | Shift of the spectrum along the rows | |
| `WIDTH` | Trace width [columns] | PSF width [pix] |
| `ELONG`, `SKEW` | | PSF elongation and skew |
| `CORE3`, `CORE5`, `CORE8` | | Flux within 3, 5 and 8 pixels over the flux within 15 |
| `CAPTURED` | | Flux in the 12-pixel circle over the flux within 15 pixels of the centroid |
| `EDGE` | | Fraction of the flux on the ROI edge |
| `BACKGROUND` | Median over rows | Per frame |
| `POSX`, `POSY` | Target position predicted from the attitude | Same |

**Frame QUALITY bits** (cuts that need no transit; defined by `QBIT<n>` cards)

| Bit | Name | Set when |
|---|---|---|
| 1 | SETTLING | NIRDA: within 2 minutes of the file's first frame |
| 2 | BACKGROUND | Background more than 40 ct/s/pixel above the observation's 10th percentile (`BKGQUIET`) |
| 4 | POINTING | NIRDA: trace column more than 0.5 column from its median, or the spectrum shifted more than 0.5 row. VISDA: centroid more than 1 pixel from its median, or CAPTURED below 97% of its median |
| 8 | ROI_EDGE | VISDA: more than 1% of the flux on the ROI edge |

## Adjusting

| What | Where |
|---|---|
| NIRDA aperture | `extract_spectra(aperture="lobes" or "box", box_width=12, lobe_dt=None, lobe_margin=3)`; Level 3 uses the lobes |
| NIRDA nonlinearity, all-reads averaging | `difference_sample(linearize=True, average_reads=True)` |
| Temporal outlier clip | `_replace_temporal_outliers(sigma=7, frames=7)` |
| VISDA circle radii | `aperture_photometry(radii=(10, 12, 15))` |
| QUALITY limits | `level3.MAX_BACKGROUND`, `BACKGROUND_PERCENTILE`, `MAX_OFFSET`, `MIN_CAPTURED`, `MAX_EDGE`, `SETTLING_MINUTES` |
| Stored float images | `float_compression` setting: `float32` (default), `float64` or `quantized` (lossy). The first two are stored without loss |

## Left to `pandora-analysis`

Visits and time series, telemetry, normalization, systematics models, transit fits, spectra and variability: see [`pandora-analysis`](https://github.com/jrenaud90/pandora-analysis).

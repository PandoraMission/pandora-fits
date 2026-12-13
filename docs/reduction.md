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

## Files processed

Every NIRDA (`InfImg`) and VISDA (`VisSci`) file is processed, from any date. The database crawls skip pandorafits products, files in `engineering_data` or `staging` folders (`database.BANFOLDERS`) and Project Penguin files (`database.BANSTRINGS`): flat-field exposures pointed at the Earth, with no target star, from which the pandoraref NIRDA flat is made.

The readout changed during commissioning. Each setting is read from the header, so the earlier files need no special handling except where noted.

| Period (2026) | NIRDA window, column and row of its corner (frame time) | VISDA |
|---|---|---|
| January 22-29 | 512 by 1024 at (1536, 512) (5.376 s), one group, every read saved (3I/ATLAS) | One 1280 by 1280 region; onboard astrometry all zero |
| March 12-13 | 80 by 400 at (1968, 824) (369.84 ms), 6 groups, one reset and no drop before the first group | No `STAR_TABLE` |
| April 6-10 | 80 by 400 at (1855, 1107), 2 groups; the target is about 80 columns left of the window | |
| April 13 to June 2 | 80 by 400 at (1737, 907), 6 groups | TOI-3235b (April 29 to June 12): no ROI on the target |
| June 11 to August 15 | 80 by 250 at (1737, 962) (231.84 ms), 6 groups in June, then 2 | 5 frames per co-add from May 30 to July 11 (otherwise 50); in July most ROIs leave out the target |
| From August 18 | 80 by 256 at (1737, 959) (237.36 ms), 2 groups (3 or 4 on some days in late November) | 50 to 128 pixel ROIs |

Files that cannot give the target's data raise an error at Level 1 or 2, so the observation's Level 3 holds the other detector only:

- **NIRDA window corner recorded as (0, 0)** (files that save every read, March to June): the window is the one commanded around them. Level 1 takes the corner of the nearest files of the same window size before and after (within 14 days, the same corner on both sides), or of a file of the same target within 3 hours when only one side has one (`nirda.recovered_window_corner`, primary COMMENT "Window corner taken from neighboring files."). Level 2 keeps the file only when the red filter edge confirms the target row (`WAVSRC = 'EDGE'`). The June 2026 files of WASP-178 b, WASP-69 b and TOI-3235 b (80 by 250) match the files around them at (1737, 962) to the column and row. Without such neighbors (the March 2 HD 73583 b files, which hold no target trace) Level 1 raises an error.
- **Target outside the NIRDA window** (April 6-10): the window holds another star's spectrum. Level 2 raises an error (`_check_target_in_window`).
- **No VISDA ROI on the target** (the TOI-3235b files and most HD 189733b files of July): the onboard software placed every ROI on another star, so the target was not downlinked. Level 2 raises "Can not find target ROI".
- **No star in any VISDA ROI** (13 TOI-561b files, 2026-03-12 20:46 and 2026-04-13 19:29 to 04-14 16:27): the onboard attitude was wrong, and the NIRDA files show no target trace either. Their VISDA Level 2 fails as above or holds no star, and the NIRDA Level 3 holds no target signal.

The other early files are processed as the later ones, with these differences:

- **March VISDA files without `STAR_TABLE`:** the field stars are identified with Gaia DR3 (offline catalog) through the file's WCS. The Level 2 `FIELD_TABLE` card `CATSRC` says which catalog was used (`STAR_TABLE` or `GAIA_DR3`); with Gaia, `CATMAG` is Gaia G (the onboard magnitudes are about G + 0.13).
- **NIRDA files with 6 groups:** every group pair gives a rate. In the March files, which read the first group right after the reset, the first rate of each integration is 40 to 50% above the last; in all 6-group files of bright stars the trace core saturates after the second group.
- **January 3I/ATLAS files** have no onboard astrometry, so their WCS cannot come from the attitude.

## Level 1

- **NIRDA:** only complete integrations are kept (truncated files lose their last partial one). Frames are reshaped to integrations by groups by reads, with the time and exposure time of each read. Read times count frames from the file start (`CORSTIME`, `FINETIME`) through the resets, drops and reads of the readout. A frame lasts (`ROISIZEX` + 12) x (`ROISIZEY` + 2) pixel times of 10 us, which is 237.36 ms for the 80 by 256 science window; the header's `FRMTIME` (237) is this time truncated to whole milliseconds and is used only when the two disagree. The counts stay 16-bit integers, so they are stored without loss.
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
6. BACKGROUND_SHAPE: a static correction (row, column) for sky that is not flat along a row, such as the halo of Saturn around Titan. A polynomial in column (degree 0 to 3) is fitted to the sky of the median image within 26 columns of the expected trace, leaving out the trace, pixels within 2 columns of an aperture and clipped sources. Its degree is the lowest that predicts the sky next to the sources within 30% of the best degree, tested on rows averaged in blocks of 8; each row's fit pools 3 rows on each side. The correction is this fit minus the BACKGROUND median of the median image (zero beyond the window). It is applied only when the fit predicts the sky next to the sources at least 2 times better than a flat row (`BKGGAIN`); otherwise it is zero and `BKGDEG` is 0. On the flat skies of the tested stars it is zero: a correction made file by file would change between the files of a visit and make the flux jump. The sky of a pixel is BACKGROUND plus BACKGROUND_SHAPE (`sky_model`). Header cards: `BKGDEG` (degree), `BKGGAIN`, `BKGCLIP` (clipped pixels), `BKGNSKY` (pixels in the fit).
7. Temporal outliers (cosmic rays, jumps) more than 7 robust standard deviations from a 7-frame running median, after the sky is removed, are replaced by that median; their number is in `NOUTLIER`.

## Level 3

One file per observation, from the two Level 2 files alone. An incomplete observation has only one detector's extensions.

**NIRDA spectra** (NIRDA_FLUX and NIRDA_FLUX_APER, frames by rows; NIRDA_TRACE per row)

1. Trace: a quadratic fit to the flux-weighted centroids of the median image, over the rows between 0.9 and 1.6 um.
2. Masked pixels: flagged pixels and the 4 neighbors of each (once), and telegraph pixels whose scatter is 5 times the expected noise. The pixel noise is a + b level, fitted to the scatter of frame differences (`NOISEA`, `NOISEB`). Telegraph pixels are measured on the steady frames only, from the differences of consecutive steady frames: after the 2-minute settling time, with the trace within 0.5 column of its median and the spectrum within 0.5 row (the Level 3 SETTLING and POINTING tests, measured before the mask). With fewer than 20 such differences, the 20 consecutive pairs nearest the median pointing are used. Over all frames, a pointing excursion made the trace pixels look noisy.
3. Residual background (`BKGRESID`): the median of the unmasked pixels more than 12 columns from the trace, 2 columns away from the subarray edges, in the median image after the sky is removed. It is taken out of the median image before the spatial profile is measured.
4. Spatial profile: each row's flux within 7 columns of the trace, normalized, then a running median over 21 rows.
5. NIRDA_FLUX: the optimal (profile-weighted) extraction of Horne (1986). Each pixel of a row is weighted by its profile over its variance, at the row's flux in the median image, so the weights are fixed for the file. Masked pixels get zero weight. Each frame uses its own profile, shrunk toward the median image's profile in proportion to the noise of the frame profiles (`frame_profiles`): a bright star's profile follows the pointing jitter, a faint star's stays that of the file (`SHRINKW`, 1 and 0). Rows whose masked pixels hold more than 60% of the profile are NaN.
6. NIRDA_FLUX_APER: the sum of SCIENCE minus the sky (BACKGROUND plus BACKGROUND_SHAPE) over an aperture that keeps both lobes of the point spread function (PSF): the lobe separation plus 3 lobe widths beyond each lobe center at mirror temperature difference 2.7 K, the in-flight 99th percentile (pandorapsf `lobe_aperture_width`). It is 12.2 columns wide at 0.95 um and 8.4 at 1.55 um, with fractional edges. Masked pixels are filled from up to 3 rows above and below, or else from the spatial profile. Rows where filled pixels carry more than 60% of the flux are NaN.
7. Contamination (`CONTAM`): the flux 7 to 12 columns from the trace on both sides (the guard band) over the aperture flux, per row in NIRDA_TRACE and summed over 0.9 to 1.6 um in the NIRDA_FLUX header. A neighbor's spectrum next to the trace raises it; a clean bright star reads about 0.02 from its own PSF wings.

NIRDA_TRACE columns: `ROW`, `WAVELENGTH`, `COLUMN` (trace center), `APWIDTH` (aperture width), `FILLED` (fraction of the aperture flux in filled pixels), `MASKED` (fraction of the profile in masked pixels), `BKGRESID` and `CONTAM`.

Compared with the lobe aperture, the optimal extraction cuts the NIRDA channel errors of WASP-52 b (J = 10.6, sky-limited) from 4800 to 2540 ppm and its white-light error from 3310 to 2360 ppm; on HD 209458 b (J = 6.6) they stay at 150 and 190 ppm. A profile from the median image alone is best for WASP-52 b and worst for HD 209458 b, whose profile follows the pointing jitter; a profile per frame is the reverse. Shrinking each frame's profile toward the median one does nearly as well as the better of the two on both stars.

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
| `GROUPDIFF` | Position of the frame within its integration: 0 for group 1 minus group 0, up to `GRPS` - 2; -1 when Level 2 has no `INTEGRATION` | |
| `WIDTH` | Trace width [columns] | PSF width [pix] |
| `ELONG`, `SKEW` | | PSF elongation and skew |
| `CORE3`, `CORE5`, `CORE8` | | Flux within 3, 5 and 8 pixels over the flux within 15 |
| `CAPTURED` | | Flux in the 12-pixel circle over the flux within 15 pixels of the centroid |
| `EDGE` | | Fraction of the flux on the ROI edge |
| `BACKGROUND` | Median over rows | Per frame |
| `POSX`, `POSY` | Target position predicted from the attitude | Same |
| `JITLO`, `JITHI` | Pointing jitter [arcsec] below and above 1 Hz within the frame, from the 5 Hz attitude samples (`ASTROMETRY`) | Same |
| `EARTHANG` | Angle from the boresight to the Earth center [deg] | Same |
| `VITLMISS` | Attitude samples missing in the frame | Same |

The `NIRDA_FRAMES` header also holds the cold tip temperatures that the NIRDA Level 0 header records at the start of the file, `TCLDTIP1` and `TCLDTIP2` [K]. A Level 3 file has one NIRDA file, so these are that file's values. They come from the science file's header, not from telemetry. pandora-fits sets no QUALITY bit from them; pandora-analysis cuts files whose cold tip 2 is above 128 K (cut `coldtip`).

It also holds the read pattern of the NIRDA file: `GRPS`, `READS`, `GRPSAVGD`, `RESETS1`, `RESETS2`, `DROPS1`, `DROPS2` and `DROPS3`. Level 2 makes `GRPS` - 1 frames per integration, one per pair of consecutive groups, and their level depends on their place in the ramp: the first difference reads 3 to 20% higher than the second in the 3-group files of GJ 367 b and HD 260655, and the 6-group files of WASP-17 b and HD 73583 b decline by 62 and 72% from the first difference to the last. pandora-analysis brings the frames of each `GROUPDIFF` to one level.

**Frame QUALITY bits** (cuts that need no transit; defined by `QBIT<n>` cards)

| Bit | Name | Set when |
|---|---|---|
| 1 | SETTLING | NIRDA: within 2 minutes of the file's first frame |
| 2 | BACKGROUND | 0.003 (`BKGERR`) times the background excess over the observation's 10th percentile (`BKGQUIET`), summed over the aperture (`BKGAREA`: the NIRDA aperture widths, or the 12-pixel VISDA circle), is more than the frame's photon noise of the target and the quiet sky. `MAXBKG` is the median allowed excess |
| 4 | POINTING | NIRDA: trace column more than 0.5 column from its median, or the spectrum shifted more than 0.5 row. VISDA: centroid more than 1 pixel from its median, or CAPTURED below 97% of its median |
| 8 | ROI_EDGE | VISDA: more than 1% of the flux on the ROI edge |
| 16 | FILLED | NIRDA, every frame: `FILLFRAC`, the mean filled fraction of the 0.9 to 1.6 um rows (NIRDA_TRACE `FILLED`), above `MAXFILL` (0.05). Typical files have 0.015 to 0.02 |

## Adjusting

| What | Where |
|---|---|
| NIRDA aperture | `extract_spectra(aperture="lobes" or "box", box_width=12, lobe_dt=None, lobe_margin=3)`; Level 3 uses the lobes |
| NIRDA optimal extraction | `nirda.PROFILE_HALF_WIDTH`, `PROFILE_SMOOTH_ROWS`, `NOISE_FIT_LEVEL`; guard band and residual background `GUARD_BAND`, `EDGE_COLUMNS` |
| NIRDA nonlinearity, all-reads averaging | `difference_sample(linearize=True, average_reads=True)` |
| Temporal outlier clip | `_replace_temporal_outliers(sigma=7, frames=7)` |
| VISDA circle radii | `aperture_photometry(radii=(10, 12, 15))` |
| NIRDA sky shape | `background.MIN_GAIN`, `WING_DISTANCE`, `NEAR_DISTANCE`, `DEGREE_TOLERANCE`, `DEGREES`, `NIRDA_WINDOW`, `ROW_BIN`, `ROW_HALF` |
| QUALITY limits | `level3.BACKGROUND_ERROR`, `FLAG_RADIUS`, `BACKGROUND_PERCENTILE`, `MAX_OFFSET`, `MIN_CAPTURED`, `MAX_EDGE`, `SETTLING_MINUTES`, `MAX_FILL` |
| Frames of the telegraph mask | `nirda.MASK_SETTLING_MINUTES`, `MASK_MAX_OFFSET` (same as the Level 3 tests), `MIN_MASK_FRAMES` |
| Stored float images | `float_compression` setting: `float32` (default), `float64` or `quantized` (lossy). The first two are stored without loss |

## Left to `pandora-analysis`

Visits and time series, telemetry, normalization, systematics models, transit fits, spectra and variability: see [`pandora-analysis`](https://github.com/jrenaud90/pandora-analysis).

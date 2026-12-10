# Changes

Notable changes to `pandorafits`, newest version first. Every change that affects users, file contents or the API gets a line under the version in development.

## v0.10.0 (in development)

### Changed Level 2 values (regenerate Level 2 files)

- `TIME` is the middle of each exposure for NIRDA (1.9 s earlier than before) and VISDA (half a co-add later), marked by `TIMEPIXR = 0.5` in the `TIME` header; the pointing in `VECTORS` is averaged over each exposure. Regenerate Level 1 files too; files without `TIMEPIXR` use the old convention.
- NIRDA `BACKGROUND` leaves out the subarray edge columns and clips sources per row; it was 0.6 to 1.0 ct/s/pixel too high.
- `APERTURE`, `MODEL_IMAGE` and `CONTAM`/`TOTAP`/`COMPLTE` scale the scene stars by each detector's own band and zero point (2MASS J for NIRDA, Gaia BP for VISDA, from pandoraref's `MAG_SRC`). Stars without that magnitude get zero flux, counted in the new `APERTURE` cards `MAGSRC` and `NOMAG`.
- The NIRDA `aperture` property keeps every row and excludes only QUALITY-flagged pixels (affects `APCOMP1`, `TARGCOMP`, `LC_MED`).
- Truncated NIRDA files keep every complete integration; their `FRMSTOT` is a frame count.
- The stored WCS is the one used for `POSX`/`POSY`, `VECTORS` and `APERTURE`.
- RA and roll are averaged on the circle (Level 0 database, `VECTORS`, WCS center); `target_sep` is the angular separation on the sky (changes `ONTARG`, `TARGTIME`).
- NIRDA `SCIENCE` rates are corrected for the classical nonlinearity (pandoraref beta, 2.6e-6 /DN): about +1.7% at 1,000 ct/s and +0.17% at 100 ct/s. The new primary card `NLBETA` holds the beta applied; `difference_sample(linearize=False)` skips it.
- NIRDA `SCIENCE` rates are divided by the pandoraref flat (Penguin 120 K, 0.8% pixel-to-pixel), before `BACKGROUND`. `_divide_flat` skips only zero flat pixels, not every column that holds one.
- NIRDA `SCIENCE` values more than 7 sigma from their pixel's 7-frame running median (after removing `BACKGROUND`) are replaced by that median; the new primary card `NOUTLIER` counts them.
- NIRDA `WAVELENGTH_SOLUTION` is anchored on the red filter edge of the median spectrum when it lies within 6 rows of the WCS prediction (typically 2-3 rows below it, so wavelengths move by about 2.5 rows); otherwise on the WCS. New cards `WAVSRC` (`EDGE` or `WCS`) and `WAVPOSY` (the target row used).
- Floating-point images (`SCIENCE`, `BACKGROUND`, `MODEL_IMAGE`, `FIELD_SCIENCE`, `FIELD_BACKGROUND`, Level 3 `VISDA_STAMP`) are stored as the new config setting `float_compression` chooses: `float32` (default; rounded to float32, then compressed losslessly), `float64` (lossless) or `quantized` (the old storage: RICE, rounded to 1/16 of each row's noise). `writeto(float_compression=...)` overrides it. Level 2 files grow about 2 times with `float32` and 4 to 5 times with `float64`.
- NIRDA `VECTORS`: attitude samples more than 60 arcsec (RA, Dec) or 1 deg (roll) from the median of their 5 neighbors are left out of the exposure averages (`utils.attitude_glitches`).
- NIRDA files that save every read (`GRPSAVGD = 0`) are averaged over the reads of each group before differencing, as onboard averaging would (`difference_sample(average_reads=False)` keeps every read).
- SOC report scores: `TARGCENT` replaced by `TCENT10`/`TCENT20`/`TCENT30`; `TARGCOMP` compares fractions; missing catalog values are written as -99 (magnitudes) or -1 (Teff, log g).

### Fixed

- NIRDA Level 1 `SCIENCE` keeps the Level 0 counts as `uint16`, compressed losslessly (it was quantized float64, off by ~8 DN). Regenerate Level 1 files. Cast to float before subtracting reads.
- Database crawls on Windows: Level 0 entries stored the full path as the file name and an empty folder, so re-crawls failed and duplicate downloads were not skipped. Rebuild Level 0 databases made on Windows.
- Files in `engineering_data` or `staging` folders are skipped by the crawls, as intended; banned folder names are now a separate list, `BANFOLDERS`, matched only against folders below `DATA_DIR`.
- Engineering and payload telemetry databases ingest every day (only one day was kept), match columns by name, update days that are re-ingested, and work on Windows. Rebuild these databases.
- Engineering and payload `jd` is documented as TAI (the packet time scale, 37 s ahead of UTC). Level E tables carry `TIMESYS = 'TAI'`, and Level E windows convert the UTC file start to TAI (they were 37 s early).
- Level E files are written when a telemetry column has no values in the window (it failed). Telemetry tables keep their SQL types: missing `INT` values are `TNULL`, and `pldCceVoltageMotor1/2` are `FLOAT` (they were declared `INT`).
- Level 0 observation pairing: a NIRDA file belongs to the same-target VISDA file whose time span it overlaps most (NIRDA can start up to 17 min earlier; the fixed windows missed some pairs). NIRDA files without a partner are incomplete observations. NIRDA targets come from the paired, or else the nearest, VISDA file of the target (86 of 1016 had none). `ra`/`dec`/`roll` are the mean attitude within each file's own span, or the nearest same-target file's within a day (31 NIRDA files had none, so Level 1 failed). Hash keys are recomputed. NIRDA `exptime` counts only complete integrations. Rebuild Level 0 databases.
- The Level 0 and astrometry crawls skip pandorafits products (`*_l1.fits` to `*_l3.fits`, `*_eng.fits`) saved next to the raw files; they were read as Level 0 files (`database.is_product`).
- Level E windows start at the file's own start, not its observation's.
- Level E no longer reprocesses recent files on every run (or files with bad checksums); a remade engineering file replaces its entry.
- Chunked processing (`nchunks`, `chunk`) assigns each file to a chunk by a stable hash of its name, so chunks no longer skip or repeat files as other chunks finish.
- `writeto` writes fresh checksums by default and sets `NEXTEND`; the Level 2 `ASTROMETRY` header no longer repeats `EXTNAME` or carries stale checksums.
- A calibration step (bias, dark, flat, ...) is not applied twice.
- `SNRInspector` no longer crashes on an empty target aperture; an empty aperture is logged.
- `get_bkg` used `np.median` on masked arrays, which ignores the mask.
- `_append_wavelength` without `VECTORS`, and `panels_to_cube` for borderless panels.
- Database `ATTACH` statements pass the attached database path as a parameter and use each class's `db_path`, so a database moved with `db_path` attaches its partner (they used the module folder constants).
- `PRECSN` scales the RA error by cos(Dec); `TARGTIME` uses the frame cadence (it used the exposure time); `get_sizes` no longer counts the Level 3 database twice; `astrometry.target_list` no longer returns `dpc_hash_key`.
- Random bintable values for the `E`, `J`, `I` and `L` column formats (dummy files).

### Added

- Level 3: one file per observation (`Level3HDUList`, `formats/level3/level3.xlsx`), made by `Level3HDUList.from_level2(nirda, visda)` or `to_level3(partner)` on a Level 2 file. It holds the target, catalog and pointing cards, `HASNIRDA`/`HASVISDA`, `DATE-BEG`/`DATE-END`, and a `NIRDA_FRAMES` and/or `VISDA_FRAMES` table (mid-exposure `TIME`, `EXPTIME`, `FRAME`). `Level3DataBase` and `update_level3database` make one file per observation and remake it when a detector's file arrives later. The draft Level 3 templates (with transit columns) are removed.
- Level 3 NIRDA spectra: `NIRDA_FLUX` (flux per frame and row, ct/s) and `NIRDA_TRACE` (detector `ROW`, `WAVELENGTH`, trace `COLUMN`, aperture width `APWIDTH`, `FILLED` fraction per row), from `NIRDALevel2HDUList.extract_spectra`. `SCIENCE` minus `BACKGROUND` is summed in a box with fractional edges around a quadratic trace fit, as wide as both PSF lobes need (pandorapsf `lobe_aperture_width` at mirror dT 2.7 K: 12.2 columns at 0.95 um, 8.4 at 1.55 um; cards `APERTURE`, `LOBEDT`, `LOBEMARG`); `aperture="box"` gives a fixed box instead; QUALITY-flagged pixels, the four neighbors of each (grown once: pixels with only the pandoraref `NEIGHBOR` bit are not grown again, `nirda.quality_mask`) and telegraph pixels are filled from up to 3 rows above and below or from the spatial profile; rows more than 60% filled are NaN.
- Level 3 VISDA photometry: `VISDA_FLUX`, the target's flux per frame in soft-edged circles of 10, 12 and 15 pixels around its median position (`STARROW`, `STARCOL`), from `VISDALevel2HDUList.aperture_photometry`. `FLUX_R<radius>` leaves out QUALITY-flagged pixels more than 9 pixels from the star with their 8 neighbors; `FLUX_U<radius>` keeps every pixel. `FLUX_A` is the flux in the `APERTURE` target pixels grown by 2 pixels (`APERGROW`, `APERPIX`), every pixel kept; NaN if that aperture is empty.
- Level 3 VISDA field stars: `VISDA_FIELDS` (ROI, circle center `STARROW`/`STARCOL`, `EDGEDIST`, catalog `CATRA`/`CATDEC`/`CATMAG`) and `VISDA_FIELD_FLUX` (`FLUX_R`/`FLUX_U` 10, 12 and 15 per frame, one value per field star), from `VISDALevel2HDUList.field_photometry`, measured like the target (`visda.circle_photometry`).
- Level 3 per-frame columns: `NIRDA_FRAMES` adds the trace centroid `COLUMN` and `WIDTH`; `VISDA_FRAMES` adds the target's centroid `ROW`/`COLUMN`, PSF `WIDTH`/`ELONG`/`SKEW` (moments of pixels above 5% of the peak) and `CORE3`/`CORE5`/`CORE8` (flux within 3, 5, 8 pixels over 15); both add `BACKGROUND` and the attitude-predicted `POSX`/`POSY` (NaN without `VECTORS`). `VISDA_FIELD_FLUX` adds the same shape columns per field star. Positions are detector pixels.
- Level 3 frame flags: a `QUALITY` column in each FRAMES table, from the pipeline's frame cuts that need no knowledge of the transit, with the bits and thresholds in header cards (`QBIT<n>`, `SETTLMIN`, `BKGQUIET`, `MAXBKG`, `MAXOFF`, `MINCAPT`, `MAXEDGE`). Bit 1 `SETTLING` (NIRDA, first 2 minutes); 2 `BACKGROUND` (more than 40 ct/s/pixel above the observation's 10th percentile, `BKGQUIET`; scatter on HD 209458b is flat up to that excess); 4 `POINTING` (NIRDA trace more than 0.5 pixel from its median column or shifted along the rows; VISDA centroid more than 1 pixel from its median, or `CAPTURED` below 0.97 of its settled median); 8 `ROI_EDGE` (VISDA, `EDGE` above 1%). New inputs: NIRDA `ROWSHIFT` (`nirda.dispersion_shift`), VISDA `CAPTURED` and `EDGE` (also per field star).
- Level 3 VISDA pixel stamp for pixel-level decorrelation: `VISDA_STAMP` (SCIENCE minus BACKGROUND per frame, 33 x 33 pixels about the `VISDA_FLUX` circle center, NaN beyond the ROI; `STMPROW`/`STMPCOL` give the detector corner) and `VISDA_STAMP_QUALITY` (its QUALITY), from `VISDALevel2HDUList.target_stamp`.
- VISDA Level 2 keeps the field ROIs (all but the target's) that hold a detected star, calibrated like the target (bias times `FRMPCOAD`, divided by `EXPTIME`, pandoraref bad pixels): `FIELD_SCIENCE` (ROI, frame, row, column), `FIELD_QUALITY`, `FIELD_BACKGROUND` (sky per ROI and frame, away from the star) and `FIELD_TABLE` (ROI corner, star position, distance from the ROI edge, detection significance, and the matched onboard `STAR_TABLE` catalog star's RA, Dec and magnitude). VISDA Level 2 files grow about 7 times with 8 field ROIs. New `visda.detect_star`, `sky_background`, `smooth_image`; `processing.full_reference_image`.
- Demos: `demos/01_visda_reduction.ipynb`, `02_nirda_reduction.ipynb`, `03_level3_products.ipynb`. The Level 2 visit analysis demo moved to pandora-analysis (`demos/level2_visit_analysis.ipynb`).
- `utils.grow_mask`, `wrap_deg`, `circular_mean_deg`, `circular_median_deg`, `CircularMeanAggregate`; `processing.get_scene_flux`, `DetectorSkyScene`; `PandoraHDUList.exposure_windows`; `nirda.get_nirda_read_mid_times`; `utils.split_path`, `unique_by_name`; `database.BANFOLDERS`, `is_banned`; `database.mixins.ProcessingQueueMixins`, `file_chunk`; `nirda.get_nirda_acquired_duration`.
- Tests for the above; the dummy-file tests write to a temporary folder.
- `docs/reduction.md`: what each level does and the settings that adjust it.

### Dependencies

- Allows Python `>=3.9,<3.15`; CI also tests 3.14.
- New dependency `pandorapsf`, from the `soc-updates` branch of `jrenaud90/pandora-psf` (NIRDA lobe aperture); Level 3 records its version in `PPSOFTV`.
- `pandoraaperture` comes from the `soc-updates` branch of `jrenaud90/pandora-aperture` (Python 3.13+ and numpy 2.4 support). `pandorasat` is no longer a dev dependency.

# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),

## [0.7.0-beta] - 2026-12-08

### Added

- `keep_events` option to `relmt exclude`
- `discard_misfit` option to `relmt amplitude`
- `relmt align` option `--manual`
- `relmt align --predict` writes prediction misfits and correlations to MT
- `relmt plot-mt` colors by prediction misfits and correlations
- `--nocc` option to `relmt align`
- Negative `max_s_equations` means multiple of P equations
  summary
- `min_dynamic_range` may be None
- New function plot.plunge_distance()

### Changed

- `relmt align --pca` computes cross-correlations after PCA alignment
- `relmt align --predict` requires alignment iteration number
- `relmt align` creates new `align/` directories
- Amplitude filter method 'constrained' removed, now implicit in 'auto'
- MT summary file does not contain an event name column
- `mt.norm_rms` renamed `mt.residual_rms`
- Unkown configuration keys yield a warning, not an error
- Removed options to write out S lag times

### Fixed

- `angle.hash_plunge_table` handles too distant stations and airquakes
- `relmt plot-amplitude --exclude` hides exluded waveforms
- `relmt amplitude` does not yield negative amplitudes
- All dB values are amplitude dB
- Plotting routines close figures when finished
- Bootstrapped RMS are normalized correctly
- Residuals are computed correctly

## [0.6.0-beta] - 2026-06-29

### Added

- Config option 'exclude_files' to specify which exclusion files to consider
- `relmt admit` has new option `--post`
- Amplitude filter method 'constrained'
- `relmt plot-mt` has additional coloring and sorting options
- `relmt plot-amplitude` now plots residuals

### Changed

- MT summary file reports residuals and scalar product RMS
- Updated example notebooks
- Improved configuration and header comments
- `relmt admit` only computes gap and station count when required

### Fixed

- Corrected logging in `relmt admit`

## [0.5.1-beta] - 2026-05-11

### Changed

- Project now licensed under LGPL
- Oversubscription in `relmt align` fixed

## [0.5.0-beta] - 2026-05-11

### Added

- `combine_neighbors` option in waveform header
- `relmt plot-amplitudes` to plot amplitude files
- `relmt plot-connections` to plot connectivity of amplitude files
- Configuration options:
  - `harvard_convention` to read / write MTs in up-south-east convention
  - `auto_lowpass_vs` to estimate lowpass corner frequency
  - `min_shared_path` to exclude certain event combinations
  - `max_p_equations` to reduce number of P constraints
- Phase identifier can have arbitrary suffix ("P...", "S...")
- Unittests for `main`

### Changed

- `relmt plot-alignment` has improved annotations
- `relmt align`:
  - iterates over files in alignment directory
  - does not require station file
- Amplitude files sorted by station distance and relative event magnitudes
- `utils.hash_plunge_table` considers station depth
- `utils.mt_clusters` has dict in- and output (not list)
- `relmt plot-mt` sort and color option 'boot-rms' now called 'boot-moment'

## [0.4.2-beta] - 2026-03-10

### Changed

- Updated installation instructions
- Bugfixes to align code with documentation

## [0.4.0-beta] - 2026-02-02

### Added

- Example notebooks in documentation
- `relmt plot-mt` with many coloring and sorting options
- `extra.read_catalog_picks()` to import picks from Obspy Catalog object
- New configuration 'max_s_amplitude_misfit'

### Changed

- `relmt qc` renamed `relmt admit`
- `keep_other_s_equation` renamed `two_s_equations`
- `variable_name` renamed `matlab_variable`
- Improved `relmt plot-spectra`
- Improved `relmt plot-alignment`
- `utils.phse_dict_hash_plugin()` has new 'strict' option
- All `plot-` functions with option to save figures to file
- Default loglevel is CRITICAL

## [0.3.1-beta] - 2025-12-12

### Fixed

- `relmt plot alignment --highlight` handles absent events
- `relmt plot alignment` handles absent event and station file
- Improved documentation
- Fixed list formatting in Config documentation
- Improved log messages
- `relmt exclude` handles 'waveform' entry in exclude file

## [0.3.0-beta] - 2025-12-09

### Added

- Bug template
- Changelog
- Code of Conduct
- Initial versioned commit of the project

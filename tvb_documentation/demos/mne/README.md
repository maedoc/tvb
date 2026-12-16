# Pedagogical MNE–TVB Notebooks

This directory contains six self-contained, narrative-first Jupyter notebooks showing how **MNE-Python** (data ingestion, sensor/head modeling, inverse source imaging, and visualization) connects biophysically to **The Virtual Brain (TVB)** (neural mass & neural field models, multi-rate Mosaic circuits, C++ reverse-mode adjoints, `AUTO-2000` bifurcation analysis, and Simulation-Based Inference).

Each notebook is written for **both communities**:
- **For MNE users**: how to go beyond descriptive source localization to mechanistic, whole-brain or cortical-field network modeling without needing subject diffusion MRI.
- **For TVB users**: how to load real empirical EEG/MEG/BIDS recordings, construct realistic BEM forward models, and inspect simulated brain activity with MNE's plotting and inverse tools.

---

## Installation

Install `tvb-library` together with the optional MNE ecosystem extra:

```bash
pip install "tvb-library[mne]"
```

This installs `mne`, `mne-bids`, `mne-connectivity`, and `nibabel` alongside TVB's core scientific simulator. Core `tvb` remains usable without `mne` installed.

## Dataset Auto-Caching

Every notebook downloads (once) and caches its public dataset automatically under `$MNE_DATA` (default `~/mne_data/`) without modifying your MNE user configuration (`update_path=False`):

| Notebook | Modality & Open Dataset | Modeling Focus |
|---|---|---|
| [01_evoked_erp_meg_eeg.ipynb](01_evoked_erp_meg_eeg.ipynb) | Simultaneous 305-ch MEG + 59-ch EEG (`mne.datasets.sample`) | Noise whitening across modalities, drop-in `TVBSourceSimulator`, dSPM validation, delayed whole-brain ERP fitting (`CubicHermite` `cv` + Horseshoe $\Delta W$) |
| [02_resting_spectra_dcm_csd.ipynb](02_resting_spectra_dcm_csd.ipynb) | Resting eyes-open/closed EEG (`mne.datasets.eegbci` + `fsaverage` BEM) | Frequency-domain whole-brain `DCM-CSD`, Laplace/BIC model comparison, Berger alpha-blocking shift, nonlinear stochastic C++ simulation |
| [03_clinical_seeg_epilepsy_vep.ipynb](03_clinical_seeg_epilepsy_vep.ipynb) | Clinical BIDS ictal iEEG (`mne.datasets.epilepsy_ecog`) + `vep162` | `mne-bids` ingestion, bipolar sEEG montages, `Epileptor` spread, zero-shot amortized VEP inference (`NPE`) & C++ adjoint refinement |
| [04_neural_field_patch_dipole.ipynb](04_neural_field_patch_dipole.ipynb) | On-scalp OPM-MEG + matched SQUID-MEG (`mne.datasets.opm`) | Beyond point dipoles (`mne.fit_dipole`): cortical patch location + extent $\sigma$, opposing sulcal cancellation, `Mosaic` wave spread, OPM vs. SQUID benchmark |
| [05_sleep_stages_bifurcation.ipynb](05_sleep_stages_bifurcation.ipynb) | Overnight human PSG (`mne.datasets.sleep_physionet`) | Multitaper sleep-stage spectra (`Wake`, `N1`, `N2`, `N3`, `REM`), `JansenRit` `DCM-CSD` tracking, C++ `AUTO-2000` Hopf bifurcation margins |
| [06_somatosensory_erd_ers_mosaic.ipynb](06_somatosensory_erd_ers_mosaic.ipynb) | Median-nerve BIDS MEG (`mne.datasets.somato`) | Per-trial induced beta ERD/ERS Hilbert envelopes, multi-rate corticothalamic `Mosaic` fitting, Transformer `AttnMAF` on baseline-dB STFT tokens |

## Suggested Reading Order

1. **New to the TVB ↔ MNE bridge?** Start with **`01_evoked_erp_meg_eeg.ipynb`** (units, coordinate frames, whitening, `TVBSourceSimulator`) and **`02_resting_spectra_dcm_csd.ipynb`** (fast spectral modeling on `fsaverage` without subject MRI).
2. **Interested in intracranial epilepsy or high-density sensors?** Continue to **`03_clinical_seeg_epilepsy_vep.ipynb`** and **`04_neural_field_patch_dipole.ipynb`**.
3. **Interested in state transitions and induced oscillations?** Finish with **`05_sleep_stages_bifurcation.ipynb`** and **`06_somatosensory_erd_ers_mosaic.ipynb`**.

> **Note on stopgap normative connectomes**: Notebooks 01–03 automatically load optional Cohort-Amortized Personalization (CAP) CrossCoder caches from `$TVB_CAP_DIR` (or `~/.cache/tvb/cap/`) when present (`crosscoder_20atlas_stopgap.npz` / `crosscoder_vep162_stopgap.npz`) and otherwise fall back cleanly to built-in distance-decaying / synthetic connectomes. Note that `crosscoder_20atlas_stopgap.npz` (`070-DesikanKilliany`) is a temporary stopgap using Euclidean centroid distances and cortical-proximity spatial priors while full 40-view `(Weights + Lengths)` CrossCoders and FreeSurfer-verified ROI lookup tables are packaged on the parallel `cap` branch.

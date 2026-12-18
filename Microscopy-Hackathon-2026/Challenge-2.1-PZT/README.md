# Comparing Three Physical Hypotheses for Domain Wall Motion in PZT

**Machine Learning for Microscopy Hackathon 3 · Challenge 2.1 · Physics of Ferroelectric Domain Dynamics**

Which parts of a ferroelectric domain wall will advance, and how much motion will last? We tracked phase boundaries in piezoresponse force microscopy (PFM) images of lead zirconate titanate (PZT). For each wall point, we measured forward displacement in the next two frames relative to the same starting position. The target is the smaller displacement, clipped to 0–100 nm. Each prediction uses observations available through the starting frame.

This directory contains the complete challenge code and derived data. Run the commands below **inside this directory**. The parent repository contains a separate project with its own environment.

## Review the results in seconds

From a checkout, change to `Microscopy-Hackathon-2026/Challenge-2.1-PZT`. If you downloaded just this directory, open it directly. The quick review uses Python 3.11 and the standard library. It works offline.

```bash
python3.11 -B review.py
```

The script verifies the release, recomputes 249 rows in seven tables from the shared data, runs six tests, checks the structural-marker control and reads the matched ablation scores. A full refit starts from the original images and is described below.

### What to look for

We trained histogram gradient-boosted trees, removing one group of four features at a time and retraining on the same split. Each reduced model retained recent motion of neighboring wall points and the other two groups. A larger increase in held-out root mean squared error (RMSE) indicates more unique predictive information in that comparison.

| Hypothesis | Observable used as a proxy | Increase in HH RMSE when removed |
|---|---|---:|
| A. Elastic catch-up | Local wall geometry | 0.117 nm |
| B. Local facilitation | Recent switching 40–120 nm away | 0.078 nm |
| C. Shared switching conditions | Recent switching 160–500 nm away | 0.409 nm |

[Matched ablations](research/expected/round33/ablate/effects.csv) use `tr,direct,all,r30` and the column `last`. When we withheld neighboring motion, the gain for B rose to 0.260 nm. [Ten within-wall shuffles](research/expected/round33/ablate/tr_sham.csv) gave 0.221–0.285 nm. This overlap helps explain the small marginal gain for B. The ranking was sensitive to spatial weighting. These conditional gains cannot be added or interpreted as percentages of physical causation. Stress, electric field and ferroelastic boundaries were not independently measured.

In a separate [forecast comparison](evidence/tables/progression.csv), expanding from single-point observations to neighboring motion, switching history and phase/amplitude profiles reduced HH RMSE from **9.649 to 8.071 nm** (16.4%). We trained on HH target frames 4–18 and evaluated 20–37, comprising 14,018 correlated point–time observations. Frame 19 confirms persistence for the last training target. The last feature addition alone improved RMSE from 8.177 to 8.071 nm. A second field (CC) tested transfer with single-scan inputs. Its error remained higher (21.348 to 20.026 nm).

## Reproduce the results from the original measurements

Linux and Python 3.11 were used for testing. Allow about 3 GB of free disk space and 4 GB of RAM. The CPU workflow needs no GPU, pretrained weights or private data. Use the pinned dependencies in this directory.

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r research/requirements.txt
python fetch_data.py
python -B research/run.py --work output --jobs 2
python -B research/run.py --work output --check
python -B evidence/recompute.py --work output --out recomputed
python -B markers/run.py --work output --out marker_results
```

The full replay registers the images, tracks phase boundaries, constructs the training and test sets, refits the models and checks the results against reference tables. Use the same work directory to resume an interrupted training run. On a new machine, start with an empty output directory.

**Data access.** The downloader retrieves two public archives from [Zenodo record 23320090](https://zenodo.org/records/23320090) and verifies both archive checksums and all [60 individual SHA-256 hashes](research/raw.sha256). It places 39 HH frames (0000–0038) and 21 CC frames (0000–0020) under `research/raw/`. If downloads are blocked, save the original [HH Series.zip](https://zenodo.org/records/23320090/files/HH%20Series.zip?download=1) and [CC Series.zip](https://zenodo.org/records/23320090/files/CC%20Series.zip?download=1) together, then run `python fetch_data.py --archives /path/to/downloads`. The supplied [row-level data](evidence/data/) are sufficient for the offline review.

## Data provenance and project history

- Roger Proksch (2026), [Time-Resolved PFM Images of Ferroelectric Domain Switching in PZT Ceramics](https://doi.org/10.5281/zenodo.23320090), Zenodo, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The script selects unmodified IBW files. We registered, cropped and filtered images and derived wall positions, signal profiles, labels and model predictions. The dataset license refers to the source measurements.
- Prior work by [Liu et al. (2021)](https://arxiv.org/abs/2105.07125) studied wall dynamics and pinning in these images. Our benchmark compares incremental predictive information for sustained displacement.
- Before the event we reviewed literature, loaded data, tested registration, background correction and state estimation, explored repeated-voltage switching and piloted a signal-change forecast. During the event we developed the sustained-advance endpoint, model comparisons and controls reported here. AI tools assisted with code, analysis and writing.
- The pipeline uses [igor2](https://github.com/AFM-analysis/igor2), [scikit-image](https://scikit-image.org/), [scikit-learn](https://scikit-learn.org/), NumPy, SciPy and pandas. [Pinned versions](research/requirements.txt) and detailed technical notes in Korean cover [training](research/README.md), [score reconstruction](evidence/README.md) and [structural controls](markers/README.md).

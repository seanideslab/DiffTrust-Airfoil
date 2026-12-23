# DiffTrust-Airfoil

Code, trained model, data and results for the paper

> S.-E. Tsai, C.-L. Yang, W.-C. Sun, *Detecting separation and surrogate over-prediction in low-Reynolds-number airfoil optimization with a conditional diffusion model* (submitted to Engineering Applications of Artificial Intelligence).

A conditional denoising diffusion model of low-Reynolds-number airfoils is trained on UIUC airfoils reconstructed with the class-shape transformation (CST) and labelled with NeuralFoil. Its one-step denoising error is used as a trust indicator for a fixed surrogate (NeuralFoil) during differential-evolution (DE) and CMA-ES optimization, as a penalty in the objective, and as a source of initial populations. Every design is re-analysed with XFoil 6.99 (160 and 279 panels).

## Repository layout

| Path | Contents |
|---|---|
| `configs/config.yaml` | All hyper-parameters (single source of truth) |
| `src/` | Geometry and CST (`geometry.py`), NeuralFoil wrapper (`aero.py`), six-stage data pipeline (`dataset_pipeline.py`), 1-D U-Net with FiLM (`model.py`), diffusion and Min-SNR-type loss (`diffusion.py`, `losses.py`), DPM-Solver++ sampler with residual-scaled guidance (`sampler.py`, `stabilization.py`), denoising-error trust score (`prior_score.py`), two-phase training (`train.py`), single-angle XFoil runner (`run_xfoil.py`) |
| `scripts/` | Experiment drivers (see below) |
| `checkpoints/` | `ema_final.pt`: EMA weights after phase 2 (epoch 3500); `inference_metadata.json`: condition ranges and coordinate normalization |
| `data/processed/dataset.npz` | The 9,831 training samples (stage S6) |
| `docs/dataset_report/` | Dataset statistics and report |
| `outputs/baseline_de/` | Every optimization run: `summary.json`, `history.csv` (best feasible L/D vs evaluations) and `best.dat` for each seed |
| `outputs/xfoil_seq.py` | XFoil α-continuation driver used for all reported XFoil results |
| `outputs/xfoil_seq_N*/tables/` | XFoil results per batch (160 or 279 panels): `summary.csv`, `all_angles.csv` |
| `analysis/` | `analysis_record.ipynb`: the recorded analysis cells that produced the statistics, tables and figures of the paper; `tables/`: result tables; `design_tables/`: per-design tables (NeuralFoil, XFoil, flow class, denoising error, CST distance) |
| `figures/` | Figures 1–7 of the paper |

## Setup

Python 3.11 was used. Install the packages with `pip install -r requirements.txt` (exact versions in `requirements_freeze.txt`; PyTorch 2.6.0 with CUDA 12.4 was used for training). XFoil 6.99 is not included; download it from https://web.mit.edu/drela/Public/web/xfoil/ and pass its path with `--xfoil`.

Then build the checkpoint that the scripts load by default:

```
python scripts/make_inference_ckpt.py      # writes checkpoints/phase2_ema.pt
```

## Reproducing the paper

| Paper | How |
|---|---|
| Section 3.2, dataset | `python scripts/download_uiuc.py`, then `python src/dataset_pipeline.py --config configs/config.yaml --stage all`; report: `python scripts/make_dataset_report.py` |
| Section 3.3, training | `python src/train.py --config configs/config.yaml --phase all` (phase 1: epochs 1–1500, phase 2: 1501–3500) |
| Sections 3.4, 5.5–5.7, Tables 5–7 | `scripts/run_experiments.py` (`coldstart`, `ablation`, `sampler_speed`, warm start; `--gstep secant` for the residual-scaled step) and `scripts/run_seeds.py` for the multi-seed runs |
| Sections 3.6, 5.1, 5.3, 5.4, Tables 2–4, A.3, A.5 | `scripts/baseline_cst_de.py` (one setting, several seeds), driven by `scripts/run_variants.py`, `scripts/run_round2.py` and `scripts/run_conditions.py`; initial populations from the database with `scripts/make_init_from_data.py` |
| Section 3.5, 5.2, Tables A.4, A.6 | `scripts/prior_diagnostic.py` computes the denoising error of the designs listed in a manifest (`scripts/make_manifest.py`) |
| Section 4.2, Appendix A | `python outputs/xfoil_seq.py run --nodes 160 --manifest <manifest.json> --tag <name> --xfoil <path>`, then `python outputs/xfoil_seq.py tables --nodes 160 ...`; repeat with `--nodes 279` |
| Statistics, figures | `analysis/analysis_record.ipynb` and the tables in `analysis/` |

Example: random-start DE with 40,000 evaluations and the denoising-error penalty at the database median, six seeds:

```
python scripts/baseline_cst_de.py --budget 40000 --pop 50 --seeds 1 2 3 4 5 42 \
    --prior-lambda 20 --prior-tau-pct 50 --penalty diffusion
```

`--penalty conf` and `--penalty cst` give the NeuralFoil-confidence and CST Mahalanobis-distance penalties of Section 5.4; `--objective clmatch` gives the C_L-matched objective; `--optimizer cmaes` runs CMA-ES.

### Run folders

Folders in `outputs/baseline_de/` are named `b<budget>_p<population>[_options]`:

| Suffix | Meaning |
|---|---|
| (none) | Latin-hypercube (random) initial population, α5 objective, DE |
| `_init-data-random`, `_init-data-best`, `_init-noguide` | database-random, database-best and unguided-diffusion initial populations |
| `_clmatch` | C_L-matched objective |
| `_cmaes` | CMA-ES |
| `_prior<λ>` | denoising-error penalty with weight λ and threshold at the database 95th percentile |
| `_prior<λ>t50` | as above with the threshold at the database median |
| `_pen-conf`, `_pen-cst` | NeuralFoil-confidence or CST-distance penalty instead of the denoising error |
| `Re<Re>_CL<CL*>_...` | runs at the four other design conditions (Table 4) |

Folders without a population size in their name (`b4020`, `b40000`, `b40000_c0.9`), `b40000_p240_init-noguide` and `b4020_p50_init-guided` are early pilot runs that are not reported in the paper.

## Data sources and licence

The airfoil coordinates come from the UIUC Airfoil Coordinates Database (M. S. Selig, University of Illinois at Urbana-Champaign, https://m-selig.ae.illinois.edu/ads/coord_database.html); please cite it when using `data/processed/dataset.npz`. Aerodynamic labels were computed with NeuralFoil 0.3.2 (P. Sharpe and R. J. Hansman). The code is released under the MIT licence (`LICENSE`).

# Seismic facies segmentation on F3 Netherlands: what do the networks learn?

Course project B1 (PPGGF0123, UFPA, 2026) and basis of a research article.

**Question.** Does the global context of attention (SegFormer) improve lateral facies
continuity and generalization to test 2 compared with a U-Net, and how much of each
model's accuracy comes from absolute depth rather than seismic character?

Data: facies classification benchmark of Alaudah et al. (2019), F3 block, Netherlands
North Sea, six facies, official train / test 1 / test 2 volumes
([Zenodo, DOI 10.5281/zenodo.3755060](https://doi.org/10.5281/zenodo.3755060), MIT license).

## Setup

Linux x86_64 with conda (Miniforge, Miniconda or Anaconda):

```bash
bash install_env.sh --cpu            # no NVIDIA GPU
bash install_env.sh --cuda cu126     # NVIDIA GPU (cu118, cu126 or cu128, as the driver allows)
conda activate facies-xai
```

The script creates the `facies-xai` environment from `environment.yml`, checks the imports
and registers the Jupyter kernel `facies-xai`. Without conda, use Python 3.11 and
`pip install -r requirements.txt` (generated from `environment.yml` by
`scripts/make_requirements.py`).

## Running

Run everything from the repository root, in the `facies-xai` environment. A notebook can be
opened in Jupyter or executed headless:

```bash
jupyter nbconvert --to notebook --execute --inplace 01_dados.ipynb \
    --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=facies-xai
```

The steps below follow the order of the report. Each notebook reads the newest run folder of
the notebooks it depends on, so a fresh clone works when the steps are run in this order.
Times are for an NVIDIA RTX A4000 unless stated.

1. Data, attributes and classical models (CPU):

   | Notebook | What it does | Time |
   |---|---|---|
   | `01_dados.ipynb` | Downloads `data.zip` (1 GB) from Zenodo, checks its MD5, checks shapes and labels, defines the validation block and the normalization | ~1 min plus the download |
   | `03_atributos.ipynb` | Pixel attributes (envelope, cosine of phase, instantaneous frequency, RMS, GLCM textures); 3.7 GB on disk | ~12 min, once |
   | `04_exploratoria.ipynb` | Statistics per facies, correlations, PCA, K-means | ~1 min |
   | `05_baselines_classicos.ipynb` | Depth-only, logistic regression and Random Forest baselines; random vs regional split; permutation importance | ~3 min, ~4 GB of RAM |

2. Networks (GPU). Notebooks 02 and 06 train seed 0 of the U-Net and of the SegFormer-B1.
   Without a CUDA GPU they only run a quick pipeline check.

   | Notebook or script | What it does | Time |
   |---|---|---|
   | `02_treino_unet.ipynb` | U-Net (base 64), seed 0 | ~31 min |
   | `06_treino_segformer.ipynb` | SegFormer-B1 from scratch, seed 0 | ~10 min |
   | `python scripts/run_training_seeds.py` | Seeds 1–4, the rotation variant (±10°, seeds 0–4) and the U-Net with a random section split, by executing copies of notebooks 02 and 06 | ~7 h |
   | `python scripts/run_benchmark_protocol.py` | Notebook 08: training on inlines 300–700 (and the 350–700 control) keeping the last of 40 epochs, with and without rotation | ~1.5 h |

   Executed copies are saved in `results/<experiment>/executed_notebooks/`; a job whose
   checkpoint already exists is skipped.

3. Optional: the reference model (next section). Notebook 07 uses it when it is there.

4. Evaluation and analyses:

   | Notebook or script | What it does | Time |
   |---|---|---|
   | `07_avaliacao_testes.ipynb` | One-time evaluation on validation, test 1 and test 2 of all networks, baselines and the reference; seed spread and the main tables | ~15 min, ~9 GB of RAM |
   | `09_incerteza.ipynb` | Five-seed ensembles: entropy, mutual information, ECE, reliability diagrams, AUROC | GPU |
   | `10_continuidade_profundidade.ipynb` | Roughness of the facies contacts, contact depth error and the vertical-shift counterfactual | CPU |
   | `11_explicabilidade.ipynb` | Grad-CAM with the randomization check, SegFormer attention distance and entropy | ~4 min, CPU |
   | `python scripts/run_12_few_labels.py unet` and `... segformer` | Notebook 12: training with 1, 10 and 100% of the training inlines (3 seeds each) | ~10 min (SegFormer) and ~31 min (U-Net) per run, 9 runs per network |
   | `13_contrafactual_esticamento.ipynb` | Vertical-stretch counterfactual (factors 0.8 to 1.25) | ~45 min |
   | `14_delecao_gradcam.ipynb` | Deletion test of the Grad-CAM maps against random deletion | ~1.3 h |
   | `15_avaliacao_poucos_rotulos.ipynb` | Test scores and depth anchoring of the few-label models | GPU |

   `python scripts/execute_notebook.py <notebook> --quick <copy.ipynb>` runs a short check of a
   notebook and writes it to a copy, without touching the notebook in the root.

## Reference model (official benchmark code)

The best section-based model of Alaudah et al. (2019) is retrained with the official code
(`yalaudah/facies_classification_benchmark`, commit `aa01736`) as a reference. The only change
needed for PyTorch 2.7 is `torch.load(..., weights_only=False)` in `section_test.py`. The
`facies-ref` environment is a clone of `facies-xai` plus `torchvision==0.22.1` and `tensorboardX`.

```bash
git clone https://github.com/yalaudah/facies_classification_benchmark.git ../facies_classification_benchmark
git -C ../facies_classification_benchmark checkout aa01736
# apply the one-line change above, then link the data (read only) and create data/splits:
mkdir -p ../facies_classification_benchmark/data/splits
ln -s "$(pwd)/data/raw/f3_benchmark/data/train" ../facies_classification_benchmark/data/train
ln -s "$(pwd)/data/raw/f3_benchmark/data/test_once" ../facies_classification_benchmark/data/test_once
bash scripts/run_reference_benchmark.sh ../facies_classification_benchmark
~/miniconda3/envs/facies-ref/bin/python scripts/evaluate_reference_model.py \
    results/reference_alaudah/<run folder> ../facies_classification_benchmark
```

To skip the slow Zenodo download, copy `data.zip` into `data/raw/` first; the notebook
checks its MD5 and only extracts it.

## Report

The report is in `article/` (Elsevier `elsarticle` class). To compile it:

```bash
cd article && latexmk -pdf main.tex
```

The figures in `article/figures/` are copies of figures written by the notebooks:

| Figure in the report | File | Notebook |
|---|---|---|
| 1 | `class_fraction_by_depth.pdf` | 01 |
| 2 | `split_map.pdf` | 01 |
| 3 | `kmeans_inline_500.pdf` | 04 |
| 4 | workflow, drawn in `main.tex` (TikZ) | – |
| 5 | `permutation_importance_rf_depth.pdf` | 05 |
| 6 | `miou_validation_test1_test2_all_seeds.pdf` | 07 |
| 7 | `predictions_test1_inline_200_seed0.pdf` | 07 |
| 8 | `shift_examples_test1_inline_200.pdf` | 10 |
| 9 | `stretch_response_test1_test2.pdf` | 13 |
| 10 | `gradcam_test1_inline_200.pdf` | 11 |
| 11 | `reliability_test1_test2.pdf` | 09 |
| 12 | `uncertainty_test1_inline_200.pdf` | 09 |

After a new run, each file is in `results/<experiment>/<run folder>/figures/`. The numbers in
the tables come from the CSV and JSON files saved next to them.

## Data splits

- Test 1 (inlines 100–299) and test 2 (crosslines 1001–1200) are the official benchmark
  volumes; they are evaluated once, after all models are fixed.
- Validation: inlines 300–339 of the training volume; a 10-inline gap (340–349)
  separates it from training (inlines 350–700), so training and validation share no
  pixel in either direction. It is the only edge block that contains all six facies.
- The split is stored in `data/processed/split.json`.

## Repository layout

- `models/`: network definitions (`unet.py`, `segformer.py`).
- `utils/`: data, attributes, datasets, augmentation, training, evaluation, metrics and plotting.
- `scripts/`: generators of the notebooks (`build_<notebook>.py`) and of `requirements.txt`,
  the runners of the training jobs (`run_training_seeds.py`, `run_benchmark_protocol.py`,
  `run_12_few_labels.py`), the notebook executor and the reference-model scripts.
  Notebooks are generated from these scripts; edit the script, then run
  `python scripts/build_<notebook>.py --overwrite`.
- `data/raw/`: original data (never modified); `data/processed/`: derived files.
- `checkpoints/`: trained models; `results/`: tables and figures, one timestamped folder per run.
- `article/`: report (LaTeX, bibliography, figures and compiled PDF).

`data/`, `checkpoints/` and `results/` are not versioned. No result, checkpoint or figure is
ever overwritten: every run writes to a new folder, and saved models are loaded instead of
retrained.

## Reproducibility

Seeds are fixed in every notebook (protocol seeds 0–4 for the networks). cuDNN is set to
deterministic mode; bitwise-identical results across different GPUs are not guaranteed.

## Reference

Alaudah, Y., Michałowicz, P., Alfarraj, M., and AlRegib, G., 2019, A machine-learning
benchmark for facies classification: Interpretation, 7(3), SE175–SE187,
doi:10.1190/INT-2018-0249.1.

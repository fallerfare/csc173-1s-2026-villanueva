# Region-aware confidence calibration under controlled facial occlusion

Open **RegionAwareFER.ipynb** from this directory and run all cells in order. The notebook reads **config.json** alongside it. The default smoke mode uses artificial pixels and votes to exercise the workflow. Smoke metrics carry no research meaning.

## Environment

Use a Python 3.14 environment. For CPU, install the matched Torch and TorchVision wheels from the [PyTorch CPU wheel index](https://download.pytorch.org/whl/cpu). For the RTX 5050, choose the matching Windows CUDA wheels using the [PyTorch installation selector](https://pytorch.org/get-started/locally/), then install remaining dependencies with:

```powershell
python -m pip install -r requirements.txt
python -m jupyter lab
```

Confirm that the notebook reports CUDA in pilot or full mode if you intend to train on the GPU. Smoke forces CPU.

## Research datasets and run modes

The repository excludes the datasets. Smoke mode runs without either file. To reproduce the saved study, create `data/` in the same directory as the notebook and obtain both files before starting the kernel.

1. Download [FER2013 from Kaggle](https://www.kaggle.com/datasets/deadskull7/fer2013) and extract `fer2013.csv` to `data/fer2013.csv`. Alternatively, set `fer_zip` in `config.json` to the path of a local ZIP containing that CSV. The notebook checks the SHA-256 digest against `fer_sha256`.
2. Download the raw [Microsoft FER+ annotations](https://github.com/microsoft/FERPlus/blob/master/fer2013new.csv) to `data/fer2013new.csv`. Keep the original row order in both files. The saved checkpoints identify the partition using both source files. The FER+ file used in this study has SHA-256 `9206e20d62f56475939f516847d61753e4860caeac9718b560129541b776fc2c`.

- Set **mode** to **pilot** for a stratified subset and two backbones, or **full** for three architectures, three seeds and a wider corruption grid. Set optional source hashes to validate known dataset versions. Batch sizes, learning rates, dropout, mask design, epochs and seed choices are centralized.
- Calibrators fit only the dedicated calibration rows. The selection split is for early stopping. View the final test summaries after fixing the protocol.

## Results and recovery

### Reproduce the two additional experiments without retraining

Set `mode` to `full` in `config.json`. Start a fresh notebook kernel, execute Phases 1 through 6 and skip directly to Phase 15. This reads the completed run IDs from `outputs/full/paired.csv`, verifies each checkpoint against its manifest and uses the original test partition. If several grids are present, assign `run_ids` explicitly to the desired set before Phase 15. Running all cells hashes the revised notebook code and can initiate a new training grid.

The class comparisons are in `expression_occlusion.csv`. Positive values in `drop_pp` and `placement_pp` indicate lower recall under targeted placement relative to the unmodified images and random placements, respectively. The file `composite_sources.csv` lists the zero-based FER2013 data row IDs. In `composites.csv`, each expression column counts predictions for that class. For the unmodified baseline, use `clean_upper_matches` once per upper class and run by selecting rows where `upper == lower`. Each pair uses the same upper panel for a given class. The two figures are in `figures/expression_occlusion.png` and `figures/conflicting_expressions.png`.

### Original experiment grid

Each mode has an **outputs/** subdirectory. **partitions/** stores original CSV row IDs. **runs/** stores manifests, checkpoints, histories, calibrators, cached logits and per-condition predictions. Root CSV tables cover metrics, per-class scores, confusions, efficiency, paired comparisons and disagreement. **figures/** contains PNGs for a prespecified run.

Rerunning with the same settings verifies artifacts and skips completed experiments. A partial epoch restarts from the previous complete epoch. Existing predictions and completed calibration heads are reused. After a crash, close the old kernel before retrying if it still holds the writer lock. The lock file can remain on disk. Use **FORCE_RETRAIN** for a fresh run or **FORCE_RECALIBRATE** to reuse a completed compatible backbone in a fresh run. Turn force flags off after the intentional regeneration. Use **FORCE_REEXTRACT** with a ZIP or **FORCE_REPROCESS** to issue a fresh validated partition manifest. A damaged checkpoint can be bypassed with a forced revision while preserving its files.

If CUDA runs out of memory, lower **batch_gpu** and rerun. The changed configuration creates a separate experiment. If an output write fails, check disk space and write permissions, then rerun with the same settings to reuse compatible work.


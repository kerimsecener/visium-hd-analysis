# Visium HD analysis tutorial (Python)

A complete, annotated workflow for analysing **10x Genomics Visium HD** data in Python: from Space Ranger
output to cell types, spatial statistics, structure-centred analyses (distances to glands or tumour, peripheries,
near-vs-far comparisons), ligand–receptor analysis and pseudobulk differential expression.

The tutorial analyses a public dataset, the human colorectal cancer sample **P2CRC** from Oliveira *et al.*
2025 (*Nature Genetics*). It is written as a **template for your own data**: every step explains what it does,
why the parameters were chosen, and what to change for your own samples. The methods combine what was
done and recommended in six recent Visium HD papers (see *References* in the notebook).

**Just want to read it?** Open [`tutorial/visium_hd_tutorial.html`](tutorial/visium_hd_tutorial.html) (download
it and open it in a browser). It contains all code, explanations and figures from a complete run.

---

## What is covered

| Part | Topic |
|---|---|
| 0 | Installation, data download, helper functions |
| 1 | Space Ranger outputs, run-level QC, bin-level QC, background / transcript diffusion |
| 2 | Clustering of 8 µm bins, marker genes, comparison with published clusters, spatial domains, gene signatures |
| 3 | Single cells from 2 µm bins: StarDist nucleus segmentation and bin2cell |
| 4 | Building a single-cell reference (Chromium Flex) |
| 5 | Cell type annotation (CellTypist + marker scores), validated against published RCTD labels |
| 6 | Spatial statistics: neighbourhood enrichment, co-occurrence, Moran's I, cellular niches |
| 7 | Structure-centred analysis: defining glands/tumour, distances, peripheries, per-gland profiles, near-vs-far with a spill-over check |
| 8 | Ligand–receptor analysis (LIANA), including spatially resolved scores |
| 9 | Pathway activity (PROGENy) and pseudobulk differential expression (PyDESeq2) |
| 10 | Adapting to your data: several samples, tissue microarrays, Space Ranger ≥ 4 cell segmentation, protein (Gene + Protein assay) |

## Using it with your own data

The notebook is designed to be re-run on your own Visium HD sample, like a Seurat vignette. Every code
cell is labelled:

| Label | Meaning |
|---|---|
| 🟢 **RUNS ON ANY DATA** | generic code, run as is |
| 🟡 **NEEDS YOUR JUDGEMENT** | runs on any data, but contains a choice (threshold, marker genes, cell type names, zoom region); a note in the cell says what to check |
| 🔴 **CRC-SPECIFIC** | only for the example dataset (e.g. comparison with the published labels); skip or replace as described |

The minimum changes are: your data paths, your own single-cell reference, your cell type and marker gene
names, zoom regions in your tissue, and your donor column for statistics. The section *"Using this tutorial
with your own data"* at the top of the notebook lists them.

## Quick start

You need a Linux or macOS machine (Windows: use WSL2) with **≥ 64 GB RAM** and ~40 GB of free disk space.
A GPU is not needed.

```bash
# 1. get the code
git clone https://github.com/kerimsecener/visium-hd-analysis.git
cd visium-hd-analysis

# 2. create the software environment (needs conda/mamba: https://github.com/conda-forge/miniforge)
mamba env create -f env/environment.yml
conda activate visiumhd
python -m ipykernel install --user --name visiumhd --display-name "Python (visiumhd)"

# 3. download the public data (~17 GB)
bash scripts/download_data.sh

# 4. open the notebook and run it top to bottom with the "Python (visiumhd)" kernel
cd tutorial
jupyter lab visium_hd_tutorial.ipynb
```

A full run takes about 1–2 hours on a 32-core workstation; nucleus segmentation is the slowest step.
Intermediate results are saved to `data/processed/`, so a re-run skips the expensive steps.

## Repository layout

```
├── README.md
├── env/environment.yml            # conda environment (all packages, pinned where needed)
├── scripts/
│   ├── download_data.sh           # downloads all public data into data/raw/
│   └── build_notebook.sh          # rebuilds the notebook from tutorial/parts/ and exports HTML
├── tutorial/
│   ├── visium_hd_tutorial.ipynb   # the tutorial (executed, with outputs)
│   ├── visium_hd_tutorial.html    # the same, as a standalone web page
│   └── parts/                     # the notebook source, one file per part (jupytext "percent" format)
└── data/                          # created by the scripts (not in git)
    ├── raw/                       # downloaded data
    └── processed/                 # intermediate results written by the notebook
```

To edit the tutorial, change the files in `tutorial/parts/` and run `bash scripts/build_notebook.sh`. Each
part is a plain Python file, so changes show up as readable diffs in git.

## Data sources

| Data | Source |
|---|---|
| Visium HD CRC sample P2 (Space Ranger 3.0 outputs, H&E) | [10x Genomics datasets](https://www.10xgenomics.com/products/visium-hd-spatial-gene-expression/dataset-human-crc) |
| Chromium Flex single-cell reference (32 libraries) | GEO [GSE280318](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE280318) |
| Published cell labels, RCTD deconvolution, tumour periphery | [10XGenomics/HumanColonCancer_VisiumHD](https://github.com/10XGenomics/HumanColonCancer_VisiumHD) |

## Main software

scanpy · squidpy · bin2cell · StarDist · CellTypist · LIANA · decoupler · PyDESeq2 (versions are pinned in
`env/environment.yml` and printed at the end of the notebook).

## Citation

If you use this workflow, please cite the original methods and data papers listed in the *References* section
of the notebook, in particular Oliveira *et al.* 2025 for the dataset.

## License

The code and text in this repository are released under the [MIT License](LICENSE). The data used by the
tutorial are not part of this repository and remain under the terms of their original providers.

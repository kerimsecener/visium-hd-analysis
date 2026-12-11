# %% [markdown]
# # Visium HD analysis tutorial: from Space Ranger output to spatial biology
#
# This notebook walks through a complete analysis of one **Visium HD** dataset in Python. It is written as a
# *template*: every step is explained, the parameters are justified, and the end of each section says what
# you would change for your own data.
#
# **Dataset.** We use the public 10x Genomics human colorectal cancer (CRC) sample **P2CRC** from
# Oliveira *et al.* (2025, *Nature Genetics*, "High-definition spatial transcriptomic profiling of immune
# cell populations in colorectal cancer"). It suits a tutorial for several reasons:
#
# * it is FFPE, probe-based Visium HD (6.5 × 6.5 mm), the same chemistry as most current Visium HD studies;
# * the authors published a matched single-cell reference (Chromium Flex, ~280k cells), so we can do
#   reference-based annotation;
# * they also published their own bin labels (RCTD deconvolution) and region annotations, so we can
#   **check our results against theirs**;
# * the biology (glands and tumour, with immune cells and macrophages around them) has the same structure
#   as many tissue questions: *which cells sit around a structure, and how does gene expression change
#   with distance to it?*
#
# **What this tutorial draws on.** The workflow combines what was done, and recommended, in:
#
# | Paper | What we take from it |
# |---|---|
# | Oliveira *et al.* 2025, *Nat Genet* (10x, CRC) | 8 µm bin analysis; reference-based labels; **"periphery" analysis** (cells within 50 µm of a structure); macrophage subtypes near vs far from tumour; LIANA ligand-receptor analysis; nucleus segmentation + 2 µm aggregation for small cells |
# | Wang *et al.* 2024, *Int Immunopharmacol* (CRC, scRNA + Visium HD) | Combining a scRNA-seq atlas with Visium HD; mapping scRNA-derived gene signatures onto tissue; a warning about purely visual "boundary" claims |
# | Kamel *et al.* 2025, *Bioinformatics* (**ENACT**) | Bin-to-cell assignment strategies (naive vs weighted-by-area); marker-score-based annotation works well with sparse Visium HD counts |
# | Wanchai *et al.* 2026, bioRxiv (**TENGU**) | Segmentation from H&E **and** transcript density; tuning StarDist; quality metrics (genes per cell, silhouette, neighbourhood purity); distance-weighted cell-cell communication |
# | Ren *et al.* 2025, *Nat Commun* (**SPATCH benchmark**) | Visium HD vs Xenium/CosMx/Stereo-seq; transcript diffusion metric; stricter bin QC; 8 µm bins mix neighbouring cells, so use multi-gene signatures and expect lymphocyte confusion |
# | Hasan *et al.* 2026, *Sci Data* (human liver) | Large sample-to-sample quality variation; 100 UMI / 8 µm bin QC threshold; RCTD doublets; structure-proximity analysis (bins "adjacent" < 16 µm, "proximal" < 80 µm of lumens) |
#
# ### Roadmap
#
# | Part | Content | Key tools |
# |---|---|---|
# | 0 | Setup and helper functions | |
# | 1 | Space Ranger outputs, run-level QC, bin-level QC, transcript diffusion | scanpy |
# | 2 | Unsupervised analysis of 8 µm bins | scanpy |
# | 3 | Going to single cells: nucleus segmentation and bin-to-cell aggregation | bin2cell, StarDist |
# | 4 | Building a single-cell reference | scanpy |
# | 5 | Cell type annotation (reference + markers), checked against the published labels | CellTypist, scanpy |
# | 6 | Spatial statistics: neighbourhood enrichment, co-occurrence, spatially variable genes, cellular niches | squidpy |
# | 7 | **Structure-centred analysis**: defining structures (glands/tumour), distances, peripheries, per-structure profiles, near-vs-far comparisons | scipy, scanpy |
# | 8 | Ligand–receptor (cell–cell communication) analysis | LIANA |
# | 9 | Pathway activity and differential expression done right (pseudobulk) | decoupler, PyDESeq2 |
# | 10 | Adapting to your own data: multiple samples, tissue microarrays, protein (Visium HD Gene + Protein) | |
#
# > **Time and memory.** On a 32-core workstation, a full run takes roughly 1–2 h. Most of that is
# > nucleus segmentation (Part 3) and training the annotation model (Part 5); both are cached to disk.
# > Peak memory is about 60–80 GB because of the 2 µm matrix (~8.7 million bins). If you have less, run
# > Part 3 on a cropped region (shown below).

# %% [markdown]
# ### Using this tutorial with your own data
#
# The notebook is meant to be re-run on your own Visium HD sample, in the same spirit as the Seurat
# vignettes: replace the input, run it top to bottom, and make the judgement calls where they come up.
# **Every code cell starts with a label** saying how much it depends on the example dataset:
#
# | Label | Meaning | What you do |
# |---|---|---|
# | 🟢 **RUNS ON ANY DATA** | Generic Visium HD code | Run it as it is |
# | 🟡 **NEEDS YOUR JUDGEMENT** | Runs on any data, but contains a choice: a threshold, a list of marker genes, a cell type name, a region to zoom into | Read the note under the label, check the result, change the value if needed |
# | 🔴 **CRC-SPECIFIC** | Only makes sense for this colorectal cancer example (e.g. comparison with the paper's published labels) | Skip it, or replace it as described in the note |
#
# **The minimum set of changes for a new dataset:**
#
# 1. **Paths** (Part 0): your Space Ranger `outs/` folder and the full-resolution image.
# 2. **Reference** (Part 4): skip the 🔴 cells and load your own single-cell data instead, with a column
#    `celltype` in `ref.obs` (two lines, shown in the notes). No reference? Use marker scoring
#    (Part 5.3) with your own marker lists.
# 3. **Cell type and gene names** in the 🟡 cells of Parts 2 and 5–9: the colon markers, and the
#    structure and cell types of interest ("Tumor", "Goblet", "Macrophage" here).
# 4. **Zoom regions** (`ZOOM`, `GLAND_ZOOM`, `WIN`): coordinates of regions in your own tissue.
# 5. **Replicates** (Part 9): your donor column instead of the spatial tiles.
#
# 🔴 cells you can simply skip: 2.3, 5.4 and 7.2's "published periphery" check, which compare with the
# CRC paper's labels. Part 4 has to be replaced, not skipped, because later parts need a reference.
# Data from **Space Ranger ≥ 4.0** already contain segmented cells: Part 10.2 shows how to load them
# instead of running Part 3. **Several samples or a tissue microarray**: see Part 10.1.
#
# In the HTML version the labels also appear as coloured bars next to each code cell.

# %% [markdown]
# ## Part 0 — Setup
#
# ### 0.1 What you need to install
#
# Everything runs in **Python** (3.11). These are the packages, what they do here, and the versions this
# tutorial was tested with:
#
# | Package | Used for | Tested version |
# |---|---|---|
# | `scanpy`, `anndata` | core single-cell / spatial data structure, QC, normalisation, PCA, clustering, plotting | 1.11.5 / 0.12 |
# | `squidpy` | spatial graphs and statistics (neighbourhood enrichment, co-occurrence, Moran's I) | 1.8.2 |
# | `bin2cell` | building cells from 2 µm bins (segmentation + label expansion) | 0.3.5 |
# | `stardist` + `tensorflow` | deep-learning nucleus segmentation of the H&E image (used by bin2cell) | 0.9.2 / 2.22 |
# | `celltypist` | reference-based cell type annotation (train a model on your scRNA-seq data) | 1.7.1 |
# | `liana` | ligand–receptor / cell–cell communication analysis | 1.10.0 |
# | `decoupler` | pathway and transcription-factor activity; pseudobulk aggregation | 2.2.0 |
# | `pydeseq2` | pseudobulk differential expression (Python port of DESeq2) | 0.5.4 |
# | `geopandas`, `shapely` | polygons (cell outlines, regions) | 1.x / 2.x |
# | `spatialdata`, `spatialdata-io`, `spatialdata-plot` | optional: the scverse spatial container, used to read Space Ranger ≥ 4 segmentation outputs (Part 10) | 0.7 |
# | `leidenalg`, `igraph` | Leiden clustering | |
# | `tifffile`, `imagecodecs`, `scikit-image` | reading the large `.btf`/`.tif` H&E image | |
# | `jupyterlab`, `ipykernel` | running this notebook | |
#
# ### 0.2 How to install (recommended: conda/mamba + one environment file)
#
# Use a **dedicated environment** for this analysis. Spatial packages pin many dependencies (numpy,
# tensorflow, numba), and installing them into an existing "base" environment is the most common source
# of broken installs.
#
# 1. Install **Miniforge**, which provides `conda` and the faster `mamba` and uses the conda-forge channel
#    by default: https://github.com/conda-forge/miniforge. Do not use the Anaconda "defaults" channel; it
#    is often out of date for these packages.
# 2. Create the environment from the file shipped with this tutorial (`env/environment.yml`). This takes
#    5–15 minutes:
#
# ```bash
# mamba env create -f env/environment.yml        # creates an environment called "visiumhd"
# conda activate visiumhd
# # make the environment visible in Jupyter as a kernel
# python -m ipykernel install --user --name visiumhd --display-name "Python (visiumhd)"
# jupyter lab                                    # then open this notebook and pick "Python (visiumhd)"
# ```
#
# `env/environment.yml` installs the compiled scientific stack (numpy, scanpy, squidpy, geopandas,
# leidenalg) from **conda-forge** and the rest with **pip** inside the same environment:
#
# ```yaml
# name: visiumhd
# channels: [conda-forge, bioconda]
# dependencies:
#   - python=3.11
#   - pip
#   - numpy<2.1
#   - scipy<1.17          # scanpy 1.11 is not yet compatible with scipy 1.17 / scikit-learn 1.8+
#   - scikit-learn<1.8
#   - umap-learn<0.6
#   - pynndescent<0.6
#   - scanpy
#   - squidpy
#   - geopandas
#   - shapely
#   - pyarrow
#   - leidenalg
#   - igraph
#   - tifffile
#   - imagecodecs
#   - scikit-image
#   - scikit-misc
#   - zarr
#   - jupyterlab
#   - ipykernel
#   - nbconvert
#   - pip:
#     - spatialdata
#     - spatialdata-io
#     - spatialdata-plot
#     - bin2cell
#     - stardist
#     - tensorflow
#     - liana
#     - decoupler
#     - celltypist
#     - harmonypy
#     - pydeseq2
# ```
#
# **Alternative: plain pip / venv.** If you cannot use conda, this works on Linux and macOS with
# Python 3.11:
#
# ```bash
# python3.11 -m venv visiumhd && source visiumhd/bin/activate
# pip install "numpy<2.1" "scipy<1.17" "scikit-learn<1.8" "umap-learn<0.6" "pynndescent<0.6" scanpy squidpy geopandas leidenalg igraph tifffile imagecodecs scikit-image scikit-misc zarr \
#             spatialdata spatialdata-io spatialdata-plot bin2cell stardist tensorflow liana decoupler \
#             celltypist harmonypy pydeseq2 jupyterlab ipykernel
# ```
#
# **Notes and common problems**
# * **Hardware.** Use a Linux workstation or server with **≥ 64 GB RAM** for a full 6.5 × 6.5 mm capture
#   area. The 2 µm matrix has ~8–9 million bins. A laptop with 16–32 GB can run everything except Part 3
#   on the whole section; in that case run Part 3 on a crop. An 11 × 11 mm capture area has about
#   3× more bins than the 6.5 × 6.5 mm one used here, so plan memory accordingly.
# * **GPU** is optional. StarDist (TensorFlow) runs on CPU and takes about 10–30 min per section. For a GPU
#   on Linux, `pip install "tensorflow[and-cuda]"` instead of `tensorflow`.
# * **Apple Silicon (M1–M4):** `pip install tensorflow` works on recent macOS. If StarDist fails to import,
#   try `pip install tensorflow-macos tensorflow-metal`.
# * **Windows:** use WSL2 (Ubuntu) and follow the Linux instructions. Native Windows TensorFlow is no longer
#   supported for recent versions.
# * If `import squidpy` or `import scanpy` fails with a numpy / numba error, the environment has mixed
#   numpy versions. Recreate it from the yml file rather than patching it.
# * **R is not required.** Some papers used R tools (Seurat, RCTD/spacexr, BANKSY). The Python equivalents
#   used here are discussed where they come up.
#
# ### 0.3 Check the installation
#
# Run the next cell. Every line should print a version number. If one fails, fix the install before
# continuing.

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
# ──────────────────────────────────────────────────────────────────────
import importlib, importlib.metadata
for pkg in ["scanpy", "anndata", "squidpy", "bin2cell", "stardist", "tensorflow", "celltypist",
            "liana", "decoupler", "pydeseq2", "geopandas", "spatialdata", "tifffile"]:
    try:
        importlib.import_module(pkg)
        print(f"{pkg:12s} {importlib.metadata.version(pkg)}")
    except Exception as e:
        print(f"{pkg:12s} NOT AVAILABLE -> {e}")

# %% [markdown]
# ### 0.4 Downloading the data
#
# Everything is public. From the repository root, run once:
#
# ```bash
# bash scripts/download_data.sh
# ```
#
# This takes ~17 GB of disk. The script runs the following commands, which you can also run by hand:
#
# ```bash
# mkdir -p data/raw/P2CRC data/raw/flex data/raw/metadata && cd data/raw
# B=https://cf.10xgenomics.com/samples/spatial-exp/3.0.0/Visium_HD_Human_Colon_Cancer_P2/Visium_HD_Human_Colon_Cancer_P2
# # Space Ranger binned outputs (2, 8, 16 µm) - ~16 GB
# wget ${B}_binned_outputs.tar.gz && tar -xzf Visium_HD_Human_Colon_Cancer_P2_binned_outputs.tar.gz -C P2CRC
# # full-resolution H&E image (needed for nucleus segmentation) and run metrics
# wget ${B}_tissue_image.btf ${B}_metrics_summary.csv ${B}_web_summary.html -P P2CRC
# # published metadata from the paper's GitHub (bin labels, single-cell labels)
# G=https://github.com/10XGenomics/HumanColonCancer_VisiumHD/raw/main/MetaData
# wget -P metadata $G/P2CRC_Metadata.parquet $G/SingleCell_MetaData.csv.gz
# # Chromium Flex single-cell matrices (GEO GSE280318), 32 small .h5 files
# curl -s "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE280318&targ=gsm&form=text&view=brief" \
#   | grep -oE 'ftp://[^ ]+(CRC|NAT)_BC[0-9]_count_filtered_feature_bc_matrix.h5' | sed 's#^ftp://#https://#' > flex/urls.txt
# (cd flex && xargs -n 1 wget -q < urls.txt)
# ```

# %% tags=["adapt"]
# 🟡 NEEDS YOUR JUDGEMENT
#   Set ROOT / SR_OUT / HE_IMAGE / SAMPLE to your own Space Ranger output folder and the
#   full-resolution image you gave Space Ranger. Nothing else in this cell needs changing.
# ──────────────────────────────────────────────────────────────────────
import os, json, warnings, time
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"           # silence TensorFlow (used by StarDist)
os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = str(2**40)  # allow OpenCV (used by bin2cell) to read very large H&E images
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import anndata as ad
import scanpy as sc
import squidpy as sq

sc.settings.verbosity = 1
sc.settings.n_jobs = 16
mpl.rcParams.update({"figure.dpi": 90, "savefig.dpi": 150, "figure.facecolor": "white",
                     "axes.spines.top": False, "axes.spines.right": False})

# ---- paths: the only thing you should need to change for your own data -------------------------------
ROOT = Path("..").resolve()                                     # tutorial root folder
RAW = ROOT / "data/raw"
SR_OUT = RAW / "P2CRC"                                          # Space Ranger "outs" folder
BINNED = SR_OUT / "binned_outputs"
HE_IMAGE = SR_OUT / "Visium_HD_Human_Colon_Cancer_P2_tissue_image.btf"   # full-res image given to Space Ranger
PROC = ROOT / "data/processed"; PROC.mkdir(parents=True, exist_ok=True)
FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
SAMPLE = "P2CRC"
SEED = 0
print("Space Ranger output:", BINNED, BINNED.exists())

# %% [markdown]
# ### Helper functions
#
# Visium HD datasets have hundreds of thousands of bins (8 µm) or millions (2 µm). General-purpose
# spatial plotting functions get slow at that size, so we define a small, fast plotting helper. It draws
# each bin or cell as a point at its **micrometre** coordinate, optionally on top of the H&E image.
#
# Coordinate conventions (worth learning once):
# * Space Ranger stores bin centres in **full-resolution image pixels**: `pxl_col_in_fullres` (x) and
#   `pxl_row_in_fullres` (y).
# * `scalefactors_json.json` gives `microns_per_pixel`, plus scale factors for the downsampled `hires`
#   and `lowres` PNGs.
# * We keep pixels in `obsm["spatial"]`, which squidpy and bin2cell expect, and micrometres in
#   `obsm["spatial_um"]`, which we use for all distances.

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
# ──────────────────────────────────────────────────────────────────────
def load_scalefactors(bin_dir):
    with open(Path(bin_dir) / "spatial/scalefactors_json.json") as f:
        return json.load(f)

SF = load_scalefactors(BINNED / "square_008um")
MPP = SF["microns_per_pixel"]          # µm per full-resolution pixel
print(SF)
he_hires = plt.imread(BINNED / "square_008um/spatial/tissue_hires_image.png")   # ~6k px downsampled H&E
HIRES = (he_hires, SF["tissue_hires_scalef"])

def plot_spatial(adata, color=None, ax=None, s=None, cmap="viridis", palette=None, img=None,
                 crop_um=None, title=None, vmax=None, legend=True, alpha=1.0, order=None, **kw):
    """Fast scatter of bins/cells in µm coordinates.
    color: obs column or gene name (None = grey). crop_um = (xmin, xmax, ymin, ymax) in µm.
    img: optional (image_array, scale) where scale converts full-res pixels -> image pixels."""
    xy = adata.obsm["spatial_um"]
    mask = np.ones(adata.n_obs, bool)
    if crop_um is not None:
        x0, x1, y0, y1 = crop_um
        mask = (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)
    xy = xy[mask]
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 7))
    if img is not None:
        im, scale = img
        k = scale / MPP                                  # µm -> image pixels
        if crop_um is None:
            ext = [0, im.shape[1] / k, im.shape[0] / k, 0]
            ax.imshow(im, extent=ext)
        else:
            r0, r1 = int(max(y0 * k, 0)), int(min(y1 * k, im.shape[0]))
            c0, c1 = int(max(x0 * k, 0)), int(min(x1 * k, im.shape[1]))
            ax.imshow(im[r0:r1, c0:c1], extent=[c0 / k, c1 / k, r1 / k, r0 / k])
    if s is None:
        s = max(0.05, min(30, 2e5 / max(mask.sum(), 1)))
    if color is None:
        ax.scatter(xy[:, 0], xy[:, 1], s=s, c="lightgrey", marker="s", edgecolors="none", rasterized=True)
    elif color in adata.obs and not pd.api.types.is_numeric_dtype(adata.obs[color]):
        cat = adata.obs[color].astype("category")
        cats = list(cat.cat.categories) if order is None else order
        if palette is None:
            key = f"{color}_colors"
            if key in adata.uns and len(adata.uns[key]) == len(cat.cat.categories):
                palette = dict(zip(cat.cat.categories, adata.uns[key]))
            else:
                base = sc.pl.palettes.default_102 if len(cats) > 20 else sc.pl.palettes.default_20
                palette = dict(zip(cats, base))
        vals = cat.values[mask]
        for c in cats:
            m = np.asarray(vals == c)
            if m.any():
                ax.scatter(xy[m, 0], xy[m, 1], s=s, c=palette.get(c, "lightgrey"), marker="s", edgecolors="none",
                           label=c, rasterized=True, alpha=alpha)
        if legend:
            ax.legend(markerscale=max(1, 6 / np.sqrt(s)), bbox_to_anchor=(1.01, 1), loc="upper left",
                      frameon=False, fontsize=8, ncol=1 + len(cats) // 25)
    else:
        if color in adata.obs:
            v = adata.obs[color].values[mask].astype(float)
        else:
            v = adata[mask, color].X
            v = np.asarray(v.todense()).ravel() if sp.issparse(v) else np.asarray(v).ravel()
        o = np.argsort(v)                                # plot high values on top
        sca = ax.scatter(xy[o, 0], xy[o, 1], c=v[o], s=s, cmap=cmap, marker="s", edgecolors="none", rasterized=True,
                         vmax=vmax if vmax is not None else np.percentile(v, 99.5) + 1e-9, alpha=alpha, **kw)
        plt.colorbar(sca, ax=ax, shrink=0.5)
    ax.set_aspect("equal")
    if crop_um is not None:
        ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)
    elif not ax.yaxis_inverted():
        ax.invert_yaxis()
    ax.set_title(title if title is not None else (color or ""))
    ax.set_xlabel("µm"); ax.set_ylabel("µm")
    return ax


def show_he(ax, adata=None, crop_um=None, title="H&E"):
    """Show the hires H&E in µm coordinates, limited to the area covered by `adata` (or to crop_um)."""
    im, scale = HIRES
    k = scale / MPP                                      # µm -> hires pixels
    ax.imshow(im, extent=[0, im.shape[1] / k, im.shape[0] / k, 0])
    if crop_um is None and adata is not None:
        xy = adata.obsm["spatial_um"]
        crop_um = (xy[:, 0].min(), xy[:, 0].max(), xy[:, 1].min(), xy[:, 1].max())
    if crop_um is not None:
        ax.set_xlim(crop_um[0], crop_um[1]); ax.set_ylim(crop_um[3], crop_um[2])
    ax.set_aspect("equal"); ax.set_title(title); ax.set_xlabel("µm"); ax.set_ylabel("µm")
    return ax

# %% [markdown]
# ## Part 10 — Adapting the workflow to your own data
#
# The analysis above uses one sample. Real projects have several samples, sometimes several tissue
# pieces per slide, newer Space Ranger versions and, for the Gene + Protein assay, a protein matrix.
# This part covers those cases. The code blocks are templates: they are shown but not executed here,
# because they need data this tutorial does not download.
#
# ### 10.1 Several samples and tissue microarrays (several donors on one capture area)
#
# When several tissue pieces (cores) from different donors sit on one capture area, Space Ranger
# processes them as **one** sample. You must assign each bin or cell to its piece and donor yourself.
# The pieces are separated by empty glass, so they are **connected components** of the in-tissue bins.
# Below we run the function on our sample, which is a single piece of tissue. On a tissue array you
# would see one component per core.

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
# ──────────────────────────────────────────────────────────────────────
def split_tissue_pieces(adata, link_um=50, min_bins=2000):
    """Assign each bin/cell to a connected tissue piece. Pieces smaller than min_bins are labelled -1 (debris)."""
    xy = adata.obsm["spatial_um"]
    pairs = cKDTree(xy).query_pairs(r=link_um, output_type="ndarray")
    G = sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(xy), len(xy)))
    _, comp = connected_components(G, directed=False)
    sizes = np.bincount(comp)
    order = {c: i for i, c in enumerate(np.argsort(-sizes))}
    return np.array([order[c] if sizes[c] >= min_bins else -1 for c in comp])

if "adata8" not in globals():
    adata8 = sc.read_h5ad(PROC / f"{SAMPLE}_8um_clustered.h5ad")
adata8.obs["piece"] = split_tissue_pieces(adata8).astype(str)
print(adata8.obs.piece.value_counts().head())
fig, ax = plt.subplots(figsize=(6, 6))
plot_spatial(adata8, "piece", ax=ax, title="tissue pieces (one per core on a TMA)"); plt.show()

# %% [markdown]
# Then attach the donor with a small table you write by hand, by looking at the plot of piece numbers
# next to your array layout:
#
# ```python
# piece_to_donor = pd.read_csv("slideA_pieces.csv", dtype=str).set_index("piece").donor   # columns: piece, donor
# adata.obs["donor"] = adata.obs.piece.map(piece_to_donor)
# ```
#
# For cells from Part 3, assign the piece of the nearest 8 µm bin, or run `split_tissue_pieces` on the
# cells with `link_um=30`.
#
# A common design has **one slide per condition** (e.g. tissue A and tissue B), each holding cores from
# several donors. Load each slide, split it into pieces/donors, and concatenate:
#
# ```python
# slides = {"tissueA": "path/to/slideA/outs", "tissueB": "path/to/slideB/outs"}
# objs = []
# for tissue, outs in slides.items():
#     a = read_bins(Path(outs) / "binned_outputs/square_008um")        # function from Part 1
#     a.obs["slide"], a.obs["tissue"] = Path(outs).parent.name, tissue
#     a.obs["piece"] = split_tissue_pieces(a).astype(str)
#     objs.append(a)
# adata = ad.concat(objs, label=None, index_unique="-", merge="same")
# ```
#
# When each condition sits on its own slide, **slide and condition are confounded**: any slide effect
# looks like a condition difference. A donor-matched design helps: for donors sampled in both
# conditions, compare the conditions *within* each donor (paired pseudobulk, `~ donor + tissue`). Check
# QC metrics per slide (Part 1) to judge how large a slide effect might be.
#
# ### 10.2 Space Ranger ≥ 4.0: built-in cell segmentation
#
# Space Ranger 4 segments nuclei on the H&E itself, using a StarDist-based model trained by 10x. It then
# expands them into cells and writes:
#
# ```
# outs/segmented_outputs/
# ├── filtered_feature_cell_matrix.h5          <- cell × feature matrix (use this instead of Part 3)
# ├── cell_segmentations.geojson               <- cell polygons
# ├── nucleus_segmentations.geojson            <- nucleus polygons
# └── spatial/ ...
# outs/barcode_mappings.parquet                <- which 2 µm square belongs to which cell / nucleus
# ```
#
# TENGU (Wanchai *et al.*) found Space Ranger 4's segmentation comparable to its own best method and
# better than default bin2cell. In practice: **if you have Space Ranger ≥ 4 output, start from its
# cells**, check them by eye as in Part 3.6, and run bin2cell only if they look poor in your tissue.
# Loading them:
#
# ```python
# import geopandas as gpd
# seg = Path(outs) / "segmented_outputs"
# cells = sc.read_10x_h5(seg / "filtered_feature_cell_matrix.h5", gex_only=False)
# poly = gpd.read_file(seg / "cell_segmentations.geojson")            # one polygon per cell, in full-res pixels
# poly["cell_id"] = poly["cell_id"].astype(str)                       # check the id column name in your file
# poly = poly.set_index("cell_id").loc[cells.obs_names]
# cells.obsm["spatial"] = np.c_[poly.geometry.centroid.x, poly.geometry.centroid.y]
# cells.obsm["spatial_um"] = cells.obsm["spatial"] * MPP
# cells.obs["area_um2"] = poly.geometry.area.values * MPP**2
# ```
#
# The `spatialdata-io` package also reads the whole `outs/` folder (bins, cells, polygons and images)
# into one `SpatialData` object: `spatialdata_io.visium_hd(outs)`. That is convenient for interactive
# viewing with `napari-spatialdata`.
#
# ### 10.3 The protein panel (Visium HD Spatial Gene + Protein Expression)
#
# With the protein assay, the same h5 files contain **two feature types**: the ~18k genes and the
# antibody-derived tags (the 10x human protein panel has ~200 proteins, including **isotype controls**, e.g. mouse IgG1/2a/2b/3 and
# rabbit IgG). Load everything, then split by feature type:
#
# ```python
# a = sc.read_10x_h5(seg / "filtered_feature_cell_matrix.h5", gex_only=False)   # gex_only=False keeps proteins
# print(a.var.feature_types.value_counts())          # e.g. "Gene Expression" and "Protein Expression"
# rna  = a[:, a.var.feature_types == "Gene Expression"].copy()
# prot = a[:, a.var.feature_types != "Gene Expression"].copy()
# ```
#
# **Normalising protein counts.** Antibody counts are not like RNA counts: every bin or cell has
# non-specific background, and per-antibody background differs. Common practice from CITE-seq:
# 1. **CLR** (centred log-ratio) per cell or per protein: `muon.prot.pp.clr(prot)`, or by hand
#    `np.log1p(x) - np.log1p(x).mean(axis)`.
# 2. Or **dsb** (Mulè *et al.* 2022), which uses empty droplets / background and isotype controls. On
#    Visium HD, bins outside the tissue (Part 1.7) can play the role of empty droplets.
# 3. Use the **isotype controls** to judge background: a protein whose signal is not above isotype
#    levels in any region carries no information.
#
# **What protein adds to your questions.**
# * Validation: does protein agree with RNA for markers (e.g. CD68, CD163 and CD206 for macrophages;
#   CD326/EpCAM and CDH1 for epithelium)? Check the RNA–protein correlation per marker across cells or
#   8 µm bins.
# * Better annotation of immune cells, where RNA is sparse (CD4, CD20, CD45RA, CD57, CD11c).
# * Functional proteins with no good RNA proxy: phospho-proteins (pSTAT1, pSMAD1, pCTNNB1), MMP9, SPP1,
#   VEGFA. These are often directly relevant to tissue remodelling and invasion questions.
# * A guard against spill-over (Part 7.5): protein is measured by a different readout, so agreement
#   between RNA and protein makes a near-vs-far finding more convincing.
#
# All of Parts 6–9 work unchanged on protein: put CLR-normalised protein values in `.X` of an AnnData
# with the same `obsm["spatial_um"]`.

# %% [markdown]
# ## Summary and checklist
#
# | Step | Decision | Default used here | Where it came from |
# |---|---|---|---|
# | Run QC | sequencing saturation, UMIs/bin per sample | report per sample; resequence if saturation is low | Hasan *et al.* |
# | Bin QC | min UMIs per 8 µm bin | 100 | Oliveira, Hasan |
# | Resolution | 8 µm bins vs segmented cells | bins for compartments/domains, cells for cell types and distances | Oliveira, Ren |
# | Segmentation | tool and expansion | bin2cell, H&E + GEX StarDist, ≤ 4 µm expansion (or Space Ranger 4 cells) | bin2cell, ENACT, TENGU |
# | Annotation | method | CellTypist on a depth-matched reference + marker-score check | ENACT, Ren, TENGU |
# | Validation | orthogonal labels | agreement with RCTD labels, marker dotplots, H&E | Oliveira |
# | Spatial stats | graph | 20 µm radius graph; niches at 50 µm | Oliveira, Schürch |
# | Structures | definition | connected components of structure cells after removing isolated cells | Oliveira (periphery), Hasan (lumens) |
# | Distances | resolution | do not interpret < ~15 µm; use bands | Part 1.7, Oliveira |
# | Near vs far | artefact control | flag spill-over genes with the scRNA-seq reference | Part 7.5 |
# | Statistics | replicate unit | **donor** (pseudobulk, paired where possible) | Squair *et al.* |
#
# ### Typical questions and where they are answered
#
# | Question | Tutorial sections |
# |---|---|
# | Do structures (e.g. glands) differ between two tissues/conditions, and are there subtypes of structures? | 7.1 define structures → 7.4 per-structure pseudobulk + clustering → compare subtype proportions per donor; 9.2 paired pseudobulk DE (`~ donor + tissue`); 10.3 protein |
# | Does cell type X change its expression when it is close to a structure? | 7.2 distance of every cell to the nearest structure → 7.5 near-vs-far with spill-over flag → 9.2 pseudobulk per donor × (near/far) |
# | Do structures change with the proximity of cell type X (stress, remodelling, differentiation, secretion)? | 7.4 per-structure environment (density of X in a ring, distance to the nearest X) → correlation with structure gene expression and pathway scores (9.1: PROGENy, Hallmark sets such as hypoxia, EMT, unfolded protein response, apoptosis) |
# | Which signals pass between X and the structure? | 8: LIANA on structure + ring interfaces; local bivariate maps; compare interfaces between conditions |
# | Which other cells accompany X around the structure (a microenvironment)? | 7.3 composition by distance band, split by presence of X; 6.5 niches; 6.2/6.3 co-occurrence |
#
# ### References
#
# * Oliveira MF *et al.* High-definition spatial transcriptomic profiling of immune cell populations in colorectal cancer. *Nat Genet* 57, 1512–1523 (2025). Code: github.com/10XGenomics/HumanColonCancer_VisiumHD
# * Wang C *et al.* Integrating scRNA-seq and Visium HD for the analysis of the tumor microenvironment in the progression of colorectal cancer. *Int Immunopharmacol* (2024).
# * Kamel M *et al.* ENACT: End-to-End Analysis of Visium High Definition (HD) Data. *Bioinformatics* 41, btaf094 (2025). Code: github.com/Sanofi-Public/enact-pipeline
# * Wanchai V *et al.* A transcriptomic-driven segmentation and cell simulation framework for high-resolution spatial transcriptomics and cell-cell communication (TENGU). *bioRxiv* 2026.04.24.720489. Code: github.com/visanuwan/TENGU
# * Ren P *et al.* Systematic benchmarking of high-throughput subcellular spatial transcriptomics platforms across human tumors. *Nat Commun* 16, 9232 (2025). Code: github.com/zenglab-pku/SPATCH
# * Hasan F *et al.* High-resolution spatial transcriptomics of adult and pediatric human liver with Visium HD. *Sci Data* 13, 1411 (2026). Code: github.com/faizanhasan20/VisiumHD-Liver
# * Polański K *et al.* Bin2cell reconstructs cells from high resolution Visium HD data. *Bioinformatics* 40, btae546 (2024).
# * Domínguez Conde C *et al.* (CellTypist) *Science* 376, eabl5197 (2022).
# * Dimitrov D *et al.* (LIANA+) *Nat Cell Biol* 26, 1613–1622 (2024).
# * Badia-i-Mompel P *et al.* (decoupler) *Bioinformatics Advances* 2, vbac016 (2022).
# * Palla G *et al.* (Squidpy) *Nat Methods* 19, 171–178 (2022).
# * Schürch CM *et al.* Coordinated cellular neighborhoods orchestrate antitumoral immunity at the colorectal cancer invasive front. *Cell* 182, 1341–1359 (2020).
# * Squair JW *et al.* Confronting false discoveries in single-cell differential expression. *Nat Commun* 12, 5692 (2021).

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
# ──────────────────────────────────────────────────────────────────────
# software versions used for this run (include this in your methods section)
import sys, platform
print("python", sys.version.split()[0], "|", platform.platform())
for pkg in ["scanpy", "anndata", "squidpy", "bin2cell", "stardist", "tensorflow", "celltypist", "liana",
            "decoupler", "pydeseq2", "numpy", "scipy", "scikit-learn", "pandas"]:
    print(f"{pkg:12s} {importlib.metadata.version(pkg)}")

# %% [markdown]
# ## Part 4 — A single-cell reference
#
# **Why a reference?** Clusters of Visium HD bins or cells are good at finding *compartments*. Naming
# fine cell types (CD4 vs CD8 T cells, macrophage subsets, closely related stromal states) from sparse spatial data alone is
# hard. Oliveira *et al.* conclude that unsupervised clustering is enough for structured cell types
# (epithelium of glands), but **scattered or small cell types need a single-cell reference**. Every
# paper above with fine cell types used one: RCTD with a Flex reference (Oliveira), RCTD with a liver
# atlas (Hasan), or majority voting over five transfer tools (Ren).
#
# **Choosing a reference**, in order of preference:
# 1. single-cell / single-nucleus data **from the same samples or donors**. This is the case here, and
#    often for real projects (a scRNA-seq dataset of the same tissue);
# 2. a published atlas of the same tissue and condition (e.g. from the Human Cell Atlas / CELLxGENE);
# 3. marker gene lists (Part 5.3) when no reference exists.
#
# **Checks before using a reference:** the cell types you expect in the tissue must be present; the
# labels must be at the granularity you want; and the gene names must match the Visium HD probe set.
#
# Here we rebuild the published Chromium Flex dataset (8 donors/blocks, ~280k cells) from the GEO
# matrices and attach the authors' labels.

# %% tags=["crc"]
# 🔴 CRC-SPECIFIC (this example dataset only)
#   Rebuilds the CRC single-cell reference from GEO. For your data, REPLACE Part 4 with loading your own
#   reference, e.g.:  ref = sc.read_h5ad('my_scRNAseq.h5ad')  (raw counts in ref.X, gene symbols as var_names).
# ──────────────────────────────────────────────────────────────────────
REF_H5AD = PROC / "flex_reference.h5ad"
flex_dir = RAW / "flex"
meta = pd.read_csv(RAW / "metadata/SingleCell_MetaData.csv.gz")
print(meta.shape)
meta.head()

# %% [markdown]
# The metadata barcodes carry a numeric suffix (`-1` … `-32`) from `cellranger aggr`, which appends the
# library index. The GEO files are the 32 libraries in aggregation order (by GEO sample, then probe
# barcode). We reproduce that order and check that the cell counts match.

# %% tags=["crc"]
# 🔴 CRC-SPECIFIC (this example dataset only)
#   (see above) - replace with your own reference.
# ──────────────────────────────────────────────────────────────────────
if REF_H5AD.exists():
    ref = sc.read_h5ad(REF_H5AD)
else:
    files = sorted(flex_dir.glob("GSM*_count_filtered_feature_bc_matrix.h5"),
                   key=lambda f: (f.name.split("_")[0], f.name.split("_")[3]))   # (GSM, BCx)
    meta["lib"] = meta.Barcode.str.split("-").str[1].astype(int)
    parts = []
    for i, f in enumerate(files, start=1):
        a = sc.read_10x_h5(f)
        a.var_names_make_unique()
        a.obs_names = a.obs_names.str.replace("-1$", f"-{i}", regex=True)
        patient = f.name.split("_")[2]
        expected = meta[meta.lib == i]
        assert (expected.Patient == patient).all() and len(expected) == a.n_obs, f"order mismatch at {f.name}"
        parts.append(a)
    ref = ad.concat(parts, merge="same")
    ref.obs = ref.obs.join(meta.set_index("Barcode")[["Patient", "QCFilter", "Level1", "Level2", "UMAP1", "UMAP2"]])
    ref = ref[ref.obs.QCFilter == "Keep"].copy()
    ref.obsm["X_umap"] = ref.obs[["UMAP1", "UMAP2"]].to_numpy()
    ref.write_h5ad(REF_H5AD)
print(ref)
print("genes shared with the Visium HD panel:", len(set(ref.var_names) & set(adata8.var_names)))

# %% tags=["crc"]
# 🔴 CRC-SPECIFIC (this example dataset only)
#   Plots the CRC reference's own UMAP. For your reference: sc.pl.umap(ref, color='your_label_column').
# ──────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(18, 7))
sc.pl.umap(ref, color="Level1", ax=axes[0], show=False, frameon=False, s=1, title="Reference: Level 1")
sc.pl.umap(ref, color="Level2", ax=axes[1], show=False, frameon=False, s=1, title="Reference: Level 2",
           legend_fontsize=6)
plt.tight_layout(); plt.show()
ref.obs.groupby("Level1", observed=True).Level2.value_counts().rename("cells").reset_index().query("cells > 0") \
   .groupby("Level1").apply(lambda d: ", ".join(f"{r.Level2} ({r.cells})" for r in d.itertuples())).to_frame("Level 2 types")

# %% [markdown]
# **Choosing the label level.** Level 2 has ~40 types, some of which are very rare or very similar
# (e.g. "Tumor I–V", proliferating states). Spatial data cannot separate all of them. We will:
# * use **Level 1 plus a few biologically important Level 2 splits** (T-cell subsets, macrophage vs
#   other myeloid, goblet vs enterocyte) as our working annotation;
# * keep tumour subclusters merged ("Tumor"), because they are patient-specific states rather than cell
#   types.
#
# This kind of curated "Level 1.5" is usually the right granularity for spatial data: major lineages,
# plus the specific subtypes your biological question depends on.

# %% tags=["crc"]
# 🔴 CRC-SPECIFIC (this example dataset only)
#   Maps the CRC labels to a curated level. For your data, just create the column the rest of the
#   tutorial uses:  ref.obs['celltype'] = ref.obs['your_label_column'].astype('category')
# ──────────────────────────────────────────────────────────────────────
def curated_label(row):
    l1, l2 = row.Level1, row.Level2
    if l1 == "Tumor": return "Tumor"
    if l1 == "T cells":
        return {"CD4 T cell": "CD4 T", "CD8 T cell": "CD8 T", "NK": "NK", "Treg": "CD4 T"}.get(l2, "T other")
    if l1 == "Myeloid":
        if "Macrophage" in l2: return "Macrophage"
        if l2 in ("Neutrophil",): return "Neutrophil"
        if l2 in ("Mast",): return "Mast"
        return "Dendritic cell"
    if l1 == "B cells": return "Plasma" if l2 == "Plasma" else "B cell"
    if l1 == "Intestinal Epithelial":
        return {"Goblet": "Goblet", "Enterocyte": "Enterocyte"}.get(l2, "Epithelial other")
    if l1 == "Fibroblast": return "Fibroblast"
    if l1 == "Smooth Muscle": return "Pericyte" if l2 == "Pericytes" else "Smooth muscle"
    if l1 == "Endothelial": return "Endothelial"
    if l1 == "Neuronal": return "Enteric glia/neuronal"
    return l1

ref.obs["celltype"] = ref.obs.apply(curated_label, axis=1).astype("category")
pd.crosstab(ref.obs.Level2, ref.obs.celltype).loc[:, lambda d: d.sum() > 0].style.background_gradient(axis=None, cmap="Blues")

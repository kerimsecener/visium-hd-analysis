# %% [markdown]
# ## Part 2 — Unsupervised analysis of 8 µm bins
#
# This is the "standard" Visium HD analysis that every paper above starts with. Treat each 8 µm bin like
# a cell, then normalise, find variable genes, run PCA, build a neighbour graph, cluster, and look at
# the clusters in space.
#
# Two Visium HD specifics:
# * **Size.** ~430k bins is fine for PCA and Leiden clustering, but UMAP and marker tests on all bins
#   are slow and add nothing. We compute them on a random **sketch** of the bins. Oliveira *et al.* did
#   the same with Seurat's sketching on 15% of bins.
# * **Mixed bins.** Many bins contain parts of two cells, so some clusters are mixtures (e.g.
#   "tumour + macrophage") rather than cell types. Clusters of 8 µm bins are best read as
#   **tissue compartments**. Cell types come in Parts 3–5.

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
# ──────────────────────────────────────────────────────────────────────
if "adata8" not in globals():
    adata8 = sc.read_h5ad(PROC / f"{SAMPLE}_8um_qc.h5ad")

sc.pp.normalize_total(adata8, target_sum=1e3)   # bins have ~500 UMIs; 1e3 keeps values on a natural scale
sc.pp.log1p(adata8)
# variable genes with the Seurat v3 method on raw counts, estimated on a subsample for speed
rng = np.random.default_rng(SEED)
sub = rng.choice(adata8.n_obs, 100_000, replace=False)
hvg = sc.pp.highly_variable_genes(adata8[sub], layer="counts", flavor="seurat_v3", n_top_genes=3000,
                                  inplace=False)
adata8.var["highly_variable"] = hvg["highly_variable"].values
sc.pp.pca(adata8, n_comps=50, mask_var="highly_variable", random_state=SEED)
sc.pl.pca_variance_ratio(adata8, n_pcs=50, log=True)

# %% [markdown]
# The elbow is at ~20–30 PCs. Oliveira *et al.* used 20–25 PCs and Ren *et al.* 30. We use 30.
# Leiden clustering runs on the full kNN graph of all bins. We use the fast `igraph` implementation;
# expect a few minutes.

# %% tags=["adapt"]
# 🟡 NEEDS YOUR JUDGEMENT
#   resolution=0.5 controls how many clusters you get. Higher = more, smaller clusters. Try 0.3-1.0
#   and keep the value whose clusters you can explain with marker genes and the H&E.
# ──────────────────────────────────────────────────────────────────────
t0 = time.time()
sc.pp.neighbors(adata8, n_neighbors=15, n_pcs=30, random_state=SEED)
sc.tl.leiden(adata8, resolution=0.5, flavor="igraph", n_iterations=2, key_added="leiden", random_state=SEED)
print(f"{adata8.obs.leiden.nunique()} clusters in {time.time() - t0:.0f}s")
adata8.obs.leiden.value_counts().sort_index().to_frame("bins").T

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
# ──────────────────────────────────────────────────────────────────────
# UMAP on a sketch of 60k bins (visualisation only)
sketch_idx = np.sort(rng.choice(adata8.n_obs, 60_000, replace=False))
sk = adata8[sketch_idx].copy()
sc.pp.neighbors(sk, n_neighbors=15, n_pcs=30, random_state=SEED)
sc.tl.umap(sk, random_state=SEED)
adata8.uns["leiden_colors"] = sk.uns.get("leiden_colors", None) or list(sc.pl.palettes.default_20[:adata8.obs.leiden.nunique()])
sk.uns["leiden_colors"] = adata8.uns["leiden_colors"]

fig, axes = plt.subplots(1, 2, figsize=(17, 7), gridspec_kw={"width_ratios": [1, 1.3]})
sc.pl.umap(sk, color="leiden", ax=axes[0], show=False, legend_loc="on data", frameon=False, s=3)
plot_spatial(adata8, "leiden", ax=axes[1], title="Leiden clusters (8 µm bins)")
plt.tight_layout(); plt.show()

# %% [markdown]
# ### 2.1 What are the clusters? Marker genes
#
# We test each cluster against the rest on a balanced subsample (up to 3,000 bins per cluster), with a
# Wilcoxon test. For annotation we also plot canonical markers for colon tissue.

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
# ──────────────────────────────────────────────────────────────────────
bal = (adata8.obs.groupby("leiden", observed=True)
       .apply(lambda d: d.sample(min(len(d), 3000), random_state=SEED)).index.get_level_values(-1))
mk = adata8[bal].copy()
sc.tl.rank_genes_groups(mk, "leiden", method="wilcoxon", pts=True)
top = sc.get.rank_genes_groups_df(mk, None)
top = top[(top.pvals_adj < 0.01) & (top.logfoldchanges > 1)]
top_markers = top.groupby("group", observed=True).head(8).groupby("group", observed=True).names.apply(", ".join)
display(top_markers.to_frame("top markers"))

# %% tags=["adapt"]
# 🟡 NEEDS YOUR JUDGEMENT
#   The `canonical` marker lists are for COLON tissue. Replace them with 3-5 well-known marker genes
#   for each compartment/cell type expected in YOUR tissue (the dict keys become compartment names).
# ──────────────────────────────────────────────────────────────────────
canonical = {
    "Tumour": ["CEACAM6", "CEACAM5", "PYGB", "SYNGR2"],
    "Normal epithelium": ["PIGR", "CA1", "SLC26A3", "CLCA1", "FCGBP"],
    "Fibroblast": ["COL1A1", "COL3A1", "DCN", "LUM"],
    "Smooth muscle": ["DES", "ACTG2", "MYH11"],
    "Endothelial": ["PECAM1", "VWF", "PLVAP", "CD34"],
    "Myeloid": ["CD68", "C1QC", "LYZ", "CD14"],
    "T cells": ["CD3E", "CD2", "TRAC"],
    "B / plasma": ["JCHAIN", "IGHA1", "MZB1", "IGKC"],
}
sc.pl.dotplot(mk, canonical, groupby="leiden", standard_scale="var", dendrogram=False)

# %% [markdown]
# Based on the markers, we give each cluster a compartment name. **This mapping is specific to this
# run.** Leiden cluster numbers change with software versions and parameters, so the dictionary below
# is built *automatically* from marker scores instead of being hard-coded. For your own data, check the
# assignment by eye against the dotplot and the H&E.

# %% tags=["adapt"]
# 🟡 NEEDS YOUR JUDGEMENT
#   Uses your `canonical` dict from the previous cell. Check the resulting cluster -> compartment
#   table against the dotplot and the H&E, and rename by hand if needed.
# ──────────────────────────────────────────────────────────────────────
for comp, genes in canonical.items():
    sc.tl.score_genes(adata8, [g for g in genes if g in adata8.var_names], score_name=f"score_{comp}",
                      random_state=SEED)
score_cols = [f"score_{c}" for c in canonical]
cl_scores = adata8.obs.groupby("leiden", observed=True)[score_cols].mean()
# z-score each compartment score across clusters, then give each cluster its best compartment;
# if the runner-up is almost as strong (>= 80%), call it a mixture, e.g. "Myeloid / T cells"
z = (cl_scores - cl_scores.mean()) / cl_scores.std()
z.columns = z.columns.str.replace("score_", "")
def name_cluster(row):
    top2 = row.sort_values(ascending=False)
    return top2.index[0] if top2.iloc[1] < 0.8 * top2.iloc[0] else f"{top2.index[0]} / {top2.index[1]}"
cluster2comp = z.apply(name_cluster, axis=1)
adata8.obs["compartment"] = adata8.obs.leiden.map(cluster2comp).astype("category")
display(pd.concat([cluster2comp.rename("compartment"), top_markers.rename("top markers")], axis=1))

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
# ──────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(18, 7))
plot_spatial(adata8, "compartment", ax=axes[0], title="Compartments (from 8 µm clusters)")
show_he(axes[1], adata8, title="H&E (capture area)")
plt.tight_layout(); plt.show()

# %% [markdown]
# ### 2.2 Look closer: a zoomed region with the H&E
#
# A whole-section view hides most of the detail. Always zoom in on regions you know (a gland, the tumour
# edge) and compare with the H&E. For zooms we use the **full-resolution** image, read lazily.

# %% tags=["adapt"]
# 🟡 NEEDS YOUR JUDGEMENT
#   ZOOM is a region (in µm) of THIS tissue. Pick a region of your own tissue: read approximate
#   coordinates off the axes of the whole-section plots above.
# ──────────────────────────────────────────────────────────────────────
import tifffile, zarr
he_store = tifffile.imread(HE_IMAGE, aszarr=True)
he_full = zarr.open(he_store, mode="r")
he_full = he_full[0] if isinstance(he_full, zarr.Group) else he_full     # level 0 = full resolution
print("full-res H&E:", he_full.shape)

def he_crop(crop_um):
    """Return (image, extent) for a µm crop of the full-resolution H&E."""
    x0, x1, y0, y1 = [int(v / MPP) for v in crop_um]
    return np.asarray(he_full[y0:y1, x0:x1]), [crop_um[0], crop_um[1], crop_um[3], crop_um[2]]

ZOOM = (14200, 15000, 3000, 3800)     # µm: chosen to include tumour, stroma and normal mucosa (see the full view)
im, ext = he_crop(ZOOM)
fig, axes = plt.subplots(1, 3, figsize=(20, 6.5))
axes[0].imshow(im, extent=ext); axes[0].set_title("H&E (full resolution)")
plot_spatial(adata8, "compartment", ax=axes[1], crop_um=ZOOM, s=14, title="compartment")
plot_spatial(adata8, "CEACAM6", ax=axes[2], crop_um=ZOOM, s=14, cmap="Reds", title="CEACAM6 (tumour)")
plt.tight_layout(); plt.show()

# %% [markdown]
# ### 2.3 Comparison with the published clustering
#
# Oliveira *et al.* published their unsupervised level-1 annotation for every 8 µm bin. Comparing it to
# ours is a sanity check that our pipeline reproduces theirs. They used Seurat in R, and we use scanpy in
# Python. The two should agree on the major compartments, not on exact cluster boundaries.

# %% tags=["crc"]
# 🔴 CRC-SPECIFIC (this example dataset only)
#   Compares with the published labels of the CRC paper. Skip this cell for your own data
#   (or compare with your own previous annotation, e.g. from Loupe Browser, in the same way).
# ──────────────────────────────────────────────────────────────────────
pub = pd.read_parquet(RAW / "metadata/P2CRC_Metadata.parquet").set_index("barcode")
adata8.obs = adata8.obs.join(pub[["UnsupervisedL1", "DeconvolutionClass", "DeconvolutionLabel1",
                                  "DeconvolutionLabel2", "Periphery"]])
ct = pd.crosstab(adata8.obs.compartment, adata8.obs.UnsupervisedL1.fillna("NA"), normalize="index")
plt.figure(figsize=(9, 4.5))
sns.heatmap(ct, cmap="Blues", annot=True, fmt=".2f", cbar_kws={"label": "fraction of row"})
plt.title("Our compartments (rows) vs published unsupervised labels (columns)"); plt.show()

# %% [markdown]
# Most compartments map clearly onto one published label: tumour to Tumor, muscle to Smooth Muscle,
# and so on. Where they disagree, it is usually because one of the analyses split or merged a mixed
# compartment (the published "Unknown" category, for example).
#
# ### 2.4 Spatial domains: clustering with neighbourhood information
#
# Expression clusters of single bins are noisy: a tumour bin with a few macrophage transcripts may
# land in a different cluster than its neighbours. For **tissue domains** (tumour, mucosa, submucosa,
# muscle, lymphoid aggregate), average each bin's PCA coordinates with its spatial neighbours before
# clustering. This is the idea behind spatially aware methods such as BANKSY, which Hasan *et al.* used,
# and CellCharter, which Ren *et al.* used. Here is a simple version:
#
# 1. connect each bin to all bins within 40 µm;
# 2. average the PCA embedding over that neighbourhood;
# 3. run Leiden on the smoothed embedding.
#
# The radius sets the scale of the domains. 40 µm is about 2–3 cell diameters. The Leiden resolution
# sets how many domains you get. The smoothed graph is very "clean", so a low resolution (0.05) already gives
# about 10 domains.

# %% tags=["adapt"]
# 🟡 NEEDS YOUR JUDGEMENT
#   DOMAIN_RADIUS_UM (smoothing scale) and resolution (number of domains) are choices: check that
#   the domains follow the tissue architecture you see on the H&E.
# ──────────────────────────────────────────────────────────────────────
DOMAIN_RADIUS_UM = 40
sq.gr.spatial_neighbors(adata8, coord_type="generic", radius=DOMAIN_RADIUS_UM / MPP, spatial_key="spatial",
                        key_added="r40")
W = adata8.obsp["r40_connectivities"].copy()
W.setdiag(1)
W = sp.diags(1 / np.asarray(W.sum(1)).ravel()) @ W            # row-normalised averaging matrix
adata8.obsm["X_pca_smooth"] = W @ adata8.obsm["X_pca"][:, :30]
print("mean neighbours per bin:", round(adata8.obsp["r40_connectivities"].getnnz(1).mean(), 1))

sc.pp.neighbors(adata8, use_rep="X_pca_smooth", n_neighbors=15, key_added="smooth", random_state=SEED)
sc.tl.leiden(adata8, resolution=0.05, flavor="igraph", n_iterations=2, neighbors_key="smooth",
             key_added="domain", random_state=SEED)
# name each domain after its dominant compartment; tiny domains (< 0.1% of bins) are lumped together
dom_comp = pd.crosstab(adata8.obs.domain, adata8.obs.compartment, normalize="index")
dom_size = adata8.obs.domain.value_counts()
adata8.obs["domain_label"] = adata8.obs.domain.map(
    lambda d: f"D{d}: {dom_comp.loc[d].idxmax()}" if dom_size[d] > 0.001 * adata8.n_obs else "small").astype("category")
print(adata8.obs.domain_label.value_counts())

fig, axes = plt.subplots(1, 2, figsize=(18, 7))
plot_spatial(adata8, "compartment", ax=axes[0], title="Bin clusters (no spatial information)")
plot_spatial(adata8, "domain_label", ax=axes[1], title=f"Spatial domains ({DOMAIN_RADIUS_UM} µm smoothing)")
plt.tight_layout(); plt.show()

# %% [markdown]
# The domains are smoother and follow the tissue architecture. Domains are useful for defining
# **structures** in Part 7: the tumour mass, normal mucosa, the muscle layer.
#
# ### 2.5 Mapping a gene signature onto the tissue
#
# Wang *et al.* located cell states found in their scRNA-seq data (e.g. tumour-associated neutrophils:
# *G0S2, FCGR3B, CSF3R, IL1B*) by plotting the summed signature on the Visium HD section. Ren *et al.*
# make the same point: with sparse bins, **multi-gene signatures are far more robust than single
# genes**. `sc.tl.score_genes` computes the average expression of a gene set minus a random background
# set.

# %% tags=["adapt"]
# 🟡 NEEDS YOUR JUDGEMENT
#   The gene signatures are examples for colon cancer. Put in signatures relevant to your question
#   (e.g. top marker genes of a cell state from your scRNA-seq data).
# ──────────────────────────────────────────────────────────────────────
signatures = {
    "Neutrophil (TAN)": ["G0S2", "FCGR3B", "CSF3R", "IL1B", "S100A8", "S100A9"],
    "SPP1+ macrophage": ["SPP1", "APOE", "APOC1", "CD68", "C1QC"],
    "Plasma cell": ["JCHAIN", "IGHA1", "MZB1", "IGKC"],
}
fig, axes = plt.subplots(1, 3, figsize=(21, 6.5))
for ax, (name, genes) in zip(axes, signatures.items()):
    sc.tl.score_genes(adata8, [g for g in genes if g in adata8.var_names], score_name=name, random_state=SEED)
    plot_spatial(adata8, name, ax=ax, cmap="Reds", title=f"{name} signature")
plt.tight_layout(); plt.show()

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
# ──────────────────────────────────────────────────────────────────────
adata8.write_h5ad(PROC / f"{SAMPLE}_8um_clustered.h5ad")

# %% [markdown]
# **For your own data (multiple samples):** with several Visium HD samples, concatenate them
# (`ad.concat(..., label="sample")`) before PCA. If clusters split by sample instead of by tissue
# compartment, integrate on the PCA with **Harmony** (`sc.external.pp.harmony_integrate(adata,
# "sample")`). Do this **only** when the samples are expected to share cell types. Never integrate away a
# biological condition you want to compare (e.g. tissue A vs tissue B); use *donor* or *slide* as the
# batch key.

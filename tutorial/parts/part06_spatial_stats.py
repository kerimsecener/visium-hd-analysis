# %% [markdown]
# ## Part 6 — Spatial statistics: who is next to whom?
#
# With labelled cells in space, the first questions are tissue-wide:
#
# * **Neighbourhood enrichment**: which cell types are neighbours more often than chance?
# * **Co-occurrence across distances**: how does that change from 10 µm to 200 µm?
# * **Spatially variable genes**: which genes have spatial structure (Moran's I)?
# * **Cellular niches**: which recurring local *mixtures* of cell types (microenvironments) exist,
#   and where are they?
#
# All of these use a **spatial graph** that connects each cell to its physical neighbours.
#
# ### 6.1 The spatial graph
#
# We connect cells whose centroids are within 20 µm, i.e. direct neighbours for most cell sizes. The
# alternative is Delaunay triangulation (`delaunay=True`), which connects cells across empty space
# (lumens). Distance-based graphs are safer in tissue with glands and vessels.

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
# ──────────────────────────────────────────────────────────────────────
if "cells" not in globals():
    cells = sc.read_h5ad(PROC / f"{SAMPLE}_cells_annotated.h5ad")
CT_PALETTE = dict(zip(cells.obs.celltype.cat.categories, cells.uns["celltype_colors"]))

cl = cells[cells.obs.celltype != "Unassigned"].copy()      # statistics on confidently annotated cells
cl.obs["celltype"] = cl.obs.celltype.cat.remove_unused_categories()
cl.uns["celltype_colors"] = [CT_PALETTE[c] for c in cl.obs.celltype.cat.categories]
sq.gr.spatial_neighbors(cl, coord_type="generic", radius=20 / MPP, spatial_key="spatial")
deg = cl.obsp["spatial_connectivities"].getnnz(1)
print(f"{cl.n_obs:,} cells | median neighbours within 20 µm: {np.median(deg):.0f}")

# %% [markdown]
# ### 6.2 Neighbourhood enrichment
#
# For every pair of cell types, count the graph edges between them and compare with random permutations
# of the labels. Positive z-scores mean the types sit next to each other more often than expected.
# Cell types that form tissues (tumour, muscle) show strong self-enrichment on the diagonal.

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
# ──────────────────────────────────────────────────────────────────────
t0 = time.time()
sq.gr.nhood_enrichment(cl, cluster_key="celltype", n_perms=200, seed=SEED, show_progress_bar=False)
print(f"done in {time.time() - t0:.0f}s")
z = pd.DataFrame(cl.uns["celltype_nhood_enrichment"]["zscore"], index=cl.obs.celltype.cat.categories,
                 columns=cl.obs.celltype.cat.categories)
z = z.fillna(0)          # pairs with no edges at all give NaN
g = sns.clustermap(z.clip(-50, 50), cmap="RdBu_r", center=0, figsize=(9, 9), cbar_kws={"label": "z-score"})
g.fig.suptitle("Neighbourhood enrichment (20 µm graph)", y=1.02); plt.show()

# %% [markdown]
# ### 6.3 Co-occurrence as a function of distance
#
# Co-occurrence is the probability of finding type B at distance *d* from type A, divided by the
# overall probability of B. Values > 1 mean B is enriched around A at that distance. We use a random
# 60k-cell subset, since the statistic is a ratio of frequencies and subsampling keeps it nearly the
# same. We look at what surrounds tumour cells.

# %% tags=["adapt"]
# 🟡 NEEDS YOUR JUDGEMENT
#   src = cats.index("Tumor"): choose the cell type you want to look around (must be one of
#   your cell type names).
# ──────────────────────────────────────────────────────────────────────
sub = cl[np.random.default_rng(SEED).choice(cl.n_obs, min(60_000, cl.n_obs), replace=False)].copy()
interval = np.array([5, 15, 25, 50, 75, 100, 150, 200, 300]) / MPP        # µm -> pixels
sq.gr.co_occurrence(sub, cluster_key="celltype", spatial_key="spatial", interval=interval, show_progress_bar=False)
occ = sub.uns["celltype_co_occurrence"]["occ"]
cats = list(sub.obs.celltype.cat.categories)
d_um = (interval[1:] + interval[:-1]) / 2 * MPP
fig, ax = plt.subplots(figsize=(8, 5))
src = cats.index("Tumor")
for j, c in enumerate(cats):
    ax.plot(d_um, occ[src, j, :], "-o", ms=3, label=c, color=CT_PALETTE[c])
ax.axhline(1, c="k", lw=0.5); ax.set_xlabel("distance from a tumour cell (µm)"); ax.set_ylabel("co-occurrence ratio")
ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8, frameon=False); plt.show()

# %% [markdown]
# ### 6.4 Spatially variable genes (Moran's I)
#
# Moran's I measures whether a gene's expression in a cell resembles that of its neighbours: +1 means
# clustered, 0 random, < 0 checkerboard. Ranking genes by Moran's I gives **spatially variable genes**
# without any labels. Markers of large structures come first; the interesting hits are often further
# down the list. We compute it on the cell graph for the 2,000 most-detected genes.

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
# ──────────────────────────────────────────────────────────────────────
cl.X = cl.layers["counts"].copy()
sc.pp.normalize_total(cl, target_sum=1e3); sc.pp.log1p(cl)
top_genes = cl.var_names[np.argsort(-np.asarray((cl.layers["counts"] > 0).sum(0)).ravel())[:2000]]
sq.gr.spatial_autocorr(cl, mode="moran", genes=list(top_genes), n_perms=None, n_jobs=8, show_progress_bar=False)
moran = cl.uns["moranI"].head(20)
display(moran[["I", "pval_norm_fdr_bh"]].round(3).T)
fig, axes = plt.subplots(1, 4, figsize=(24, 5.5))
for ax, gname in zip(axes, moran.index[:4]):
    plot_spatial(cl, gname, ax=ax, cmap="Reds", s=0.15, title=f"{gname} (I = {moran.loc[gname, 'I']:.2f})")
plt.tight_layout(); plt.show()

# %% [markdown]
# ### 6.5 Cellular niches (microenvironments)
#
# A **niche** (or "cellular neighbourhood", Schürch *et al.* 2020) is a recurring local mixture of cell
# types: "tumour cells with macrophages", "plasma cells in lamina propria", and so on. The recipe:
#
# 1. for each cell, compute the cell type composition of all cells within *r* µm (here 50 µm, the
#    radius Oliveira *et al.* used for the tumour periphery);
# 2. cluster these composition vectors (k-means);
# 3. map the niches back onto the tissue and describe them by their average composition.
#
# Niches answer questions like *"Is there a specific microenvironment (e.g. macrophages + T cells +
# fibroblasts) around a structure of interest?"* They are also the natural unit for comparing
# conditions: *"niche 5 is 3× more frequent in condition A than in condition B"*.

# %% tags=["adapt"]
# 🟡 NEEDS YOUR JUDGEMENT
#   NICHE_RADIUS_UM (scale of a microenvironment) and N_NICHES (how many) are choices: start with
#   50 µm and 8-12 niches and merge niches that look the same.
# ──────────────────────────────────────────────────────────────────────
from sklearn.cluster import MiniBatchKMeans

NICHE_RADIUS_UM = 50
N_NICHES = 10
cats = list(cl.obs.celltype.cat.categories)          # all cell types (the 6.3 subsample may miss rare ones)
tree_c = cKDTree(cl.obsm["spatial_um"])
nbrs = tree_c.query_ball_point(cl.obsm["spatial_um"], r=NICHE_RADIUS_UM, workers=-1)
codes = cl.obs.celltype.cat.codes.values
rows = np.repeat(np.arange(cl.n_obs), [len(n) for n in nbrs])
cols = codes[np.concatenate(nbrs)]
comp = sp.csr_matrix((np.ones_like(rows, dtype=float), (rows, cols)), shape=(cl.n_obs, len(cats))).toarray()
comp = comp / comp.sum(1, keepdims=True)
cl.obsm["nbh_composition"] = comp

km = MiniBatchKMeans(n_clusters=N_NICHES, random_state=SEED, n_init=10, batch_size=20000).fit(comp)
cl.obs["niche"] = pd.Categorical([f"N{i}" for i in km.labels_])
niche_comp = pd.DataFrame(km.cluster_centers_, columns=cats, index=[f"N{i}" for i in range(N_NICHES)])
# name each niche by its two most enriched cell types (relative to tissue average)
enr = niche_comp / comp.mean(0)
niche_names = {n: f"{n}: " + " + ".join(enr.loc[n].sort_values(ascending=False).index[:2]) for n in niche_comp.index}
cl.obs["niche_name"] = cl.obs.niche.map(niche_names).astype("category")

fig, axes = plt.subplots(1, 2, figsize=(22, 8), gridspec_kw={"width_ratios": [1, 1.2]})
sns.heatmap(niche_comp.rename(index=niche_names), cmap="Purples", ax=axes[0], cbar_kws={"label": "mean fraction"})
axes[0].set_title(f"Niche composition (cells within {NICHE_RADIUS_UM} µm)")
plot_spatial(cl, "niche_name", ax=axes[1], s=0.2, title="Cellular niches")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Choosing *r* and *k*.** The radius sets the scale: 20–30 µm captures direct contacts, 50–100 µm
# microenvironments. *k* is a resolution choice, like Leiden resolution. Start with 8–12 and merge
# niches that look the same. Check that the niches are not just "single cell type regions"; those are
# already captured by the cell types and spatial domains.

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
# ──────────────────────────────────────────────────────────────────────
cells.obs = cells.obs.join(cl.obs[["niche", "niche_name"]])
cells.write_h5ad(PROC / f"{SAMPLE}_cells_annotated.h5ad")

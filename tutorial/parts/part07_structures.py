# %% [markdown]
# ## Part 7 — Structure-centred analysis: distances, peripheries and per-structure profiles
#
# Many spatial questions have the same shape:
#
# > *There is a **structure** (a gland, a tumour, a vessel, a lymphoid follicle). Which cells are around
# > it? Does their gene expression change with distance to it? Do individual structures differ, and
# > does that relate to what surrounds them?*
#
# Oliveira *et al.* asked this about the **tumour**: cells within 50 µm of it (the "periphery"), and
# macrophages close to it (SPP1+) vs far from it (SELENOP+). Hasan *et al.* asked it about **lumens and
# bile ducts** in the liver ("adjacent" < 16 µm, "proximal" < 80 µm). In this CRC section we have two
# kinds of structure:
#
# * **tumour** cells, forming a large invasive mass;
# * **normal colonic crypts** (glands), each a small closed ring of epithelial cells (goblet cells,
#   enterocytes).
#
# This is the general setup "structures + cells that surround or invade them". The steps:
#
# 1. **define structures**: group the cells of a compartment into individual objects (each gland);
# 2. **distance** from every cell to the nearest structure;
# 3. **periphery and distance bands**: cell type composition as a function of distance;
# 4. **per-structure profiles**: pseudobulk each gland, cluster glands, and relate gland states to
#    their environment (e.g. distance to the tumour);
# 5. **near vs far**: how a cell type's expression changes with distance to a structure, and how to avoid
#    the main artefact (spill-over from the structure itself).
#
# ### 7.1 Defining structures
#
# A structure is a **connected group of cells of the structure's type**. We
# 1. take the cells of the relevant types (e.g. all normal epithelial cells);
# 2. remove isolated cells, which are often misclassified or are single cells shed into a lumen. This
#    is Oliveira *et al.*'s rule: they required ≥ 25 same-label bins within 50 µm. For segmented cells
#    we require ≥ 5 same-type cells within 30 µm;
# 3. link cells closer than `link_um` µm and take connected components; each component is one structure;
# 4. drop structures with fewer than `min_cells` cells.

# %% tags=["adapt"]
# 🟡 NEEDS YOUR JUDGEMENT
#   Defines the structures. EPI_TYPES = the cell types that BUILD your structure (here: normal
#   colon epithelium = 'glands'); the second call uses 'Tumor' as a second structure. Put in YOUR cell type
#   names. link_um / min_cells: tune until the structures match the H&E (next cell).
# ──────────────────────────────────────────────────────────────────────
from scipy.sparse.csgraph import connected_components

def find_structures(adata, mask, link_um=12, min_cells=15, density_r_um=30, density_min=5):
    """Label connected structures formed by the cells in `mask`.
    Returns an int array (structure id, -1 = not part of a structure)."""
    xy = adata.obsm["spatial_um"]
    idx = np.where(mask)[0]
    t = cKDTree(xy[idx])
    # 1) remove isolated cells: need >= density_min structure cells within density_r_um
    n_close = np.array([len(n) for n in t.query_ball_point(xy[idx], r=density_r_um, workers=-1)]) - 1
    idx = idx[n_close >= density_min]
    t = cKDTree(xy[idx])
    # 2) connect cells closer than link_um, take connected components
    pairs = t.query_pairs(r=link_um, output_type="ndarray")
    G = sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(idx), len(idx)))
    _, comp = connected_components(G, directed=False)
    sizes = np.bincount(comp)
    ok = sizes[comp] >= min_cells
    # 3) relabel structures 0..n-1, largest first
    order = {c: i for i, c in enumerate(np.argsort(-sizes))}
    labels = np.full(adata.n_obs, -1)
    labels[idx[ok]] = [order[c] for c in comp[ok]]
    return labels

EPI_TYPES = ["Goblet", "Enterocyte", "Epithelial other"]
cells.obs["gland_id"] = find_structures(cells, cells.obs.celltype.isin(EPI_TYPES).values, link_um=12, min_cells=15)
cells.obs["tumour_id"] = find_structures(cells, (cells.obs.celltype == "Tumor").values, link_um=15, min_cells=50)
n_gl = cells.obs.gland_id.max() + 1
print(f"glands: {n_gl} | tumour structures: {cells.obs.tumour_id.max() + 1}")
print("cells per gland (median, IQR):", cells.obs.query("gland_id >= 0").gland_id.value_counts().describe()[["50%", "25%", "75%"]].values)

# %% tags=["adapt"]
# 🟡 NEEDS YOUR JUDGEMENT
#   GLAND_ZOOM: choose a region of your tissue that contains several structures.
# ──────────────────────────────────────────────────────────────────────
cells.obs["structure"] = np.select([cells.obs.tumour_id >= 0, cells.obs.gland_id >= 0], ["tumour", "gland"], "other")
GLAND_ZOOM = (15000, 15700, 3900, 4600)     # µm: a region of normal mucosa with many crypts
im, ext = he_crop(GLAND_ZOOM)
gl_mask = cells.obs.gland_id >= 0
rand_col = np.random.default_rng(1).random((n_gl, 3)) * 0.7 + 0.2      # random colour per gland
fig, axes = plt.subplots(1, 3, figsize=(24, 7.5))
plot_spatial(cells, "structure", ax=axes[0], s=0.2, palette={"tumour": "#d62728", "gland": "#1f77b4", "other": "#e8e8e8"},
             title="Structures (whole section)")
axes[1].imshow(im, extent=ext); axes[1].set_title("H&E (zoom)")
z = cells[gl_mask].obsm["spatial_um"]
in_zoom = (z[:, 0] > GLAND_ZOOM[0]) & (z[:, 0] < GLAND_ZOOM[1]) & (z[:, 1] > GLAND_ZOOM[2]) & (z[:, 1] < GLAND_ZOOM[3])
plot_spatial(cells, None, ax=axes[2], crop_um=GLAND_ZOOM, s=6)
axes[2].scatter(z[in_zoom, 0], z[in_zoom, 1], s=6, marker="s", edgecolors="none",
                c=rand_col[cells.obs.gland_id.values[gl_mask][in_zoom]])
tz = cells.obs.tumour_id.values >= 0
zt = cells.obsm["spatial_um"][tz]
axes[2].scatter(zt[:, 0], zt[:, 1], s=6, marker="s", edgecolors="none", c="#d62728", alpha=0.5)
axes[2].set_title("individual glands (random colours), tumour in red")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Check this carefully on your own data.** Compare the structures with the H&E. If neighbouring
# glands merge into one structure, lower `link_um`. If glands break into pieces, raise it or lower
# `min_cells`. With 2 µm-derived cells, epithelial neighbours within a gland are ~6–12 µm apart.
#
# An alternative, often better for large structures with clear morphology, is to draw or segment
# structures on the **image**: annotate glands in QuPath or Loupe and import the polygons (GeoJSON),
# then test which cells fall inside with `geopandas`. Oliveira *et al.* drew gland masks in QuPath to
# measure transcript mislocalisation. For well-defined structures, image annotation by an expert is the
# gold standard, and the expression-based approach above makes a good automatic first pass.
#
# ### 7.2 Distance from every cell to the nearest structure
#
# Once structures are defined, the distance from any cell to the nearest structure cell is one KD-tree
# query. The distance is between **centroids**, so a cell touching the structure has a distance of
# ~5–15 µm, not 0. Cells *in* the structure have distance 0.

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
#   Computes the distance of every cell to the nearest structure (works for any structure defined above).
# ──────────────────────────────────────────────────────────────────────
def distance_to(adata, structure_mask):
    t = cKDTree(adata.obsm["spatial_um"][structure_mask])
    d, _ = t.query(adata.obsm["spatial_um"], k=1, workers=-1)
    d[structure_mask] = 0
    return d

cells.obs["d_tumour"] = distance_to(cells, cells.obs.tumour_id.values >= 0)
cells.obs["d_gland"] = distance_to(cells, cells.obs.gland_id.values >= 0)
cells.obs["log10_d_tumour"] = np.log10(cells.obs.d_tumour + 1)
fig, axes = plt.subplots(1, 2, figsize=(17, 7))
plot_spatial(cells, "log10_d_tumour", ax=axes[0], cmap="viridis_r", s=0.2, title="log10(distance to tumour + 1) [µm]")
cells.obs["tumour_zone"] = pd.cut(cells.obs.d_tumour, [-1, 0, 50, 1e9], labels=["tumour", "periphery (≤50 µm)", "rest"])
plot_spatial(cells, "tumour_zone", ax=axes[1], s=0.2, title="Tumour periphery (Oliveira et al. definition)",
             palette={"tumour": "#d62728", "periphery (≤50 µm)": "#1f77b4", "rest": "#e0e0e0"})
plt.tight_layout(); plt.show()

# %% [markdown]
# **Check against the published periphery.** Oliveira *et al.* published a "Tumor / 50 micron / Tissue"
# label for each 8 µm bin. Our cell-based zones should largely agree with them.

# %% tags=["crc"]
# 🔴 CRC-SPECIFIC (this example dataset only)
#   Compares with the published tumour periphery of the CRC paper. Skip for your own data.
# ──────────────────────────────────────────────────────────────────────
pub_periph = pd.read_parquet(RAW / "metadata/P2CRC_Metadata.parquet").set_index("barcode").Periphery
cells.obs["pub_periphery"] = pub_periph.reindex(cells.obs.bin8).values
pd.crosstab(cells.obs.tumour_zone, cells.obs.pub_periphery.fillna("not in tissue/QC"), normalize="index").round(2)

# %% [markdown]
# ### 7.3 Cell type composition as a function of distance
#
# The "periphery vs rest" split is a special case of a more informative plot: **composition in distance
# bands**. We show the enrichment (fraction of type X in the band ÷ fraction of X in the whole
# non-structure tissue). Enrichment > 1 means X is concentrated at that distance.

# %% tags=["adapt"]
# 🟡 NEEDS YOUR JUDGEMENT
#   types_env removes the structure's own cell types from the composition ('Tumor', EPI_TYPES):
#   replace with your names. The distance bands can be changed.
# ──────────────────────────────────────────────────────────────────────
bands = [0, 15, 30, 50, 100, 200, 500, np.inf]
band_labels = ["0–15", "15–30", "30–50", "50–100", "100–200", "200–500", ">500"]

def composition_by_distance(adata, dist_col, exclude_mask, types):
    obs = adata.obs[~exclude_mask & (adata.obs.celltype != "Unassigned")]
    obs = obs[obs.celltype.isin(types)]
    band = pd.cut(obs[dist_col], bands, labels=band_labels, right=True, include_lowest=True)
    frac = pd.crosstab(band, obs.celltype.astype(str), normalize="index")
    overall = obs.celltype.astype(str).value_counts(normalize=True)
    return frac, frac / overall[frac.columns], band.value_counts().reindex(band_labels)

types_env = [c for c in cells.obs.celltype.cat.categories if c not in ("Unassigned", "Tumor")]
frac_t, enr_t, n_t = composition_by_distance(cells, "d_tumour", cells.obs.tumour_id.values >= 0, types_env)
types_env_g = [c for c in types_env if c not in EPI_TYPES]
frac_g, enr_g, n_g = composition_by_distance(cells, "d_gland", cells.obs.gland_id.values >= 0, types_env_g)

fig, axes = plt.subplots(1, 2, figsize=(20, 6.5))
for ax, enr, n, title in [(axes[0], enr_t, n_t, "around the tumour"), (axes[1], enr_g, n_g, "around normal glands")]:
    sns.heatmap(np.log2(enr.T + 1e-3).clip(-3, 3), cmap="RdBu_r", center=0, ax=ax, annot=enr.T.round(1), fmt="",
                cbar_kws={"label": "log2 enrichment"}, annot_kws={"fontsize": 7})
    ax.set_xticklabels([f"{b}\n(n={n[b]:,})" for b in band_labels], fontsize=8)
    ax.set_xlabel("distance band (µm)"); ax.set_title(f"Cell type enrichment {title}")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Reading the heatmap.** Each column is a distance band, each row a cell type. Read along a row to
# see how a cell type's density changes with distance. This is the quantitative answer to questions such
# as *"are macrophages enriched around glands, and does this depend on whether another cell type is
# present?"*
# To answer the second half, compute these profiles separately for structures with and without the
# second cell type nearby (see 7.4).
#
# Important caveats:
# * **centroid distance < ~15 µm** is affected by segmentation errors and transcript spill-over
#   (Part 1.7). Interpret the first band with care.
# * **Check suspicious enrichments against the annotation.** Here "NK" cells look strongly enriched
#   directly next to the tumour (0–15 µm). The dotplot in Part 5.5 shows that cells called "NK"
#   barely express NK markers and do express tumour markers. They are mostly low-UMI, mixed cells at
#   the tumour edge, so this enrichment is an annotation artefact, not biology. Rare, small immune
#   types are where annotation is least reliable (Part 5), so treat their spatial patterns with the
#   most suspicion.
#
# ### 7.4 Per-structure profiles: do individual glands differ?
#
# Now treat **each gland as an observation**. For each gland we compute:
# * its **pseudobulk expression**, the summed counts of all its cells. This is far more robust than
#   single sparse cells;
# * its **environment**: distance to the tumour, and the number of macrophages and other immune cells
#   in a 50 µm ring around it.
#
# Then we can ask whether glands form subgroups (clusters of glands), and whether gland state is
# associated with the environment, e.g. glands from two tissue types or conditions, or glands near vs
# far from an invading cell type.

# %% tags=["adapt"]
# 🟡 NEEDS YOUR JUDGEMENT
#   The list of immune cell type names in `ring_immune_frac` must match your cell type names.
#   Everything else (per-structure pseudobulk, ring composition) is generic.
# ──────────────────────────────────────────────────────────────────────
gl = cells[cells.obs.gland_id >= 0]
G = sp.csr_matrix((np.ones(gl.n_obs), (gl.obs.gland_id.values, np.arange(gl.n_obs))), shape=(n_gl, gl.n_obs))
glands = ad.AnnData(G @ gl.layers["counts"], var=cells.var[[]].copy())
glands.obs_names = [f"gland_{i}" for i in range(n_gl)]
glands.obs["n_cells"] = np.bincount(gl.obs.gland_id.values, minlength=n_gl)
glands.obsm["spatial_um"] = (G @ gl.obsm["spatial_um"]) / glands.obs.n_cells.values[:, None]
glands.obs["d_tumour"] = gl.obs.groupby("gland_id").d_tumour.min().values
glands.obs["frac_goblet"] = gl.obs.groupby("gland_id").celltype.apply(lambda s: (s == "Goblet").mean()).values

# environment: cells within 50 µm of any cell of the gland (but not in the gland)
tree_all = cKDTree(cells.obsm["spatial_um"])
ring_counts = []
for gid, idx in gl.obs.groupby("gland_id").indices.items():
    near = np.unique(np.concatenate(tree_all.query_ball_point(gl.obsm["spatial_um"][idx], r=50)))
    ct = cells.obs.celltype.values[near][cells.obs.gland_id.values[near] != gid]
    ring_counts.append(pd.Series(ct).value_counts())
ring = pd.DataFrame(ring_counts).fillna(0).set_axis(glands.obs_names)
glands.obs["ring_macrophage_frac"] = (ring.get("Macrophage", 0) / ring.sum(1)).values
glands.obs["ring_immune_frac"] = (ring[[c for c in ring.columns if c in
                                        ("Macrophage", "CD4 T", "CD8 T", "T other", "NK", "B cell", "Plasma",
                                         "Neutrophil", "Dendritic cell", "Mast")]].sum(1) / ring.sum(1)).values
glands = glands[glands.obs.n_cells >= 20].copy()          # very small structures give noisy pseudobulks
print(glands)
glands.obs[["n_cells", "d_tumour", "frac_goblet", "ring_macrophage_frac", "ring_immune_frac"]].describe().round(2)

# %% [markdown]
# **Clustering glands.** Normalise the gland pseudobulks like bulk RNA-seq (CPM + log), select variable
# genes, run PCA and cluster. The number of glands is small (hundreds), so we use few PCs and a low
# resolution.

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
#   Few structures? Lower n_top_genes / n_comps / resolution.
# ──────────────────────────────────────────────────────────────────────
glands.layers["counts"] = glands.X.copy()
sc.pp.normalize_total(glands, target_sum=1e6); sc.pp.log1p(glands)
sc.pp.filter_genes(glands, min_cells=int(0.1 * glands.n_obs))
sc.pp.highly_variable_genes(glands, n_top_genes=1500, flavor="seurat")
sc.pp.pca(glands, n_comps=20, mask_var="highly_variable", random_state=SEED)
sc.pp.neighbors(glands, n_neighbors=10, n_pcs=10, random_state=SEED)
sc.tl.leiden(glands, resolution=0.5, flavor="igraph", n_iterations=2, key_added="gland_cluster", random_state=SEED)
sc.tl.umap(glands, random_state=SEED)
glands.obs["log10_d_tumour"] = np.log10(glands.obs.d_tumour + 1)
print(glands.obs.gland_cluster.value_counts().to_dict())

fig, axes = plt.subplots(1, 3, figsize=(21, 6))
sc.pl.umap(glands, color="gland_cluster", ax=axes[0], show=False, s=60, title="gland clusters")
sc.pl.umap(glands, color="log10_d_tumour", ax=axes[1], show=False, s=60, cmap="viridis_r", title="log10 distance to tumour")
plot_spatial(cells, None, ax=axes[2], s=0.05)
for c, col in zip(glands.obs.gland_cluster.cat.categories, sc.pl.palettes.default_20):
    m = glands.obs.gland_cluster == c
    axes[2].scatter(*glands.obsm["spatial_um"][m].T, s=12, c=col, label=f"gland cluster {c}")
axes[2].legend(fontsize=8, frameon=False, bbox_to_anchor=(1.01, 1), loc="upper left"); axes[2].set_title("glands in the tissue")
plt.tight_layout(); plt.show()

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
# ──────────────────────────────────────────────────────────────────────
sc.tl.rank_genes_groups(glands, "gland_cluster", method="wilcoxon")
sc.pl.rank_genes_groups_dotplot(glands, n_genes=6, standard_scale="var")
fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
for ax, col in zip(axes, ["log10_d_tumour", "ring_macrophage_frac", "frac_goblet"]):
    sns.boxplot(data=glands.obs, x="gland_cluster", y=col, ax=ax, color="lightgrey", fliersize=0)
    sns.stripplot(data=glands.obs, x="gland_cluster", y=col, ax=ax, s=2.5, color="k")
plt.tight_layout(); plt.show()

# %% [markdown]
# This is the per-structure analysis for questions like *"are there subclusters of glands, and is
# one of them more frequent in tissue A, or associated with invasion?"* For two tissue types, compare
# the **proportion of each gland cluster per donor** between conditions (e.g. a paired test across the
# donor-matched samples). Do **not** test with glands as independent replicates: glands from one donor
# are not independent.
#
# **Genes in glands that change with distance to the tumour.** Instead of clusters, use a continuous
# association. Here we use a Spearman correlation across glands between each gene's pseudobulk
# expression and log distance. This is a single-sample example. With several donors, fit a mixed model
# or do this within donors and combine.

# %% tags=["adapt"]
# 🟡 NEEDS YOUR JUDGEMENT
#   Correlates structure expression with distance to the tumour. Replace glands.obs.log10_d_tumour
#   with the environment variable that matters to you (e.g. distance to the nearest cell of type X).
# ──────────────────────────────────────────────────────────────────────
from scipy.stats import spearmanr
expr = glands[:, glands.var.highly_variable].X
expr = expr.toarray() if sp.issparse(expr) else expr
rho = np.array([spearmanr(expr[:, j], glands.obs.log10_d_tumour).statistic for j in range(expr.shape[1])])
cor = pd.Series(rho, index=glands.var_names[glands.var.highly_variable]).dropna().sort_values()
fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
cor.head(12).plot.barh(ax=axes[0], color="#d62728", title="higher in glands CLOSE to tumour")
cor.tail(12).plot.barh(ax=axes[1], color="#1f77b4", title="higher in glands FAR from tumour")
gtop = cor.index[0]
axes[2].scatter(glands.obs.d_tumour, glands[:, gtop].X.toarray().ravel() if sp.issparse(glands.X) else glands[:, gtop].X.ravel(), s=8)
axes[2].set_xscale("symlog", linthresh=10); axes[2].set_xlabel("gland distance to tumour (µm)"); axes[2].set_ylabel(f"{gtop} (log CPM)")
plt.tight_layout(); plt.show()

# %% [markdown]
# Look critically at the genes "higher in glands close to the tumour". Several (*CEACAM6*, *LCN2*,
# *PI3*) are **tumour markers**. Glands that touch the tumour may pick up tumour transcripts (spill-over),
# or the "glands" near the tumour may partly be tumour cells that the annotation called epithelial.
# There may also be a genuine "field effect" on the normal mucosa next to the tumour (e.g. *DUOX2* and
# *DUOXA2*, an inflammatory/oxidative programme). Telling these apart needs the checks in 7.5. The same
# applies to any structure next to another cell population.
#
# ### 7.5 Near vs far: does a cell type change with distance to a structure?
#
# Oliveira *et al.*'s main finding was that macrophages **within 50 µm of the tumour** are mostly
# **SPP1+**, while macrophages far from it are **SELENOP+ / FOLR2+**. We reproduce this with our
# segmented cells and distances. It is the same analysis as *"cell type X close to a structure vs far
# from it"*.

# %% tags=["adapt"]
# 🟡 NEEDS YOUR JUDGEMENT
#   'Macrophage' is the cell type compared near vs far from the tumour, and genes_show are genes
#   to plot. Replace both with your cell type of interest and your genes.
# ──────────────────────────────────────────────────────────────────────
mac = cells[cells.obs.celltype == "Macrophage"].copy()
mac.X = mac.layers["counts"].copy()
sc.pp.normalize_total(mac, target_sum=1e3); sc.pp.log1p(mac)
mac.obs["group"] = pd.cut(mac.obs.d_tumour, [-1, 50, 200, np.inf], labels=["near (≤50 µm)", "mid", "far (>200 µm)"])
print(mac.obs.group.value_counts())

# expression as a function of distance (binned means ± 95% CI)
genes_show = ["SPP1", "APOE", "SELENOP", "FOLR2", "C1QC", "CEACAM6"]
dbins = [0, 15, 30, 50, 100, 200, 400, 800, np.inf]
mac.obs["dbin"] = pd.cut(mac.obs.d_tumour, dbins, include_lowest=True)
fig, axes = plt.subplots(1, len(genes_show), figsize=(4 * len(genes_show), 3.5), sharex=True)
for ax, gname in zip(axes, genes_show):
    v = pd.Series(mac[:, gname].X.toarray().ravel(), index=mac.obs_names)
    stats = v.groupby(mac.obs.dbin, observed=True).agg(["mean", "sem"])
    x = np.arange(len(stats))
    ax.errorbar(x, stats["mean"], yerr=1.96 * stats["sem"], fmt="o-")
    ax.set_xticks(x); ax.set_xticklabels([f"{int(i.left)}" for i in stats.index], rotation=45)
    ax.set_title(gname); ax.set_xlabel("distance to tumour (µm, bin start)")
axes[0].set_ylabel("mean log-norm. expression\nin macrophages")
plt.tight_layout(); plt.show()

# %% [markdown]
# *SPP1* and *APOE* are highest in macrophages within ~15–100 µm of the tumour and fall off far
# from it. *SELENOP* and *FOLR2* are higher in distant macrophages. This reproduces the published
# SPP1+ (tumour-adjacent) vs SELENOP+/FOLR2+ (distant) macrophage result with an independent pipeline.
#
# But look at **CEACAM6**, a *tumour* marker. It is also "higher in macrophages near the tumour". This
# is **spill-over**, not biology: a segmented macrophage touching tumour cells picks up some of their
# transcripts, through imperfect segmentation, 2 µm squares shared between cells, and a few µm of
# diffusion. **This artefact will affect any near-vs-far comparison.** For any cell type next to
# a gland, expect gland genes to appear "up" in the cells touching the gland.
#
# **How to protect yourself against spill-over:**
# 1. Run the near-vs-far test, then **flag genes that are much more highly expressed in the
#    neighbouring structure's cell type than in the cell type being tested**, using the scRNA-seq
#    reference where there is no spatial mixing.
# 2. Prefer genes that change *gradually* with distance over genes that change only in the first band.
# 3. Validate key hits with an orthogonal method (protein from the Visium HD Gene + Protein assay,
#    immunofluorescence, RNAscope).

# %% tags=["adapt"]
# 🟡 NEEDS YOUR JUDGEMENT
#   'Macrophage' again: use the same cell type as in the previous cell. The spill-over flag works
#   for any cell type.
# ──────────────────────────────────────────────────────────────────────
near_far = mac[mac.obs.group != "mid"].copy()
near_far.obs["group"] = near_far.obs.group.cat.remove_unused_categories()
sc.tl.rank_genes_groups(near_far, "group", groups=["near (≤50 µm)"], reference="far (>200 µm)", method="wilcoxon", pts=True)
de = sc.get.rank_genes_groups_df(near_far, "near (≤50 µm)")
de = de[(de.pvals_adj < 0.01) & (de.pct_nz_group > 0.05)]

# spill-over flag from the reference: is the gene much more highly expressed in some OTHER cell type
# (tumour, fibroblast, ...) than in macrophages themselves?
refn = ref[:, ref.var_names.intersection(cells.var_names)].copy()
sc.pp.normalize_total(refn, target_sum=1e4); sc.pp.log1p(refn)
ref_mean = pd.DataFrame({c: np.asarray(refn[refn.obs.celltype == c].X.mean(0)).ravel()
                         for c in refn.obs.celltype.cat.categories}, index=refn.var_names)
others = ref_mean.drop(columns="Macrophage")
de["ref_macrophage"] = ref_mean.Macrophage.reindex(de.names).values
de["ref_max_other"] = others.max(1).reindex(de.names).values
de["ref_top_other"] = others.idxmax(1).reindex(de.names).values
de["possible_spillover"] = (de.ref_max_other > 2 * de.ref_macrophage) & (de.logfoldchanges > 0)
up = de[de.logfoldchanges > 0].head(25)
down = de[de.logfoldchanges < 0].sort_values("logfoldchanges").head(15)
cols = ["names", "logfoldchanges", "pvals_adj", "ref_macrophage", "ref_max_other", "ref_top_other", "possible_spillover"]
display(up[cols].round(3))
display(down[cols[:-1]].round(3))
del refn

# %% [markdown]
# The `possible_spillover` column separates **genuine macrophage programmes** (genes the reference
# shows are expressed by macrophages themselves, e.g. *SPP1*, *MMP9*, *MMP12*, cathepsins) from
# **neighbours' transcripts contaminating macrophages**. `ref_top_other` names the likely source, e.g.
# tumour (*CEACAM6*) or fibroblasts (*COL1A1*).
#
# **A note on statistics.** The p-values above come from a cell-level Wilcoxon test. They are
# **hugely overconfident**, because cells from one tissue section are not independent replicates. Use
# cell-level tests for *ranking* and *exploring* genes. For *claims* such as "cells near glands
# upregulate gene X", aggregate cells per **donor × group** (pseudobulk) and test across donors
# (Part 9).

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
# ──────────────────────────────────────────────────────────────────────
cells.write_h5ad(PROC / f"{SAMPLE}_cells_annotated.h5ad")
glands.write_h5ad(PROC / f"{SAMPLE}_glands_pseudobulk.h5ad")

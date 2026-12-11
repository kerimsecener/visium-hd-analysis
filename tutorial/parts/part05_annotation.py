# %% [markdown]
# ## Part 5 — Cell type annotation
#
# We annotate the segmented cells from Part 3 in two independent ways and then check them against the
# published labels:
#
# 1. **Reference-based classification (CellTypist).** Train a logistic-regression model on the
#    scRNA-seq reference and predict on the spatial cells. Ren *et al.* and TENGU used CellTypist.
# 2. **Marker-score classification.** Score each cell for the top marker genes of each reference
#    cell type and take the best. ENACT found that score-based annotation ("Sargent") was the most
#    accurate on sparse Visium HD cells.
# 3. **Validation** against the published RCTD deconvolution of the same tissue (Oliveira *et al.*).
#
# **About RCTD.** The papers above used RCTD (R package `spacexr`) on 8 µm bins. RCTD models each bin
# as a mixture of up to two cell types (doublet mode) and returns `singlet`, `doublet_certain`,
# `doublet_uncertain` or `reject` per bin. It is excellent but R-only and slow on hundreds of thousands
# of bins. With *segmented cells* the single-label tools below work well, because most cells hold one
# cell type. To stay in Python on 8 µm bins, look at `cell2location` (probabilistic deconvolution,
# GPU) or `TACCO`.
#
# ### 5.1 Matching sequencing depth between reference and query
#
# Spatial cells have a median of a few hundred UMIs, and many have under 100. Chromium Flex cells have
# thousands. A classifier trained on deep profiles learns that marker genes are almost always detected,
# and on sparse data those markers are usually missing. A simple fix that greatly improves transfer:
# **downsample each reference cell to a depth drawn at random from the query's UMI distribution**, so the
# model sees reference cells exactly as sparse as the spatial cells. We also balance the training set (at
# most 1,500 cells per type), so rare types are not ignored.
#
# We train CellTypist's standard (L2-regularised) **logistic regression**. Its fast SGD mode gives
# similar labels, but its probabilities are almost always exactly 0 or 1, which makes them useless as a
# confidence score.

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
#   Needs `ref` with raw counts and ref.obs['celltype'] (Part 4) and `cells` (Part 3).
# ──────────────────────────────────────────────────────────────────────
import celltypist

CT_MODEL = PROC / "celltypist_flex_depthmatched.pkl"
shared = ref.var_names.intersection(cells.var_names)
print(f"shared genes: {len(shared)} | query UMIs per cell (median): {np.median(cells.obs.total_counts):.0f}")

train = (ref.obs.groupby("celltype", observed=True)
         .apply(lambda d: d.sample(min(len(d), 1500), random_state=SEED)).index.get_level_values(-1))
ref_train = ref[train, shared].copy()
ref_train.X = ref_train.X.astype(np.float32)
# depth matching: each reference cell gets a target depth sampled from the spatial cells' UMI counts
rng = np.random.default_rng(SEED)
ref_depth = np.asarray(ref_train.X.sum(1)).ravel()
target = np.minimum(rng.choice(cells.obs.total_counts.values, ref_train.n_obs), ref_depth).astype(int)
sc.pp.downsample_counts(ref_train, counts_per_cell=target, random_state=SEED)
sc.pp.normalize_total(ref_train, target_sum=1e4); sc.pp.log1p(ref_train)
print(ref_train.obs.celltype.value_counts().to_frame("training cells").T)

if CT_MODEL.exists():
    ct_model = celltypist.models.Model.load(str(CT_MODEL))
else:
    t0 = time.time()
    ct_model = celltypist.train(ref_train, labels="celltype", use_SGD=False, feature_selection=False,
                                max_iter=300, n_jobs=16, check_expression=False)
    ct_model.write(str(CT_MODEL))
    print(f"trained in {(time.time() - t0) / 60:.1f} min")

# %% [markdown]
# ### 5.2 Predict on the segmented cells
#
# CellTypist expects log1p-normalised data (counts per 10k). Its **probability** for the winning class
# is a useful confidence score. We call cells with a maximum probability below 0.5 "Unassigned": these
# are typically cells with very few UMIs, or cells whose segmentation merged two neighbours.

# %% tags=["adapt"]
# 🟡 NEEDS YOUR JUDGEMENT
#   Cells with CellTypist probability < 0.5 are called 'Unassigned'. Raise the cut-off for a stricter,
#   lower it for a more complete annotation.
# ──────────────────────────────────────────────────────────────────────
q = cells[:, shared].copy()
q.X = q.layers["counts"].astype(np.float32)
sc.pp.normalize_total(q, target_sum=1e4); sc.pp.log1p(q)
pred = celltypist.annotate(q, model=ct_model, majority_voting=False)
cells.obs["ct_celltypist"] = pred.predicted_labels.predicted_labels.values
cells.obs["ct_prob"] = pred.probability_matrix.max(axis=1).values
cells.obs["celltype"] = np.where(cells.obs.ct_prob >= 0.5, cells.obs.ct_celltypist, "Unassigned")
cells.obs["celltype"] = cells.obs.celltype.astype("category")

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
axes[0].hist(cells.obs.ct_prob, bins=50); axes[0].set_xlabel("CellTypist max probability"); axes[0].axvline(0.5, c="r", ls="--")
conf = cells.obs.groupby(pd.cut(cells.obs.total_counts, [0, 50, 100, 200, 400, 1e6]), observed=True).ct_prob.median()
conf.plot.bar(ax=axes[1]); axes[1].set_ylabel("median confidence"); axes[1].set_xlabel("UMIs per cell")
plt.tight_layout(); plt.show()
cells.obs.celltype.value_counts().to_frame("cells").T

# %% [markdown]
# Confidence rises with UMIs per cell: cells with fewer than ~100 UMIs are often too sparse to classify
# with confidence. That is not a failure of the method. It is the information limit of the data.
#
# ### 5.3 Second opinion: marker-gene scoring
#
# We take the top 15 marker genes per reference cell type (Wilcoxon on the reference, restricted to
# genes on the Visium HD panel and specific to that type). We score every spatial cell for each set and
# assign the type with the highest z-scored score. No model is trained. This is transparent, and you can
# replace the marker lists with your own curated ones when no reference exists.

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
# ──────────────────────────────────────────────────────────────────────
ref_mk = ref[train, shared].copy()
sc.pp.normalize_total(ref_mk, target_sum=1e4); sc.pp.log1p(ref_mk)
sc.tl.rank_genes_groups(ref_mk, "celltype", method="wilcoxon", pts=True)
rg = sc.get.rank_genes_groups_df(ref_mk, None)
rg = rg[(rg.logfoldchanges > 1.5) & (rg.pvals_adj < 1e-10) & (rg.pct_nz_group > 0.3)]
rg["specificity"] = rg.pct_nz_group - rg.pct_nz_reference
markers = {g: d.sort_values("specificity", ascending=False).names.head(15).tolist()
           for g, d in rg.groupby("group", observed=True)}
print({k: v[:6] for k, v in markers.items()})

qn = cells.copy(); qn.X = qn.layers["counts"].copy()
sc.pp.normalize_total(qn, target_sum=1e4); sc.pp.log1p(qn)
for ctype, genes in markers.items():
    sc.tl.score_genes(qn, genes, score_name=f"mk_{ctype}", random_state=SEED)
S = qn.obs[[f"mk_{c}" for c in markers]]
S = (S - S.mean()) / S.std()
cells.obs["ct_markers"] = S.idxmax(axis=1).str.replace("mk_", "").values
agree = (cells.obs.ct_markers == cells.obs.ct_celltypist)
print(f"CellTypist vs marker scoring agreement: {agree.mean():.1%} of all cells, "
      f"{agree[cells.obs.ct_prob >= 0.5].mean():.1%} of confident cells")

ct = pd.crosstab(cells.obs.ct_celltypist, cells.obs.ct_markers, normalize="index")
plt.figure(figsize=(11, 8)); sns.heatmap(ct, cmap="Blues", vmax=1)
plt.title("CellTypist (rows) vs marker scoring (columns), row-normalised"); plt.show()

# %% [markdown]
# Where the two methods agree on the major lineages, we can trust those. Disagreements usually involve
# closely related types (CD4 vs CD8 T, plasma vs B cell, fibroblast vs smooth muscle), which spatial
# data separates poorly (Ren *et al.*). They also show up for low-UMI cells.
#
# ### 5.4 Validation against the published RCTD labels
#
# Each segmented cell falls inside one 8 µm bin, and Oliveira *et al.* published an RCTD label for
# every bin. We compare our cell labels to the RCTD **singlet** bins, where RCTD is confident that the
# bin holds one cell type. We first translate their Level 2 names into our curated categories.

# %% tags=["crc"]
# 🔴 CRC-SPECIFIC (this example dataset only)
#   Validation against the CRC paper's published labels. Skip for your own data.
# ──────────────────────────────────────────────────────────────────────
pub = pd.read_parquet(RAW / "metadata/P2CRC_Metadata.parquet").set_index("barcode")
l2_to_ct = ref.obs.groupby("Level2", observed=True).celltype.agg(lambda s: s.value_counts().index[0])
pos8 = pd.read_parquet(BINNED / "square_008um/spatial/tissue_positions.parquet").set_index("barcode")
tree8 = cKDTree(pos8[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy())
_, nn = tree8.query(cells.obsm["spatial"], k=1)
cells.obs["bin8"] = pos8.index[nn]
cells.obs["rctd_class"] = pub.DeconvolutionClass.reindex(cells.obs.bin8).values
cells.obs["rctd_label"] = pub.DeconvolutionLabel1.reindex(cells.obs.bin8).map(l2_to_ct).values

v = cells.obs[(cells.obs.rctd_class == "singlet") & (cells.obs.celltype != "Unassigned")]
acc = (v.celltype.astype(str) == v.rctd_label.astype(str)).mean()
print(f"cells in RCTD-singlet bins: {len(v):,} | agreement with RCTD: {acc:.1%}")
cm = pd.crosstab(v.rctd_label, v.celltype, normalize="index")
plt.figure(figsize=(11, 8)); sns.heatmap(cm, cmap="Blues", vmax=1)
plt.title("Published RCTD label of the bin (rows) vs our cell label (columns)"); plt.show()

per_type = v.groupby("rctd_label").apply(lambda d: (d.celltype.astype(str) == d.name).mean()).rename("recall")
per_type.to_frame().join(v.rctd_label.value_counts().rename("n")).sort_values("n", ascending=False).round(2).T

# %% [markdown]
# **How to read this.** Perfect agreement is not expected. RCTD labels 8 µm bins, while we label
# segmented cells, and a cell near a bin edge can sit in a bin dominated by its neighbour. Agreement on
# the abundant lineages (tumour, fibroblast, smooth muscle, plasma, goblet) should be high. For small
# immune cells it is lower, partly because RCTD itself mislabels them at 8 µm, as Oliveira *et al.*
# showed for T cells. If the cell labels look biologically coherent in space (next section) and in
# marker dotplots, the segmentation-based labels can be **more** accurate than the bin labels for
# exactly those cells.
#
# ### 5.5 Look at the result

# %% tags=["adapt"]
# 🟡 NEEDS YOUR JUDGEMENT
#   ZOOM: a region of your own tissue (set in Part 2).
# ──────────────────────────────────────────────────────────────────────
ct_order = cells.obs.celltype.value_counts().index.tolist()
CT_PALETTE = dict(zip([c for c in ct_order if c != "Unassigned"], sc.pl.palettes.default_20))
CT_PALETTE["Unassigned"] = "#dddddd"
cells.obs["celltype"] = cells.obs.celltype.cat.reorder_categories([c for c in CT_PALETTE if c in ct_order])
cells.uns["celltype_colors"] = [CT_PALETTE[c] for c in cells.obs.celltype.cat.categories]

fig, ax = plt.subplots(figsize=(11, 10))
plot_spatial(cells, "celltype", ax=ax, title="Segmented cells coloured by cell type", s=0.3)
plt.show()

im, ext = he_crop(ZOOM)
fig, axes = plt.subplots(1, 2, figsize=(18, 8))
axes[0].imshow(im, extent=ext); axes[0].set_title("H&E")
plot_spatial(cells, "celltype", ax=axes[1], crop_um=ZOOM, s=6, title="cell types (zoom)")
plt.tight_layout(); plt.show()

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
# ──────────────────────────────────────────────────────────────────────
# do the predicted cell types express the reference markers? (top 3 markers per type)
dot_markers = {k: v[:3] for k, v in markers.items()}
qn.obs["celltype"] = cells.obs.celltype
sc.pl.dotplot(qn[qn.obs.celltype != "Unassigned"], dot_markers, groupby="celltype", standard_scale="var")

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
# ──────────────────────────────────────────────────────────────────────
cells.write_h5ad(PROC / f"{SAMPLE}_cells_annotated.h5ad")
del qn, q, ref_mk, ref_train

# %% [markdown]
# **For your own data.**
# * Train CellTypist on **your own scRNA-seq dataset**, at the label granularity you need. Keep the
#   depth matching and class balancing.
# * Always run a marker-based check next to it. Where both agree, you can be confident; where they
#   disagree, look at the cells in space and on the H&E.
# * Large cells with distinctive programmes (epithelium, many tumour or stromal types) usually annotate
#   well. Small immune cells (NK, T-cell subsets, some myeloid cells) are more likely to be confused,
#   exactly as T cells are here.

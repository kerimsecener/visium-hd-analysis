# %% [markdown]
# ## Part 8 — Cell–cell communication (ligand–receptor analysis)
#
# Ligand–receptor (LR) tools score pairs such as *SPP1 → CD44*: a ligand expressed by a "sender" cell
# type and its receptor expressed by a "receiver" type. On single-cell data they have a well-known
# weakness: two cell types can express an LR pair while never being near each other. **Spatial data fixes
# that.** We restrict the analysis to cells that *are* neighbours, or score co-expression locally.
#
# We use **LIANA**, which runs several LR methods (CellPhoneDB, CellChat-like, NATMI, Connectome, …) and
# combines their rankings into a consensus. Oliveira *et al.* used LIANA on bins in the 50 µm tumour
# periphery and found **SPP1 (macrophages) → CD44 (tumour/T cells)** as a top interaction.
#
# Two complementary strategies:
# 1. **Interface LR analysis**: LIANA's `rank_aggregate` on cells in a defined interface (e.g. ≤ 50 µm
#    from the tumour, or glands plus their 50 µm ring). It asks: *among cells that are close to each
#    other, which LR pairs are specific to which sender → receiver pairs?*
# 2. **Local bivariate scores**: for a given LR pair, compute at each location how strongly ligand
#    (in a cell and its neighbours) co-occurs with receptor. This gives a **map** of where an
#    interaction may be active.

# %% tags=["adapt"]
# 🟡 NEEDS YOUR JUDGEMENT
#   Defines the interface as tissue within 50 µm of the tumour structures. For your data use your
#   structure ids (e.g. gland_id) and the distance that matters to your question.
# ──────────────────────────────────────────────────────────────────────
import liana as li

# interface: non-tumour cells within 50 µm of tumour + tumour cells within 50 µm of non-tumour tissue
non_tumour = cells.obs.tumour_id.values < 0
d_to_nontumour = distance_to(cells, non_tumour)
interface = ((cells.obs.d_tumour <= 50) & non_tumour) | ((~non_tumour) & (d_to_nontumour <= 50))
lr = cells[interface.values & (cells.obs.celltype != "Unassigned").values].copy()
lr.X = lr.layers["counts"].copy()
sc.pp.normalize_total(lr, target_sum=1e4); sc.pp.log1p(lr)
keep_types = lr.obs.celltype.value_counts()
keep_types = keep_types[keep_types >= 30].index
lr = lr[lr.obs.celltype.isin(keep_types)].copy()
lr.obs["celltype"] = lr.obs.celltype.cat.remove_unused_categories()
print(f"interface cells: {lr.n_obs:,}")
lr.obs.celltype.value_counts().to_frame("cells").T

# %% [markdown]
# `expr_prop` is the minimum fraction of cells in a group that must express the ligand (or receptor).
# The default (0.1) suits scRNA-seq. Spatial cells are much sparser, so we lower it to 0.05. Otherwise
# real but lowly detected ligands are silently dropped.

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
# ──────────────────────────────────────────────────────────────────────
t0 = time.time()
li.mt.rank_aggregate(lr, groupby="celltype", resource_name="consensus", expr_prop=0.05, use_raw=False,
                     n_perms=100, seed=SEED, n_jobs=8, verbose=False)
print(f"LIANA finished in {(time.time() - t0) / 60:.1f} min")
res = lr.uns["liana_res"]
res.head(10)[["source", "target", "ligand_complex", "receptor_complex", "magnitude_rank", "specificity_rank"]]

# %% tags=["adapt"]
# 🟡 NEEDS YOUR JUDGEMENT
#   source_labels / target_labels: the sender and receiver cell types you are interested in (your names).
# ──────────────────────────────────────────────────────────────────────
li.pl.dotplot(adata=lr, colour="magnitude_rank", size="specificity_rank", inverse_size=True, inverse_colour=True,
              source_labels=["Macrophage", "Fibroblast", "Tumor"], target_labels=["Tumor", "Macrophage", "CD8 T", "CD4 T"],
              top_n=25, orderby="magnitude_rank", orderby_ascending=True, figure_size=(11, 9))

# %% tags=["adapt"]
# 🟡 NEEDS YOUR JUDGEMENT
#   Looks up one specific interaction from the CRC paper (SPP1-CD44). Put in the pair you care about.
# ──────────────────────────────────────────────────────────────────────
spp1 = res[(res.ligand_complex == "SPP1") & res.receptor_complex.str.contains("CD44")]
spp1[["source", "target", "ligand_complex", "receptor_complex", "magnitude_rank", "specificity_rank"]].head(8)

# %% [markdown]
# **Reading LIANA output.** `magnitude_rank` is the consensus rank of *how strongly* the pair is
# expressed. `specificity_rank` is *how specific* it is to this sender–receiver pair compared with all
# others. Both are p-value-like (small = strong). A useful filter is magnitude_rank ≤ 0.05 (Oliveira
# *et al.* used aggregate_rank ≤ 0.01).
#
# **Comparing conditions (your question 2).** Run the same analysis on two interfaces (e.g. gland
# rings in two conditions, or contacts between two cell types vs the same cells far apart) and compare ranks.
# For a statistical comparison across donors, use LIANA's multi-sample workflow
# (`li.multi.df_to_lr` + tensor-cell2cell or MOFA) with donors as samples.
#
# ### 8.1 Local, spatially resolved LR scores
#
# LIANA's `bivariate` computes, for each cell, a **local** similarity (here cosine) between the
# ligand expression of its neighbourhood and the receptor expression of its neighbourhood. The
# neighbourhood is weighted by a Gaussian kernel of bandwidth 30 µm. The result is a cell × LR-pair
# matrix that can be mapped, clustered, or compared between regions. TENGU (Wanchai *et al.*) uses a
# similar distance-weighted score, scaled to the tissue's typical cell–cell distance.
#
# We compute this in one large window around the tumour edge, for a handful of pairs.

# %% tags=["adapt"]
# 🟡 NEEDS YOUR JUDGEMENT
#   WIN (a region of your tissue) and `pairs` (ligand-receptor pairs to map) are examples: choose your own.
# ──────────────────────────────────────────────────────────────────────
WIN = (ZOOM[0] - 600, ZOOM[1] + 600, ZOOM[2] - 600, ZOOM[3] + 600)      # ~2 × 2 mm window
xy = cells.obsm["spatial_um"]
in_win = (xy[:, 0] > WIN[0]) & (xy[:, 0] < WIN[1]) & (xy[:, 1] > WIN[2]) & (xy[:, 1] < WIN[3])
loc = cells[in_win].copy()
loc.X = loc.layers["counts"].copy(); sc.pp.normalize_total(loc, target_sum=1e4); sc.pp.log1p(loc)
li.ut.spatial_neighbors(loc, bandwidth=30, cutoff=0.1, spatial_key="spatial_um", set_diag=True)
pairs = [("SPP1", "CD44"), ("MIF", "CD74"), ("CXCL12", "CXCR4"), ("COL1A1", "CD44"), ("APOE", "LRP1")]
resource = pd.DataFrame(pairs, columns=["ligand", "receptor"])
lrdata = li.mt.bivariate(loc, resource=resource, local_name="cosine", global_name="morans", n_perms=None,
                         mask_negatives=False, add_categories=False, nz_prop=0.01, use_raw=False, verbose=False)
lrdata.obsm["spatial_um"] = loc.obsm["spatial_um"]
display(lrdata.var.sort_values("morans", ascending=False).round(3))

fig, axes = plt.subplots(1, 3, figsize=(24, 7))
plot_spatial(loc, "celltype", ax=axes[0], s=1.5, title="cell types", legend=True)
plot_spatial(lrdata, "SPP1^CD44", ax=axes[1], s=1.5, cmap="Reds", title="local SPP1→CD44 score")
plot_spatial(lrdata, "CXCL12^CXCR4", ax=axes[2], s=1.5, cmap="Reds", title="local CXCL12→CXCR4 score")
plt.tight_layout(); plt.show()

# %% [markdown]
# The local SPP1–CD44 score is concentrated at the tumour–stroma interface, where SPP1+ macrophages
# meet CD44+ tumour cells, as reported in the paper.
#
# **Caveats for LR analysis, true for every tool:**
# * LR co-expression is a *hypothesis* of communication, not evidence. Protein-level data (the Visium HD
#   protein panel has many receptors) and functional experiments are needed to back it up.
# * Spill-over (Part 7.5) creates false co-expression at interfaces. A ligand "expressed" by gland cells
#   may come from a neighbouring cell. Always check that the ligand is expressed by the proposed sender
#   in the **scRNA-seq reference**.
# * Results depend on the LR database. `consensus` (LIANA's default) is a good general choice.

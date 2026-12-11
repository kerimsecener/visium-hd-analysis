# %% [markdown]
# ## Part 9 — Pathway activity and differential expression done right
#
# ### 9.1 Pathway activity per cell (PROGENy)
#
# Single genes are noisy in sparse spatial data. Pathway-level scores pool evidence over many genes.
# **PROGENy** gives, for 14 signalling pathways (hypoxia, TGF-β, TNF-α, NF-κB, …), weighted
# *footprint* genes known to respond to that pathway. We score each cell with a univariate linear
# model (`ulm` in decoupler).

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
#   Mouse data: dc.op.progeny(organism='mouse').
# ──────────────────────────────────────────────────────────────────────
import decoupler as dc

progeny = dc.op.progeny(organism="human", top=500)
pw = cells[cells.obs.celltype != "Unassigned"].copy()
pw.X = pw.layers["counts"].copy(); sc.pp.normalize_total(pw, target_sum=1e4); sc.pp.log1p(pw)
dc.mt.ulm(data=pw, net=progeny, tmin=5)
acts = dc.pp.get_obsm(pw, key="score_ulm")
acts.obsm["spatial_um"] = pw.obsm["spatial_um"]
print(acts)

# single-cell scores are noisy; for display, average each cell's score over its neighbours within 30 µm
sq.gr.spatial_neighbors(acts, coord_type="generic", radius=30, spatial_key="spatial_um", key_added="r30")
Wn = acts.obsp["r30_connectivities"].copy(); Wn.setdiag(1)
Wn = sp.diags(1 / np.asarray(Wn.sum(1)).ravel()) @ Wn
acts_s = ad.AnnData(np.asarray(Wn @ acts.X), obs=acts.obs[[]], var=acts.var[[]])
acts_s.obsm["spatial_um"] = acts.obsm["spatial_um"]
fig, axes = plt.subplots(1, 3, figsize=(24, 7))
for ax, p in zip(axes, ["Hypoxia", "TGFb", "TNFa"]):
    plot_spatial(acts_s, p, ax=ax, s=0.15, cmap="RdBu_r", vmax=2, vmin=-2, title=f"PROGENy {p} activity (30 µm smoothed)")
plt.tight_layout(); plt.show()

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
# ──────────────────────────────────────────────────────────────────────
# pathway activity by niche (Part 6.5) and by distance to tumour
acts.obs = pw.obs[["celltype", "niche_name", "d_tumour"]].copy()
by_niche = acts.to_df().groupby(acts.obs.niche_name.values).mean()
plt.figure(figsize=(10, 5))
sns.heatmap(by_niche, cmap="RdBu_r", center=0); plt.title("Mean PROGENy activity per niche"); plt.show()

# %% [markdown]
# ### 9.2 Differential expression across conditions: pseudobulk
#
# This is the most important statistical point in the tutorial. **When comparing conditions
# (tissue A vs B, near vs far, treated vs control), the unit of replication is the donor, not
# the cell, bin or gland.** Thousands of cells from one section are not thousands of independent
# observations. A cell-level test (Wilcoxon on cells) will call thousands of genes "significant" that
# would not replicate in another donor. Benchmarks of single-cell DE (Squair *et al.* 2021, *Nat
# Commun*) showed that **pseudobulk** methods (sum counts per donor × group, then DESeq2/edgeR) control
# false discoveries much better.
#
# **Pseudobulk recipe**
# 1. Choose the cells to compare (e.g. macrophages), and a grouping (near vs far from a structure).
# 2. Sum the raw counts of those cells **per donor × group**, giving one profile per donor per group.
# 3. Drop pseudobulks with too few cells (e.g. < 20) or counts.
# 4. Run DESeq2 (PyDESeq2) with a design that includes the donor when the comparison is within donors:
#    `~ donor + group`. For matched designs (the same donors sampled in both conditions),
#    this is a **paired** analysis, which is much more powerful.
#
# **In this tutorial we have only one section from one patient**, so true replicates do not exist.
# To show the mechanics, we split the tissue into **spatial tiles** (1 × 1 mm) and treat each tile's
# near or far macrophages as one "pseudo-replicate". Near and far macrophages rarely share a tile, so
# this is an *unpaired* design, `~ group`. Tiles are **not** a substitute for donors: they capture
# regional variation within one tissue, not biological variation between people. With your data,
# replace `tile` with `donor` (and use `~ donor + group` when each donor contributes both groups).

# %% tags=["adapt"]
# 🟡 NEEDS YOUR JUDGEMENT
#   Choose the cells to compare ('Macrophage'), the grouping (near/far) and - most important - the
#   replicate column: here 'tile' (spatial tiles, a stand-in); with real data use the DONOR column.
# ──────────────────────────────────────────────────────────────────────
from pydeseq2.dds import DeseqDataSet, DefaultInference
from pydeseq2.ds import DeseqStats

mac = cells[cells.obs.celltype == "Macrophage"].copy()
mac.obs["group"] = pd.cut(mac.obs.d_tumour, [-1, 50, 150, np.inf], labels=["near", "mid", "far"]).astype(str)
mac = mac[mac.obs.group != "mid"].copy()
TILE_UM = 1000
mac.obs["tile"] = (mac.obsm["spatial_um"][:, 0] // TILE_UM).astype(int).astype(str) + "_" + \
                  (mac.obsm["spatial_um"][:, 1] // TILE_UM).astype(int).astype(str)

pb = dc.pp.pseudobulk(mac, sample_col="tile", groups_col="group", layer="counts", mode="sum")
pb = pb[pb.obs.psbulk_cells >= 10].copy()          # a pseudobulk needs enough cells to be stable
print(pb.obs.group.value_counts().rename("pseudobulk samples").to_frame().T)
pb.obs[["tile", "group", "psbulk_cells"]].head()

# %% tags=["adapt"]
# 🟡 NEEDS YOUR JUDGEMENT
#   design='~ group' (unpaired). With the same donors in both groups use '~ donor + group'.
# ──────────────────────────────────────────────────────────────────────
# gene filtering: expressed in enough pseudobulk samples
dc.pp.filter_by_expr(pb, group="group", min_count=10, min_total_count=15)
counts = pd.DataFrame(pb.X.toarray() if sp.issparse(pb.X) else pb.X, index=pb.obs_names, columns=pb.var_names).astype(int)
dds = DeseqDataSet(counts=counts, metadata=pb.obs[["tile", "group"]], design="~ group",
                   refit_cooks=True, inference=DefaultInference(n_cpus=8), quiet=True)
dds.deseq2()
stat = DeseqStats(dds, contrast=["group", "near", "far"], inference=DefaultInference(n_cpus=8), quiet=True)
stat.summary()
deg = stat.results_df.sort_values("padj")
print("genes with padj < 0.05:", (deg.padj < 0.05).sum())
deg.head(15).round(4)

# %% tags=["adapt"]
# 🟡 NEEDS YOUR JUDGEMENT
#   Gene names to label in the volcano plot: pick your own.
# ──────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 6))
ok = deg.dropna(subset=["padj"])
ax.scatter(ok.log2FoldChange, -np.log10(ok.padj), s=4, c=np.where(ok.padj < 0.05, "crimson", "grey"))
for g_ in ["SPP1", "APOE", "APOC1", "SELENOP", "FOLR2", "CEACAM6", "LYVE1"]:
    if g_ in ok.index:
        ax.annotate(g_, (ok.loc[g_, "log2FoldChange"], -np.log10(ok.loc[g_, "padj"])), fontsize=9)
ax.axvline(0, c="k", lw=0.5); ax.set_xlabel("log2 fold change (near vs far macrophages)"); ax.set_ylabel("-log10 adj. p")
ax.set_title("Pseudobulk DE (PyDESeq2, tiles as pseudo-replicates)"); plt.show()

# %% [markdown]
# Compare the number of "significant" genes here with the cell-level Wilcoxon test in Part 7.5: the
# pseudobulk test is far more conservative, as it should be. The SPP1/APOE vs SELENOP/FOLR2 axis comes
# through both tests. Tumour transcripts (*CEACAM6*) can still appear "up" in near macrophages:
# **pseudobulk does not protect against spill-over**. Only the reference-based check (Part 7.5) or
# orthogonal validation does.
#
# **Gene set enrichment of the result.** Rank genes by the DESeq2 statistic and test Hallmark gene sets
# (as Oliveira *et al.* did for macrophage-rich regions):

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
# ──────────────────────────────────────────────────────────────────────
hallmark = dc.op.hallmark(organism="human")
ranks = deg[["stat"]].dropna().T
gsea_scores, gsea_padj = dc.mt.gsea(ranks, net=hallmark, tmin=10)
top_sets = gsea_scores.T.rename(columns={"stat": "NES"}).join(gsea_padj.T.rename(columns={"stat": "padj"}))
top_sets.sort_values("NES").pipe(lambda d: pd.concat([d.head(6), d.tail(6)])).round(3)

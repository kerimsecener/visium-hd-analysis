# %% [markdown]
# ## Part 1 — Space Ranger outputs and quality control
#
# ### 1.1 How Visium HD works, in five sentences
#
# 1. The Visium HD slide has a continuous lawn of barcoded **2 × 2 µm squares** (no gaps, unlike the
#    55 µm spots of standard Visium).
# 2. In the FFPE/probe workflow, ~3 probe pairs per gene (~18,000 genes) hybridise to RNA in the
#    tissue. The CytAssist instrument then transfers the ligated probes onto the barcoded slide.
#    CytAssist limits lateral movement to a few µm: Oliveira *et al.* found 98–99% of gland-marker
#    UMIs inside the gland.
# 3. **Space Ranger** maps reads to probes and squares, aligns the CytAssist image to your high-resolution
#    H&E, and writes count matrices at **2 µm** plus 8 µm and 16 µm bins (sums of 4×4 and 8×8 squares).
# 4. 2 µm squares are sub-cellular but very sparse (here ~30 UMIs). 8 µm bins are about one small cell
#    (~490 UMIs). 16 µm bins usually contain several cells.
# 5. Bins ignore cell boundaries, so many 8 µm bins mix two or more cells. Ren *et al.* attribute
#    Visium HD's difficulty in separating CD4 T, CD8 T and B cells to this mixing. That is why
#    Part 3 rebuilds cells from 2 µm squares.
#
# ### 1.2 What is in the Space Ranger `outs/` folder
#
# ```
# outs/
# ├── web_summary.html              <- open this first: run metrics + QC plots
# ├── metrics_summary.csv           <- the same metrics, machine readable
# ├── binned_outputs/
# │   ├── square_002um/             <- native resolution (needed for segmentation-based cells)
# │   │   ├── filtered_feature_bc_matrix.h5      (bins under tissue)
# │   │   ├── raw_feature_bc_matrix.h5           (all bins, incl. outside tissue)
# │   │   └── spatial/tissue_positions.parquet   (bin -> row/col/pixel coordinates)
# │   ├── square_008um/             <- the standard analysis resolution (+ Space Ranger clustering in analysis/)
# │   └── square_016um/
# ├── segmented_outputs/            <- Space Ranger >= 4.0 only: nucleus segmentation + cell matrix
# └── spatial/                      <- images (tissue_hires_image.png, cytassist_image.tiff, ...)
# ```
#
# This dataset was processed with Space Ranger 3.0, so there is no `segmented_outputs/`. We build cells
# ourselves in Part 3. **Space Ranger ≥ 4.0** (required for the Gene + Protein assay) segments nuclei
# itself; Part 10 shows how to load those cells.

# %% [markdown]
# ### 1.3 Run-level metrics
#
# Check these before any analysis. They tell you whether the library was sequenced deeply enough and
# whether the probes worked.

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
#   Prints the run metrics of any Space Ranger run; compare them across all your samples.
# ──────────────────────────────────────────────────────────────────────
metrics = pd.read_csv(next(SR_OUT.glob("*metrics_summary.csv"))).T[0]   # finds the file whatever the sample name
key_metrics = ["Number of Reads", "Sequencing Saturation", "Reads Mapped Confidently to Probe Set",
               "Fraction Reads in Squares Under Tissue", "Estimated UMIs from Genomic DNA",
               "Number of Bins Under Tissue 8 µm", "Mean UMIs Under Tissue per Bin 8 µm",
               "Mean Genes Under Tissue per Bin 8 µm", "Mean UMIs Under Tissue per Square 2 µm",
               "Mean UMIs Under Tissue per Bin 16 µm"]
metrics[key_metrics].to_frame("value")

# %% [markdown]
# **How to read these numbers**
#
# * **Sequencing saturation** (here 57%): the fraction of reads that are PCR duplicates of an
#   already-seen UMI. Below ~50%, sequencing more would still find many new molecules. Hasan *et al.*
#   (liver) resequenced a sample that was at 34% saturation. 10x suggests ≥ 275 million reads per
#   6.5 mm capture area; an 11 × 11 mm area has about 2.9× the area and needs more reads.
# * **Reads mapped confidently to probe set** should be > 90%.
# * **Estimated UMIs from genomic DNA** (here 0.45%): background from DNA. Oliveira *et al.* report
#   ~0.7% for Visium HD vs 4.1% for Visium v2.
# * **Mean UMIs per 8 µm bin** varies a lot with tissue and block quality. In the liver study it ranged
#   ~2-fold between donors, and only 9–87% of bins passed QC. **Compare these numbers across your
#   samples**: a sample with half the UMIs of the others will cluster apart for technical reasons.

# %% [markdown]
# ### 1.4 Loading the 8 µm bins
#
# We read the **raw** matrix, which includes bins outside the tissue, so we can measure background
# (section 1.6). We then attach coordinates from `tissue_positions.parquet`.

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
# ──────────────────────────────────────────────────────────────────────
def read_bins(bin_dir, raw=False):
    """Read a Space Ranger binned output folder into AnnData with pixel + µm coordinates."""
    bin_dir = Path(bin_dir)
    a = sc.read_10x_h5(bin_dir / ("raw_feature_bc_matrix.h5" if raw else "filtered_feature_bc_matrix.h5"))
    a.var_names_make_unique()
    if raw:
        # the raw matrix also lists probes Space Ranger excludes (deprecated / off-target); keep the
        # same features as the filtered matrix
        import h5py
        with h5py.File(bin_dir / "filtered_feature_bc_matrix.h5") as f:
            keep = set(f["matrix/features/id"][:].astype(str))
        a = a[:, a.var.gene_ids.isin(keep)].copy()
    pos = pd.read_parquet(bin_dir / "spatial/tissue_positions.parquet").set_index("barcode")
    pos = pos.loc[a.obs_names]
    a.obs = a.obs.join(pos)
    a.obsm["spatial"] = a.obs[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy()   # (x, y) pixels
    a.obsm["spatial_um"] = a.obsm["spatial"] * MPP                                       # (x, y) µm
    return a

t0 = time.time()
raw8 = read_bins(BINNED / "square_008um", raw=True)
print(raw8, f"\nloaded in {time.time() - t0:.0f}s")
print("bins under tissue:", int(raw8.obs.in_tissue.sum()), "/", raw8.n_obs)

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
#   Mouse data: mitochondrial genes start with 'mt-' instead of 'MT-'.
# ──────────────────────────────────────────────────────────────────────
# Standard QC metrics: total UMIs, detected genes, % mitochondrial
raw8.var["mt"] = raw8.var_names.str.startswith("MT-")
sc.pp.calculate_qc_metrics(raw8, qc_vars=["mt"], inplace=True, percent_top=None, log1p=False)
print("mitochondrial probes in panel:", int(raw8.var.mt.sum()))
raw8.obs.groupby("in_tissue")[["total_counts", "n_genes_by_counts"]].median()

# %% [markdown]
# Note the **mitochondrial genes**. The human probe set contains only 13 MT- probes, and almost no
# mitochondrial UMIs are captured (see the median printed below). % mito, a key QC metric in
# scRNA-seq, is therefore **not useful for probe-based Visium HD**, and we do not filter on it.
#
# ### 1.5 Bin-level QC: distributions and spatial maps
#
# Always look at QC metrics **in space**. Low counts are usually not random. They mark tissue edges,
# lumens, folds, necrosis, or tissue that came off the slide.

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
# ──────────────────────────────────────────────────────────────────────
tis8 = raw8[raw8.obs.in_tissue == 1].copy()
fig, axes = plt.subplots(1, 3, figsize=(17, 5))
axes[0].hist(np.log10(tis8.obs.total_counts + 1), bins=100, color="steelblue")
axes[0].axvline(np.log10(100), color="red", ls="--", label="100 UMI")
axes[0].set_xlabel("log10(UMIs per 8 µm bin)"); axes[0].set_ylabel("bins"); axes[0].legend()
axes[1].hist(tis8.obs.n_genes_by_counts, bins=100, color="darkorange")
axes[1].set_xlabel("genes per 8 µm bin")
show_he(axes[2], tis8, title="H&E (capture area)")
plt.tight_layout(); plt.show()

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
# ──────────────────────────────────────────────────────────────────────
tis8.obs["log10_umi"] = np.log10(tis8.obs.total_counts + 1)
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
plot_spatial(tis8, "log10_umi", ax=axes[0], cmap="magma", title="log10 UMIs per 8 µm bin")
plot_spatial(tis8, "n_genes_by_counts", ax=axes[1], cmap="viridis", title="genes detected per 8 µm bin")
plt.tight_layout(); plt.show()
print("median % mitochondrial UMIs per bin:", tis8.obs.pct_counts_mt.median(),
      "| 99th percentile:", round(np.percentile(tis8.obs.pct_counts_mt, 99), 2))

# %% [markdown]
# **Interpretation.** The UMI map follows tissue architecture: dense, cell-rich regions (tumour,
# lymphoid aggregates) have more UMIs than muscle or loose stroma. That is biology, not a technical
# artefact, and it is why one global cutoff should be lenient.
#
# ### 1.6 Comparing bin sizes
#
# Same tissue, three resolutions. Counts scale with bin area: 2 µm → 8 µm is 16×, and 8 µm → 16 µm is
# 4×. Each bin size trades spatial resolution against signal per bin.

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
# ──────────────────────────────────────────────────────────────────────
def per_bin_umis(path):
    """Total UMIs per in-tissue bin, computed straight from the h5 without building an AnnData."""
    import h5py
    with h5py.File(path) as f:
        indptr = f["matrix/indptr"][:]
        data = f["matrix/data"][:]
    csum = np.concatenate([[0], np.cumsum(data, dtype=np.int64)])
    return csum[indptr[1:]] - csum[indptr[:-1]]

umis = {f"{b} µm": per_bin_umis(BINNED / f"square_{b:03d}um/filtered_feature_bc_matrix.h5") for b in [2, 8, 16]}
summary = pd.DataFrame({k: {"bins under tissue": len(v), "median UMIs": np.median(v), "mean UMIs": v.mean(),
                            "% bins with 0 UMIs": 100 * (v == 0).mean()} for k, v in umis.items()}).T
display(summary.round(1))
fig, ax = plt.subplots(figsize=(6, 4))
for k, v in umis.items():
    ax.hist(np.log10(v + 1), bins=80, histtype="step", lw=2, label=k, density=True)
ax.set_xlabel("log10(UMIs + 1) per bin"); ax.set_ylabel("density"); ax.legend(); plt.show()

# %% [markdown]
# **Which resolution should I analyse?** Most studies, including all the papers above, did the
# main analysis on **8 µm bins**: about one cell in size, with ~16× more signal than 2 µm. Use:
# * **8 µm bins**: clustering, tissue domains, and most spatial statistics. Fast and robust.
# * **2 µm → segmented cells** (Part 3): when you need single-cell identities, especially small or
#   scattered cells (lymphocytes, single invading or infiltrating cells) that 8 µm bins mix with
#   neighbours.
# * **16 µm bins**: quick overviews, low-quality samples, or deconvolution methods built for multi-cell
#   spots.
#
# ### 1.7 Transcript diffusion / background outside the tissue
#
# This follows Ren *et al.* (SPATCH benchmark). For bins **outside** the tissue, we plot UMI counts
# against the distance to the nearest tissue bin. Good data shows a sharp drop within a few bins. A long
# tail means diffusion or background, which also blurs signal *inside* the tissue.

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
# ──────────────────────────────────────────────────────────────────────
xy = raw8.obsm["spatial_um"]
inside = raw8.obs.in_tissue.values == 1
tree = cKDTree(xy[inside])
d_out, _ = tree.query(xy[~inside], k=1)
out_counts = raw8.obs.total_counts.values[~inside]
mean_in = raw8.obs.total_counts.values[inside].mean()

bins_d = np.arange(0, 208, 8)
idx = np.digitize(d_out, bins_d)
prof = pd.DataFrame({"dist": bins_d[idx - 1], "rel_umi": out_counts / mean_in}).groupby("dist").rel_umi.mean()
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(prof.index, prof.values, "o-")
ax.set_xlabel("distance to nearest tissue bin (µm)"); ax.set_ylabel("mean UMIs / mean in-tissue UMIs")
ax.set_title("Background outside the tissue"); plt.show()
print(f"Outside/inside UMI ratio (all outside bins): {out_counts.mean() / mean_in:.3f}")
print(f"Outside/inside UMI ratio (bins > 50 µm from tissue): {out_counts[d_out > 50].mean() / mean_in:.4f}")

# %% [markdown]
# The curve has two components:
# * A **sharp drop within the first ~15 µm** of the tissue edge. This is true lateral diffusion /
#   edge spill-over, and it agrees with the 3–6 µm median mislocalisation measured by Oliveira *et al.*
# * A **low, flat background** of ~2–3% of the in-tissue UMI level that extends hundreds of µm from
#   the tissue. This is ambient signal (free probes, debris), not diffusion. Inside the tissue it is
#   negligible compared with real signal.
#
# **Practical consequence:** distances shorter than about 10–15 µm (one or two 8 µm bins) cannot be
# resolved reliably. Keep that in mind when you define "adjacent" in Part 7. Also, a single UMI of a
# marker gene in a bin is not proof that the cell type is there.
#
# If your outside-tissue bins have high counts, check the tissue detection in the web summary: the
# tissue mask may be wrong (fix it with Loupe manual alignment), or the tissue may have lifted.
#
# ### 1.8 Filtering
#
# Bin filtering in Visium HD is gentler than cell filtering in scRNA-seq. A bin with few UMIs is often
# empty space (lumen, gland secretions, tears) rather than a "bad cell". Recommendations from the
# papers:
# * Oliveira *et al.* and Hasan *et al.*: **remove 8 µm bins with < 100 UMIs** (also RCTD's default
#   minimum).
# * Ren *et al.* used a sample-adaptive rule: remove bins below the **20th percentile** of UMIs.
# * Remove genes detected in very few bins.
#
# We use 100 UMIs. Then we **check where the removed bins are**: they should be lumens and edges, not a
# whole region of one cell type.

# %% tags=["adapt"]
# 🟡 NEEDS YOUR JUDGEMENT
#   MIN_UMI_8UM = 100 is a common default. Look at the histogram above and at the map of removed
#   bins: if whole regions of real tissue disappear, lower it; if many empty-looking bins remain, raise it.
# ──────────────────────────────────────────────────────────────────────
MIN_UMI_8UM = 100
tis8.obs["pass_qc"] = tis8.obs.total_counts >= MIN_UMI_8UM
print(f"bins passing {MIN_UMI_8UM}-UMI filter: {tis8.obs.pass_qc.mean():.1%}  "
      f"(20th percentile of UMIs would be {np.percentile(tis8.obs.total_counts, 20):.0f})")
tis8.obs["pass_qc_str"] = tis8.obs.pass_qc.map({True: "kept", False: "removed"})
plot_spatial(tis8, "pass_qc_str", palette={"kept": "lightgrey", "removed": "red"}, title="Bins removed by QC")
plt.show()

adata8 = tis8[tis8.obs.pass_qc].copy()
sc.pp.filter_genes(adata8, min_cells=50)
adata8.layers["counts"] = adata8.X.copy()
adata8.obs = adata8.obs.drop(columns=["pass_qc_str"])
print(adata8)
del raw8

# %% [markdown]
# **For your own data:** do this per sample and tabulate (sample, bins, median UMIs, % passing) for all
# samples. Large differences between donors or slides must be modelled later (sample as a covariate /
# pseudobulk by donor), and they may mean a sample should be excluded or resequenced.

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
# ──────────────────────────────────────────────────────────────────────
# checkpoint: lets you restart the notebook from Part 2 without redoing Part 1
adata8.write_h5ad(PROC / f"{SAMPLE}_8um_qc.h5ad")

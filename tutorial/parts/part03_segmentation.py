# %% [markdown]
# ## Part 3 — From bins to cells: nucleus segmentation and bin-to-cell aggregation
#
# **Why bother?** An 8 µm bin is a square placed with no regard for cell boundaries. Oliveira *et al.*
# found that most **T cells at the tumour boundary were lost** at 8 µm: the bins were called doublets
# or rejected, because a small lymphocyte shares its bin with a big tumour cell or macrophage. Their fix
# was to segment nuclei on the H&E and sum the 2 µm squares inside each nucleus. If your question is
# about **individual, scattered cells** (lymphocytes, or single invading cells), you want
# cells, not bins.
#
# **The general recipe** (shared by bin2cell, ENACT, TENGU and Space Ranger 4):
#
# 1. **Segment nuclei** on the full-resolution H&E with StarDist (a deep-learning model trained on H&E).
# 2. **Expand** each nucleus by a few µm to capture cytoplasm. Nuclei are clearly visible on H&E;
#    cell membranes are not.
# 3. **Assign 2 µm squares** to the (expanded) nucleus they fall in, and **sum** their counts → a
#    cell × gene matrix.
#
# **Choices and what the papers found**
#
# | Choice | Options | Evidence |
# |---|---|---|
# | Segmentation image | H&E only; transcript density only; both | TENGU: H&E misses cells in dense / poorly stained tissue; adding a **gene-expression image** rescues them. bin2cell does both. |
# | Expansion | none (nucleus only), fixed distance (e.g. 2–4 µm) | ENACT: expansion improves annotation; nucleus-only boundaries lose signal. |
# | Squares shared between cells | give to one cell / split by overlap area ("weighted-by-area") / discard | ENACT: weighted-by-area best in dense tissue (~25% of squares contested); in sparse tissue all methods are similar. |
# | Refinement | Proseg (probabilistic re-assignment) | TENGU: Proseg improved cluster separation and annotation confidence, but can inflate cells at edges. |
#
# We use **bin2cell** (Polański *et al.*, 2024). It is the most widely used, is pip-installable, runs
# on CPU and follows the recipe above. If your data were processed with **Space Ranger ≥ 4.0**, you
# already have a nucleus-segmentation-based cell matrix in `outs/segmented_outputs/`. See Part 10 for
# loading it; you can then skip this part.
#
# > **Runtime:** ~20–40 min for this section on CPU (StarDist dominates). Results are cached in
# > `data/processed/`, so re-running the notebook skips the slow steps.

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
#   Optional part: if your data were processed with Space Ranger >= 4.0 you already have cells in
#   outs/segmented_outputs/ - see Part 10.2 to load them and skip to Part 4.
# ──────────────────────────────────────────────────────────────────────
import bin2cell as b2c

# Workaround (bin2cell 0.3.5 with numpy 2): b2c.stardist() loads the image as float16 to save memory,
# but the percentile normalisation then produces NaNs and StarDist finds 0 nuclei. We make it load
# float32 instead (~4 bytes/pixel/channel; fine on a workstation). If a future bin2cell release fixes
# this, the patch does nothing harmful.
_b2c_load_image = b2c.bin2cell.load_image
def _load_image_float32(image_path, gray=False, dtype=np.uint8):
    return _b2c_load_image(image_path, gray=gray, dtype=np.float32 if dtype == np.float16 else dtype)
b2c.bin2cell.load_image = _load_image_float32

B2C_DIR = PROC / "bin2cell"; B2C_DIR.mkdir(exist_ok=True)
CELLS_H5AD = PROC / f"{SAMPLE}_cells_b2c.h5ad"
B2C_MPP = 0.5          # resolution (µm/pixel) at which images are segmented; 0.5 suits StarDist's H&E model

# %% [markdown]
# ### 3.1 Load the 2 µm squares together with the full-resolution H&E
#
# `b2c.read_visium` reads the 2 µm matrix (~8.7 million squares here) and registers the full-resolution
# image you gave Space Ranger (`--image`). **Use the original full-resolution image**: the PNGs in
# `spatial/` are downsampled too much for nucleus segmentation.

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
# ──────────────────────────────────────────────────────────────────────
t0 = time.time()
b2 = b2c.read_visium(str(BINNED / "square_002um"), source_image_path=str(HE_IMAGE),
                     spaceranger_image_path=str(BINNED / "square_002um/spatial"))
b2.var_names_make_unique()
sc.pp.filter_genes(b2, min_cells=3)
sc.pp.filter_cells(b2, min_counts=1)
print(b2, f"\nloaded in {time.time() - t0:.0f}s")

# %% [markdown]
# ### 3.2 Destriping
#
# 2 µm data often has faint **horizontal/vertical stripes**: whole rows or columns of squares with
# systematically higher or lower counts, from the slide manufacturing. `b2c.destripe` estimates a
# scaling factor per row and column and stores corrected totals in `n_counts_adjusted`, which we use for
# the expression image below.
#
# By default `destripe` also rescales the counts in `.X`, which makes them non-integer. We set
# `adjust_counts=False` to keep **raw integer counts**. Count-based statistics later on (downsampling,
# DESeq2 pseudobulk) need integers, and the stripe effect is small compared with cell-to-cell variation.

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
# ──────────────────────────────────────────────────────────────────────
b2c.destripe(b2, adjust_counts=False)
crop_px = (np.array(ZOOM) / MPP).astype(int)            # same zoom window as Part 2
m = ((b2.obsm["spatial"][:, 0] > crop_px[0]) & (b2.obsm["spatial"][:, 0] < crop_px[1]) &
     (b2.obsm["spatial"][:, 1] > crop_px[2]) & (b2.obsm["spatial"][:, 1] < crop_px[3]))
z2 = b2[m]
z2.obsm["spatial_um"] = z2.obsm["spatial"] * MPP
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
plot_spatial(z2, "n_counts", ax=axes[0], crop_um=ZOOM, s=1.2, cmap="magma", title="2 µm UMIs (raw)")
plot_spatial(z2, "n_counts_adjusted", ax=axes[1], crop_um=ZOOM, s=1.2, cmap="magma", title="2 µm UMIs (destriped)")
plt.tight_layout(); plt.show()

# %% [markdown]
# Note how sparse the 2 µm data is. Most squares hold a handful of UMIs, but the outlines of nuclei and
# glands are already visible. This is the signal the "expression image" segmentation uses.
#
# ### 3.3 Nucleus segmentation on the H&E (StarDist)
#
# * `scaled_he_image` crops the H&E to the area covered by the capture area (plus a buffer) and rescales
#   it to `B2C_MPP` µm/pixel.
# * `stardist` runs the pretrained `2D_versatile_he` model tile by tile. `prob_thresh` (0–1) is the
#   minimum confidence for calling a nucleus. A **low value (0.01)** detects faint nuclei, at the cost of
#   a few false positives. Those have almost no counts and are removed by cell QC later.

# %% tags=["adapt"]
# 🟡 NEEDS YOUR JUDGEMENT
#   prob_thresh=0.01 detects faint nuclei. Check the overlay in 3.6: if many nuclei are missed, keep it
#   low; if you see many false nuclei in empty areas, raise it (e.g. 0.1-0.3).
# ──────────────────────────────────────────────────────────────────────
he_tiff = B2C_DIR / "he.tiff"
he_npz = B2C_DIR / "he.npz"
b2c.scaled_he_image(b2, mpp=B2C_MPP, save_path=str(he_tiff))
if not he_npz.exists():
    t0 = time.time()
    b2c.stardist(image_path=str(he_tiff), labels_npz_path=str(he_npz), stardist_model="2D_versatile_he",
                 prob_thresh=0.01)
    print(f"StarDist (H&E) finished in {(time.time() - t0) / 60:.1f} min")
b2c.insert_labels(b2, labels_npz_path=str(he_npz), basis="spatial", spatial_key="spatial_cropped_150_buffer",
                  mpp=B2C_MPP, labels_key="labels_he")
print("nuclei detected:", b2.obs.labels_he.max())

# %% [markdown]
# ### 3.4 Expanding nuclei into cells
#
# Each 2 µm square that is **not** inside a nucleus is assigned to the nearest nucleus, if one lies
# within `max_bin_distance` squares. With 2 µm squares, `max_bin_distance=2` expands each nucleus by
# up to ~4 µm, a typical cytoplasm rim. Larger values make cells bigger, and also more contaminated by
# neighbours.

# %% tags=["adapt"]
# 🟡 NEEDS YOUR JUDGEMENT
#   max_bin_distance=2 expands nuclei by up to ~4 µm. Use 1 for densely packed tissue (less contamination
#   from neighbours), 3-4 for large cells with lots of cytoplasm.
# ──────────────────────────────────────────────────────────────────────
b2c.expand_labels(b2, labels_key="labels_he", expanded_labels_key="labels_he_expanded", max_bin_distance=2)

# %% [markdown]
# ### 3.5 Rescuing cells missed on the H&E: segmentation of the expression image
#
# Some cells have nuclei that are faint, out of focus or overlapping on H&E. bin2cell builds a
# **total-expression image** (destriped UMIs per square, Gaussian-smoothed) and segments it with
# StarDist's fluorescence model. A gene-expression "blob" that does not overlap any H&E nucleus is added
# as an extra cell. TENGU (Wanchai *et al.*) pushes this transcript-first idea further.

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
# ──────────────────────────────────────────────────────────────────────
gex_tiff = B2C_DIR / "gex.tiff"
gex_npz = B2C_DIR / "gex.npz"
b2c.grid_image(b2, "n_counts_adjusted", mpp=B2C_MPP, sigma=5, save_path=str(gex_tiff))
if not gex_npz.exists():
    t0 = time.time()
    b2c.stardist(image_path=str(gex_tiff), labels_npz_path=str(gex_npz), stardist_model="2D_versatile_fluo",
                 prob_thresh=0.05, nms_thresh=0.5)
    print(f"StarDist (GEX) finished in {(time.time() - t0) / 60:.1f} min")
b2c.insert_labels(b2, labels_npz_path=str(gex_npz), basis="array", mpp=B2C_MPP, labels_key="labels_gex")
b2c.salvage_secondary_labels(b2, primary_label="labels_he_expanded", secondary_label="labels_gex",
                             labels_key="labels_joint")
print(b2.obs.labels_joint_source.value_counts())

# %% [markdown]
# ### 3.6 Check the segmentation by eye
#
# **Never skip this.** Overlay the segmentation on the H&E in a few regions: dense tumour, stroma, a
# gland, an immune aggregate. Look for missed nuclei, merged nuclei, and expansion into lumens.

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
# ──────────────────────────────────────────────────────────────────────
def label_outlines(adata2, key, crop_um):
    """Rasterise a 2 µm label column into an image for the crop (one pixel per 2 µm square)."""
    x0, x1, y0, y1 = crop_um
    xy_um = adata2.obsm["spatial"] * MPP
    m = (xy_um[:, 0] >= x0) & (xy_um[:, 0] < x1) & (xy_um[:, 1] >= y0) & (xy_um[:, 1] < y1)
    lab = adata2.obs[key].values[m]
    c = ((xy_um[m, 0] - x0) / 2).astype(int); r = ((xy_um[m, 1] - y0) / 2).astype(int)
    img = np.zeros((int((y1 - y0) / 2) + 1, int((x1 - x0) / 2) + 1), int)
    img[r, c] = lab
    return img

from skimage.segmentation import find_boundaries
SEG_ZOOM = (ZOOM[0] + 200, ZOOM[0] + 450, ZOOM[2] + 200, ZOOM[2] + 450)    # 250 × 250 µm
im, ext = he_crop(SEG_ZOOM)
fig, axes = plt.subplots(1, 3, figsize=(20, 7))
for ax, key, title in zip(axes, ["labels_he", "labels_he_expanded", "labels_joint"],
                          ["StarDist nuclei (H&E)", "expanded nuclei (≤ 4 µm)", "joint (H&E + expression)"]):
    lab = label_outlines(b2, key, SEG_ZOOM)
    ax.imshow(im, extent=ext)
    bnd = np.ma.masked_where(~find_boundaries(lab, mode="inner"), np.ones_like(lab))
    ax.imshow(bnd, extent=[SEG_ZOOM[0], SEG_ZOOM[0] + lab.shape[1] * 2, SEG_ZOOM[2] + lab.shape[0] * 2, SEG_ZOOM[2]],
              cmap="autumn", interpolation="nearest", alpha=0.9)
    ax.set_title(title)
plt.tight_layout(); plt.show()

# %% [markdown]
# ### 3.7 Aggregate 2 µm squares into cells
#
# `bin_to_cell` sums the counts of all squares carrying the same label. Squares with label 0, outside
# any cell, are dropped. Each cell gets the mean coordinate of its squares and a `bin_count` (number of
# 2 µm squares, i.e. area / 4 µm²).

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
# ──────────────────────────────────────────────────────────────────────
NUCLEI_H5AD = PROC / f"{SAMPLE}_nuclei_b2c.h5ad"
if CELLS_H5AD.exists():
    cells = sc.read_h5ad(CELLS_H5AD)
else:
    cells = b2c.bin_to_cell(b2, labels_key="labels_joint", spatial_keys=["spatial", "spatial_cropped_150_buffer"])
    cells.obsm["spatial_um"] = cells.obsm["spatial"] * MPP
    cells.obs["area_um2"] = cells.obs.bin_count * 4
    cells.write_h5ad(CELLS_H5AD)
# for comparison only: nuclei without expansion
if NUCLEI_H5AD.exists():
    nuclei = sc.read_h5ad(NUCLEI_H5AD)
else:
    nuclei = b2c.bin_to_cell(b2, labels_key="labels_he", spatial_keys=["spatial"])
    nuclei.obs["area_um2"] = nuclei.obs.bin_count * 4
    nuclei.write_h5ad(NUCLEI_H5AD)
print(cells)

# %% tags=["generic"]
# 🟢 RUNS ON ANY DATA
# ──────────────────────────────────────────────────────────────────────
# keep a 2 µm label table for later plotting, then free memory (the 2 µm object is large)
lab_tab = pd.DataFrame({"x_um": b2.obsm["spatial"][:, 0] * MPP, "y_um": b2.obsm["spatial"][:, 1] * MPP,
                        "cell": b2.obs.labels_joint.values}, index=b2.obs_names)
lab_tab = lab_tab[lab_tab.cell > 0]
lab_tab.to_parquet(PROC / f"{SAMPLE}_2um_cell_labels.parquet")
del b2, z2
import gc; gc.collect()

# %% [markdown]
# ### 3.8 Cell-level QC
#
# Each cell's UMIs depend on its area (number of 2 µm squares). Here the median expanded cell is about
# as large as an 8 µm bin (~70 vs 64 µm²), but it has roughly twice the UMIs. Cells sit on cell-dense
# tissue, while many bins fall partly on empty space or extracellular matrix. We remove:
# * tiny objects (< 5 squares = 20 µm²): debris or segmentation noise;
# * cells with very few UMIs (< 20) or genes (< 15): too little information to classify.
#
# These thresholds are deliberately lenient. Check the histograms on your own data and adapt them.

# %% tags=["adapt"]
# 🟡 NEEDS YOUR JUDGEMENT
#   The cell QC thresholds (>= 5 squares, >= 20 UMIs, >= 15 genes) are lenient defaults: check the
#   histograms for your data.
# ──────────────────────────────────────────────────────────────────────
cells.obs["n_genes"] = (cells.X > 0).sum(1).A1 if sp.issparse(cells.X) else (cells.X > 0).sum(1)
cells.obs["total_counts"] = np.asarray(cells.X.sum(1)).ravel()
fig, axes = plt.subplots(1, 3, figsize=(17, 4))
axes[0].hist(np.log10(cells.obs.total_counts + 1), bins=80); axes[0].set_xlabel("log10 UMIs per cell")
axes[1].hist(cells.obs.n_genes, bins=80, range=(0, 1000)); axes[1].set_xlabel("genes per cell")
axes[2].hist(cells.obs.area_um2, bins=80, range=(0, 400)); axes[2].set_xlabel("cell area (µm²)")
for ax, v in zip(axes, [np.log10(20), 15, 20]):
    ax.axvline(v, color="red", ls="--")
plt.tight_layout(); plt.show()

keep = (cells.obs.bin_count >= 5) & (cells.obs.total_counts >= 20) & (cells.obs.n_genes >= 15)
print(f"cells: {cells.n_obs:,} -> {keep.sum():,} after QC")
cells = cells[keep].copy()
cells.layers["counts"] = cells.X.copy()

# %% [markdown]
# **Does segmentation reduce mixing between neighbouring cells?** Without ground truth, a useful proxy
# (used by Ren *et al.* to show that bins mix cells) is **marker exclusivity**. Markers of different
# lineages, e.g. *EPCAM* (epithelium) and *PTPRC* (immune), should rarely be detected in the same unit.
# We compare three kinds of unit:
# * 8 µm bins;
# * **nuclei only** (StarDist masks, no expansion);
# * **expanded cells** (nuclei + ≤ 4 µm).
#
# Larger units collect more UMIs, and more UMIs alone make co-detection more likely. To compare fairly,
# we first **downsample every unit to the same number of UMIs** (the median of the nuclei).

# %% tags=["adapt"]
# 🟡 NEEDS YOUR JUDGEMENT
#   Uses pairs of marker genes that should never be in the same cell. Replace them with pairs of
#   lineage markers from your tissue (e.g. an epithelial vs an immune marker).
# ──────────────────────────────────────────────────────────────────────
def coexpr_rate(X, var_names, g1, g2):
    i, j = var_names.get_loc(g1), var_names.get_loc(g2)
    a_, b_ = (X[:, i] > 0).toarray().ravel(), (X[:, j] > 0).toarray().ravel()
    return (a_ & b_).sum() / max(1, (a_ | b_).sum())

def depth_matched(X, var_names, depth, n=50_000):
    """Random n units with >= depth UMIs, downsampled to exactly `depth` UMIs."""
    tot = np.asarray(X.sum(1)).ravel()
    idx = np.where(tot >= depth)[0]
    idx = np.random.default_rng(SEED).choice(idx, min(n, len(idx)), replace=False)
    a_ = ad.AnnData(sp.csr_matrix(X[idx]), var=pd.DataFrame(index=var_names))
    sc.pp.downsample_counts(a_, counts_per_cell=depth, random_state=SEED)
    return sp.csr_matrix(a_.X)

nuclei.obs["total_counts"] = np.asarray(nuclei.X.sum(1)).ravel()
depth = int(np.median(nuclei.obs.total_counts))
units = {"8 µm bins": (adata8.layers["counts"], adata8.var_names),
         "nuclei only": (nuclei.X, nuclei.var_names),
         "expanded cells": (cells.layers["counts"], cells.var_names)}
pairs = [("EPCAM", "PTPRC"), ("CEACAM6", "CD3E"), ("PIGR", "CD68"), ("COL1A1", "CD68"), ("DES", "EPCAM")]
coex = {}
for name, (X, vn) in units.items():
    Xd = depth_matched(X, vn, depth)
    coex[name] = [coexpr_rate(Xd, vn, *p) for p in pairs]
coex = pd.DataFrame(coex, index=[f"{a}+{b}" for a, b in pairs])
print(f"all units downsampled to {depth} UMIs")
display(coex.round(3))

comp = pd.DataFrame({
    "8 µm bins": [adata8.n_obs, np.median(adata8.obs.total_counts), 64],
    "nuclei only": [nuclei.n_obs, np.median(nuclei.obs.total_counts), np.median(nuclei.obs.area_um2)],
    "expanded cells": [cells.n_obs, np.median(cells.obs.total_counts), np.median(cells.obs.area_um2)]},
    index=["n units", "median UMIs", "median area (µm²)"])
comp.round(0)

# %% [markdown]
# **Reading the result.** At equal depth, **nuclei-only** units show the least co-detection of
# markers that should be exclusive. **Expanded cells** sit in between: less mixing than 8 µm bins, but
# more than bare nuclei, because the ≤ 4 µm rim reaches into neighbouring cells where cells are packed
# tightly. Expansion buys more UMIs per cell, and with them better annotation (ENACT), at the price of
# some contamination. Practical consequences:
# * Segmentation gives units that follow **one nucleus each**. Cell counts, cell positions and
#   distances between cells are therefore meaningful, which is what we need in Parts 6–7.
# * Contamination from neighbours is **reduced, not removed**. Expect it at every interface, and check
#   for it explicitly (Part 7.5).
# * If contamination is a big problem in your tissue, reduce the expansion (`max_bin_distance=1`), or use
#   nucleus-only counts for the near-vs-far comparisons.

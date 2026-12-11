#!/usr/bin/env bash
# Download all public data used by the Visium HD tutorial (~17 GB on disk after extraction).
# Usage (from the repository root):  bash scripts/download_data.sh
set -euo pipefail

RAW=data/raw
mkdir -p "$RAW/P2CRC" "$RAW/flex" "$RAW/metadata"

# 1) Visium HD human colorectal cancer sample P2 (10x Genomics; Oliveira et al. 2025, Nat Genet)
B=https://cf.10xgenomics.com/samples/spatial-exp/3.0.0/Visium_HD_Human_Colon_Cancer_P2/Visium_HD_Human_Colon_Cancer_P2
if [ ! -d "$RAW/P2CRC/binned_outputs" ]; then
  wget -c -P "$RAW" "${B}_binned_outputs.tar.gz"                       # ~16 GB
  tar -xzf "$RAW/Visium_HD_Human_Colon_Cancer_P2_binned_outputs.tar.gz" -C "$RAW/P2CRC"
  rm "$RAW/Visium_HD_Human_Colon_Cancer_P2_binned_outputs.tar.gz"
fi
wget -c -P "$RAW/P2CRC" "${B}_tissue_image.btf"                        # full-resolution H&E, ~11 GB
wget -c -P "$RAW/P2CRC" "${B}_metrics_summary.csv" "${B}_web_summary.html"

# 2) Published metadata from the paper's repository (bin labels, single-cell labels)
G=https://github.com/10XGenomics/HumanColonCancer_VisiumHD/raw/main/MetaData
for f in P2CRC_Metadata.parquet SingleCell_MetaData.csv.gz; do
  wget -c -P "$RAW/metadata" "$G/$f"
done

# 3) Chromium Flex single-cell reference (GEO GSE280318), 32 libraries, ~0.5 GB
curl -s "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE280318&targ=gsm&form=text&view=brief" \
  | grep -oE 'ftp://[^ ]+(CRC|NAT)_BC[0-9]_count_filtered_feature_bc_matrix.h5' \
  | sed 's#^ftp://#https://#' > "$RAW/flex/urls.txt"
(cd "$RAW/flex" && xargs -n 1 -P 4 wget -q -c < urls.txt)
echo "Flex files: $(ls "$RAW"/flex/*.h5 | wc -l) (expected 32)"
echo "Done. Data are in $RAW"

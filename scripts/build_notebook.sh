#!/usr/bin/env bash
# Assemble the tutorial notebook from tutorial/parts/*.py (jupytext "percent" format), execute it,
# and export an HTML version. Usage (from the repository root, inside the visiumhd environment):
#   bash scripts/build_notebook.sh            # build + execute + export
#   bash scripts/build_notebook.sh --no-exec  # only assemble the (unexecuted) notebook
set -euo pipefail
cd tutorial
cat parts/part*.py > visium_hd_tutorial.py
jupytext --to ipynb --set-kernel visiumhd -o visium_hd_tutorial.ipynb visium_hd_tutorial.py
rm visium_hd_tutorial.py
if [ "${1:-}" != "--no-exec" ]; then
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 \
    --ExecutePreprocessor.kernel_name=visiumhd visium_hd_tutorial.ipynb
  jupyter nbconvert --to html --embed-images visium_hd_tutorial.ipynb
  python ../scripts/style_html.py visium_hd_tutorial.html
fi

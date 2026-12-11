"""Add coloured side bars to the exported HTML, based on the cell tags 'generic' / 'adapt' / 'crc'."""
import sys
CSS = """<style>
.celltag_generic { border-left: 6px solid #2e9e4f; padding-left: 4px; }
.celltag_adapt   { border-left: 6px solid #e0a800; padding-left: 4px; background: rgba(224,168,0,0.05); }
.celltag_crc     { border-left: 6px solid #d64541; padding-left: 4px; background: rgba(214,69,65,0.05); }
</style>
"""
path = sys.argv[1]
html = open(path, encoding="utf-8").read()
if ".celltag_generic" not in html:
    html = html.replace("</head>", CSS + "</head>", 1)
open(path, "w", encoding="utf-8").write(html)
print("styled", path, "| tagged cells:", html.count("celltag_"))

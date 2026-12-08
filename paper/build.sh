#!/bin/sh
# Build both PDFs (highlighted and clean). Run inside paper/.
export TECTONIC_CACHE_DIR="D:/project/AD2reatformer/paper/_tools/tectonic-cache"
for v in Highlighted Clean; do /d/project/AD2reatformer/paper/_tools/tectonic.exe --keep-logs AD2_Restormer_ICRFCS442_$v.tex 2>&1 | grep -vE "Requested font|note:"; done

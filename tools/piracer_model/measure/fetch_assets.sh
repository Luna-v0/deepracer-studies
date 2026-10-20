#!/bin/sh
# Re-download the CC0 Poly Haven assets used by build_piracer.py --detail (see assets/SOURCES.md).
set -e; cd "$(dirname "$0")/../assets"
curl -sL -o studio_small_09_2k.hdr https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/studio_small_09_2k.hdr
for k in diff rough nor_gl; do curl -sL -o wood_table_001_${k}_2k.jpg https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/wood_table_001/wood_table_001_${k}_2k.jpg; done
ls -la

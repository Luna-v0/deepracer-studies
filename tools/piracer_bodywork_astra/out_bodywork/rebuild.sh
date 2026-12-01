#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/.."
# Run offline from this workspace. No source-model writes. All results replace out_bodywork outputs.
out_bodywork/run_blender.sh out_bodywork/build_bodywork.py > out_bodywork/build_release.log 2>&1
out_bodywork/run_blender.sh out_bodywork/extract_evidence.py > out_bodywork/extract_release.log 2>&1
out_bodywork/run_blender.sh out_bodywork/audit_printing.py > out_bodywork/printing_audit.log 2>&1
out_bodywork/run_blender.sh out_bodywork/audit_assembly.py > out_bodywork/assembly_audit.log 2>&1
out_bodywork/run_blender.sh out_bodywork/audit_removal.py > out_bodywork/removal_audit.log 2>&1
out_bodywork/run_blender.sh out_bodywork/estimate_print_mass.py > out_bodywork/mass_estimate.log 2>&1
out_bodywork/run_blender.sh out_bodywork/verify_bodywork.py > out_bodywork/verify_release.log 2>&1
out_bodywork/run_blender.sh out_bodywork/render_review.py > out_bodywork/render_final_review.log 2>&1
PYTHONDONTWRITEBYTECODE=1 python out_bodywork/write_tables.py

#!/bin/bash
set -euo pipefail
trap 'echo $? > waist_hm_h4_verify.exit' EXIT
legacy='import sys; import test_heightmap_model as t; t.REPORT = t.HERE / "waist_hm_h4_legacy_tests.json"; sys.exit(t.main())'
bash ./stage3b_isolated.sh python -u -c "$legacy"
bash ./stage3b_isolated.sh python -u test_waist_hm_h4.py
lab=/home/zky/miniconda3/envs/isaaclab/bin/python
bash ./stage3b_isolated.sh "$lab" -u -c "$legacy" --onnx
bash ./stage3b_isolated.sh "$lab" -u test_waist_hm_h4.py --onnx
sha256sum -c waist_hm_h4_protected.sha256

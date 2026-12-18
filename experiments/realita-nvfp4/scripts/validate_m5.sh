#!/bin/bash
cd "$(dirname "$0")/.." || exit 1
PY=python
unset SIGHTAR_RUN_DIR
run_generation() {
    (cd ../.. && "$PY" -u experiments/realita-nvfp4/scripts/generate_refa2va.py)
}
mkdir -p outputs
echo "=== run1: flags-off baseline ==="
REALITA_CACHE=upstream REALITA_ATTN=sdpa REALITA_OVERLAP=0 run_generation > outputs/v_base.log 2>&1
cp outputs/gen_test1.pt outputs/v_base.pt 2>/dev/null && echo "run1 done"
echo "=== run2: compressed cache ==="
REALITA_CACHE=compressed REALITA_ATTN=sdpa REALITA_OVERLAP=0 run_generation > outputs/v_cache.log 2>&1
cp outputs/gen_test1.pt outputs/v_cache.pt 2>/dev/null && echo "run2 done"
echo "=== run3: compressed+sage+overlap (full M5) ==="
run_generation > outputs/v_full.log 2>&1
cp outputs/gen_test1.pt outputs/v_full.pt 2>/dev/null && echo "run3 done"
$PY - <<'PYEOF'
import torch
ref = torch.load(r'outputs\gen_coherent_ref.pt', weights_only=False)['video']
for name in ['v_base', 'v_cache', 'v_full']:
    try:
        cur = torch.load(f'outputs\{name}.pt', weights_only=False)['video']
        print(f'{name}: diff vs coherent = {(cur-ref).abs().mean().item():.6f}')
    except Exception as e:
        print(f'{name}: FAILED - {e}')
PYEOF

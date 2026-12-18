import _bootstrap
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
from huggingface_hub import snapshot_download
snapshot_download('locraftapp/h3-realtime',
    allow_patterns=['diffusion_models/minimax_h3_sensenova_realita_v1_pruned_svdquant_nvfp4.safetensors'],
    local_dir=str(_bootstrap.ROOT / "checkpoints/h3-realtime"))
print('svdquant dit download done')

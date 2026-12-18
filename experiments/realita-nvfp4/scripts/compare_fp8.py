# per-chunk cosine comparison: sage baseline vs fp8-pivot sage_int8
from _bootstrap import OUTPUTS
import torch
a = torch.load(str(OUTPUTS / "gen_bench_sage.pt"))
b = torch.load(str(OUTPUTS / "gen_bench_fp8.pt"))
va, vb = a['video'].float(), b['video'].float()
aa, ab = a['audio'].float().flatten(), b['audio'].float().flatten()
for i in range(7):
    s, e = i * 17, min((i + 1) * 17, 124)
    x, y = va[:, :, s:e].flatten(), vb[:, :, s:e].flatten()
    cos = torch.nn.functional.cosine_similarity(x, y, dim=0).item()
    print(f'video chunk{i}: cosine {cos:.4f}')
n = aa.numel()
seg = n // 7
for i in range(7):
    x, y = aa[i*seg:(i+1)*seg], ab[i*seg:(i+1)*seg]
    cos = torch.nn.functional.cosine_similarity(x, y, dim=0).item()
    print(f'audio seg{i}: cosine {cos:.4f} ref_absmax {x.abs().max().item():.3f} new_absmax {y.abs().max().item():.3f}')

# 3-way: sdpa oracle vs sage-prod vs sage-direct, per audio segment
from _bootstrap import OUTPUTS
import torch
o = torch.load(str(OUTPUTS / "gen_bench_sdpa.pt"))
p = torch.load(str(OUTPUTS / "gen_bench_sage.pt"))
d = torch.load(str(OUTPUTS / "gen_bench_direct.pt"))
def acos(x, y, i, nseg=7):
    a, b = x['audio'].float().flatten(), y['audio'].float().flatten()
    seg = a.numel() // nseg
    return torch.nn.functional.cosine_similarity(a[i*seg:(i+1)*seg], b[i*seg:(i+1)*seg], dim=0).item()
def vcos(x, y):
    a, b = x['video'].float().flatten(), y['video'].float().flatten()
    return torch.nn.functional.cosine_similarity(a, b, dim=0).item()
print('video cosine vs oracle: sage-prod %.4f sage-direct %.4f' % (vcos(o, p), vcos(o, d)))
for i in (0, 1, 3, 4, 5):
    print(f'audio seg{i}: oracle-vs-prod {acos(o, p, i):.4f}  oracle-vs-direct {acos(o, d, i):.4f}')

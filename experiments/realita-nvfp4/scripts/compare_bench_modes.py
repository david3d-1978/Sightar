# compare bench outputs of sage vs sage_int8 modes
from _bootstrap import OUTPUTS
import torch
a = torch.load(str(OUTPUTS / "gen_bench_sage.pt"))
b = torch.load(str(OUTPUTS / "gen_bench_sageint8.pt"))
for key in ('video', 'audio'):
    x, y = a[key].float(), b[key].float()
    diff = (x - y).abs()
    rel = (diff.max() / x.abs().max()).item()
    mean_rel = (diff.mean() / x.abs().mean()).item()
    cos = torch.nn.functional.cosine_similarity(x.flatten(), y.flatten(), dim=0).item()
    print(f'{key}: max_relerr {rel*100:.2f}% mean_relerr {mean_rel*100:.2f}% cosine {cos:.4f} shape {tuple(x.shape)}')

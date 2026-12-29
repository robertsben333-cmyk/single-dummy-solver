# how fast is a small transformer with PyTorch from Termux, and which way of calling it is fastest? Random numbers only.
import torch, time, torch.nn as nn, torch.nn.functional as F, os, math
print(torch.__version__, 'threads', torch.get_num_threads(), 'cpus', os.cpu_count()); print(torch.__config__.show()); print(torch.__config__.parallel_info()[:900]); print('mkldnn', torch.backends.mkldnn.is_available(), torch.backends.cpu.get_capability())
torch.manual_seed(1); d = 512
def enc(dt=torch.float32): torch.manual_seed(1); return nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 8, 4 * d, .1, batch_first=True, norm_first=True), 8, enable_nested_tensor=False).eval().to(dt)
E = enc(); x = torch.randn(1024, 5, d)
def T(n, f, k=2):
    try:
        with torch.no_grad():
            f(); t = time.time()
            for _ in range(k): r = f()
        print(f'{n:44s} {(time.time() - t) / k:7.3f} s', flush=True); return r
    except Exception as e: print(n, 'ERR', str(e)[:150], flush=True)
r0 = T('as now, 1024 at once', lambda: E(x))
A = torch.randn(5120, 512); B = torch.randn(512, 2048)
T('mm 5120x512x2048', lambda: A @ B, 5); T('F.linear same', lambda: F.linear(A, B.T), 5)
q = torch.randn(8192, 5, 64); T('bmm 8192 x 5x64x5', lambda: q @ q.transpose(1, 2), 5); p = torch.randn(8192, 5, 5); T('bmm 8192 x 5x5x64', lambda: p @ q, 5)
u = torch.randn(1024, 5, 2048); T('gelu', lambda: F.gelu(u), 5); T('relu', lambda: F.relu(u), 5); T('softmax', lambda: p.softmax(-1), 5); T('layernorm', lambda: F.layer_norm(x, (512,)), 5)
def own(x, E=E, h=8):
    n, L, _ = x.shape
    for l in E.layers:
        a = l.self_attn; y = l.norm1(x); Q, K, V = F.linear(y, a.in_proj_weight, a.in_proj_bias).view(n, L, 3, h, d // h).permute(2, 0, 3, 1, 4).unbind(0)
        w = torch.einsum('nhid,nhjd->nhij', Q, K) / math.sqrt(d // h); w = w.softmax(-1); z = (w.unsqueeze(-1) * V.unsqueeze(2)).sum(3)
        x = x + F.linear(z.transpose(1, 2).reshape(n, L, d), a.out_proj.weight, a.out_proj.bias); x = x + l.linear2(l.activation(l.linear1(l.norm2(x))))
    return x
def cut(f, b): return lambda: torch.cat([f(x[i:i + b]) for i in range(0, len(x), b)])
def diff(r): return None if r is None or r0 is None else float((r.float() - r0).abs().max())
print(diff(T('written out', lambda: own(x))))
for b in (512, 256, 128, 64, 32): T(f'as now, {b} at once', cut(E, b))
for b in (256, 64): T(f'written out, {b} at once', cut(own, b))
torch.backends.mha.set_fastpath_enabled(False); print(diff(T('without the fast path (sdpa)', lambda: E(x)))); torch.backends.mha.set_fastpath_enabled(True)
for dt in (torch.float16, torch.bfloat16): M = enc(dt); y = x.to(dt); print(dt, diff(T(f'{dt}, 1024 at once', lambda: M(y), 1)))
for n in (1, 2, 4):
    torch.set_num_threads(n); T(f'as now with {n} threads', lambda: E(x), 1); T(f'mm with {n} threads', lambda: A @ B, 3)
# 2

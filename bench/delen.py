"""Only on a phone: the large nets go over the cores in pieces, one core a piece.

PyTorch from Termux multiplies matrices on one core. An OpenBLAS with threads of its own is as fast on a quiet computer (29 December 2026: 3.4 times one core, with four),
but its threads wait for each other without giving their core away: as soon as something else runs, and on a phone something always does, the robots stood still for minutes.
Here a net that gets many hands at once works through them in pieces; a core that is slow or busy does fewer of them. The numbers of a hand do not depend on the hands beside it."""
import os, threading
import torch, torch.nn as nn
N = max(1, int(os.environ.get('OMP_NUM_THREADS') or 1)); IN = threading.local(); EX = [None]; ROWS, WORK = 32, 3e7
def pool():
    if EX[0] is None:
        from concurrent.futures import ThreadPoolExecutor
        def start(): torch.set_num_threads(1); IN.on = True
        was = torch.get_num_threads(); ex = ThreadPoolExecutor(N, 'delen', initializer=start); up = threading.Barrier(N); list(ex.map(lambda _: up.wait(), range(N))); torch.set_num_threads(was); EX[0] = ex          # torch gives a new thread the number that was set last (snel.Blocks)
    return EX[0]
LOCK = threading.Lock()
def pieces(f, n, k):
    """f(from, to) for n rows in pieces of k"""
    with LOCK: ex = pool()
    inf, grad = torch.is_inference_mode_enabled(), torch.is_grad_enabled()
    def one(i):
        with torch.inference_mode(inf), torch.set_grad_enabled(grad and not inf): return f(i, min(n, i + k))
    return torch.cat([x.result() for x in [ex.submit(one, i) for i in range(0, n, k)]])
def size(n, least): return max(least, -(-n // (3 * N)))
def on():
    if N < 2 or getattr(nn.Linear.forward, 'delen', False): return
    enc, lin = nn.TransformerEncoder.forward, nn.Linear.forward
    def encoder(s, src, mask=None, src_key_padding_mask=None, is_causal=None):
        n = len(src)
        if getattr(IN, 'on', False) or n < 2 * ROWS or not s.layers[0].self_attn.batch_first or s.training: return enc(s, src, mask, src_key_padding_mask, is_causal)
        m = src_key_padding_mask; return pieces(lambda a, b: enc(s, src[a:b], mask, None if m is None else m[a:b], is_causal), n, size(n, ROWS))
    def linear(s, x):
        n = len(x) if x.dim() > 1 else 0
        if getattr(IN, 'on', False) or n < 2 * N or x.numel() * s.out_features < WORK: return lin(s, x)
        return pieces(lambda a, b: lin(s, x[a:b]), n, -(-n // N))
    linear.delen = True; nn.TransformerEncoder.forward = encoder; nn.Linear.forward = linear

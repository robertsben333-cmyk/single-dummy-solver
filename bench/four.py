# small nets in blocks, one block to a thread, against one block after the other; n = threads of BLAS and torch
import os, sys, time
n = sys.argv[1]; os.environ.update(OMP_NUM_THREADS=n, OPENBLAS_NUM_THREADS=n, KMP_BLOCKTIME='1', OPENBLAS_THREAD_TIMEOUT=sys.argv[2])
import ctypes, threading, numpy as np, torch, torch.nn as nn
from concurrent.futures import ThreadPoolExecutor
L = sorted({l.split()[-1] for l in open('/proc/self/maps') if 'openblas' in l}); B = ctypes.CDLL(L[0]); B.openblas_get_corename.restype = ctypes.c_char_p; print('== threads', n, 'timeout', sys.argv[2], B.openblas_get_corename())
d = 128; torch.manual_seed(1); N = int(n)
a = nn.Sequential(nn.Linear(28, d), nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 3 * d)); b = nn.Sequential(nn.GELU(), nn.Linear(3 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 14))
X = torch.randn(40 * 512, 4, 28)
def block(i):
    with torch.inference_mode(): return b(a(X[i:i + 512])).softmax(-1)
I = range(0, len(X), 512)
def T(name, f):
    f(); c = time.process_time(); t = time.time(); f(); f(); t = time.time() - t; print(f'{name:44s} {t / 2:7.3f} s  cores {(time.process_time() - c) / t:.1f}', flush=True)
T('one after the other', lambda: [block(i) for i in I])
if N > 1:
    P = ThreadPoolExecutor(N, initializer=lambda: torch.set_num_threads(1)); e = threading.Barrier(N); list(P.map(lambda _: e.wait(), range(N))); torch.set_num_threads(N)
    T('a block a thread, BLAS as it is', lambda: list(P.map(block, I)))
    B.openblas_set_num_threads(1); T('a block a thread, BLAS on one', lambda: list(P.map(block, I))); B.openblas_set_num_threads(N)
s, w = torch.randn(300, 256), torch.randn(256, 1024); s1 = torch.randn(4, 256)
T('300 small steps', lambda: [torch.tanh(s @ w).sum() for _ in range(300)]); T('3000 tiny steps', lambda: [torch.tanh(s1 @ w).sum() for _ in range(3000)])
g = nn.LSTM(256, 128, 3).eval(); y = torch.randn(8, 200, 256)
with torch.no_grad(): T('lstm', lambda: [g(y) for _ in range(30)])

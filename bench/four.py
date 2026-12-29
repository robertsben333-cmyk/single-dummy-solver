# the same net as in bench.py, as an app would call it: a number of threads, from the main thread or from another one
import os, sys, time
how, n = sys.argv[1], sys.argv[2]
if n != '0': os.environ.update(OMP_NUM_THREADS=n, OPENBLAS_NUM_THREADS=n, KMP_BLOCKTIME='1', OPENBLAS_THREAD_TIMEOUT='16')
import ctypes, threading, glob, numpy as np, torch
L = [l.split()[-1] for l in open('/proc/self/maps') if 'openblas' in l]; l = ctypes.CDLL(sorted(set(L))[0]); l.openblas_get_config.restype = l.openblas_get_corename.restype = ctypes.c_char_p
print('==', how, n, sorted(set(L)), l.openblas_get_corename(), 'openblas', l.openblas_get_num_threads(), 'torch', torch.get_num_threads(), torch.backends.cpu.get_cpu_capability())
torch.manual_seed(1); d = 512
E = torch.nn.TransformerEncoder(torch.nn.TransformerEncoderLayer(d, 8, 2048, 0., 'gelu', batch_first=True, norm_first=True), 8).eval(); F = torch.nn.TransformerEncoder(torch.nn.TransformerEncoderLayer(d, 8, 2048, 0., 'gelu', batch_first=True), 8).eval()
x = torch.randn(1024, 5, d); a, b = torch.randn(5120, d), torch.randn(d, 2048)
def T(name, f):
    f(); c = time.process_time(); t = time.time(); f(); t = time.time() - t; print(f'{name:40s} {t:7.3f} s  cores {(time.process_time() - c) / t:.1f}', flush=True)
def go():
    with torch.no_grad():
        T('norm first', lambda: E(x)); T('norm last, fast path', lambda: F(x)); T('mm', lambda: [a @ b for _ in range(5)]); q = np.random.rand(3000, 3000).astype(np.float32); T('numpy', lambda: q @ q)
        G = torch.nn.functional.gelu; y = torch.randn(5120, 2048); T('gelu', lambda: [G(y) for _ in range(5)])
if how == 'main': go()
else:
    threading.stack_size(16 << 20); t = threading.Thread(target=go); t.start(); t.join()

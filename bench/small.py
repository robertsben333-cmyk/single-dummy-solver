import re
t = open('/b/bench.py').read(); i = t.index("print(torch.__version__"); j = t.index("torch.manual_seed(1); d = 512"); t = t[:i] + t[j:]; t = t[:t.index("q = torch.randn(8192")]
exec(t); T('256 at once', lambda: torch.cat([E(x[i:i + 256]) for i in range(0, 1024, 256)]))
s = torch.randn(300, 256); w = torch.randn(256, 1024)
def lots():
    for _ in range(300): torch.tanh(s @ w).sum()
T('300 small steps', lots)
from concurrent.futures import ThreadPoolExecutor
P = ThreadPoolExecutor(4)
T('four threads at a time', lambda: list(P.map(lambda i: E(x[i:i + 256]), range(0, 1024, 256))))

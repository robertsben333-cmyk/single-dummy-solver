import os,sys,time; os.environ['OMP_NUM_THREADS']='4'; sys.path.insert(0,'/b')
import torch,torch.nn as nn, delen
torch.manual_seed(1); T=nn.TransformerEncoder(nn.TransformerEncoderLayer(512,8,2048,.1,batch_first=True,norm_first=True),8,enable_nested_tensor=False).eval(); L=nn.Linear(512,2048)
x=torch.randn(2048,5,512); m=torch.rand(2048,5)<.2; m[:,0]=False; torch.set_num_threads(int(os.environ.get("TT","4")))
def run():
    t=time.time()
    with torch.inference_mode(): a=T(x),T(x[:700],src_key_padding_mask=m[:700]),L(x)
    return a,time.time()-t
run(); A,t0=run(); delen.on(); run(); B_,t1=run(); print(t0,t1,[(a-b).abs().max().item() for a,b in zip(A,B_)])

import threading
P=lambda: [sum(i*i for i in range(10**5)) for _ in range(300)]
busy=[__import__('subprocess').Popen([sys.executable,'-c','while 1: pass']) for _ in range(2)]; time.sleep(1); print('two other programs busy', run()[1]); [b.kill() for b in busy]

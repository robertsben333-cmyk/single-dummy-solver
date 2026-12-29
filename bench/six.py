import os,sys,time; os.environ['OMP_NUM_THREADS']='4'; sys.path.insert(0,'/b')
import torch,torch.nn as nn, delen
torch.manual_seed(1); T=nn.TransformerEncoder(nn.TransformerEncoderLayer(512,8,2048,.1,batch_first=True,norm_first=True),8,enable_nested_tensor=False).eval(); x=torch.randn(2048,5,512); y=torch.randn(2048,512); L=nn.Linear(512,2048)
def t(n,f):
    with torch.inference_mode():
        f(); c=time.process_time(); a=time.time(); f(); a=time.time()-a; print(f'{n:30s} {a:7.3f} s cores {(time.process_time()-c)/a:.1f}',flush=True)
t('whole',lambda:T(x)); torch.set_num_threads(1); t('whole, one thread',lambda:T(x)); torch.set_num_threads(4); enc=nn.TransformerEncoder.forward; delen.on()
for N in (1,2,3,4):
    delen.N=N; delen.EX[0]=None
    for k in (32,64,128,256,512):
        delen.size=lambda n,l,k=k:k; t(f'{N} threads, pieces of {k}',lambda:T(x))

"""Tiny CPU-only semantic checks. No DiT weights or GPU runtime are loaded."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='1'
import torch
from lcsb_runtime import LCSB

torch.set_num_threads(1)
class Block(torch.nn.Module):
 def __init__(self):
  super().__init__();self.w=torch.nn.Parameter(torch.tensor(0.2))
 def forward(self,hidden_states,encoder_hidden_states,temb=None):
  return encoder_hidden_states+self.w*hidden_states,hidden_states+self.w*encoder_hidden_states
class Model(torch.nn.Module):
 def __init__(self):
  super().__init__();self.blocks=torch.nn.ModuleList([Block() for _ in range(4)])
 def forward(self,h,c):
  for b in self.blocks:c,h=b(h,c)
  return h.sum()+c.sum()
m=Model();names=[f'blocks.{i}' for i in range(4)]
control=LCSB(m,names,.5,1,1042)
opt=torch.optim.AdamW(m.parameters(),lr=.01)
h=torch.ones(2,requires_grad=True);c=torch.full((2,),2.,requires_grad=True)
reference=m(h,c).detach()
assert control.begin(1)==[]
assert torch.equal(m(h,c).detach(),reference)
m(h,c).backward();assert control.finish_backward()==0
opt.step();opt.zero_grad(set_to_none=True)
reference=m(h,c).detach();mask=control.begin(2)
assert len(mask)==2 and torch.equal(m(h,c).detach(),reference)
m(h,c).backward();zeroed=control.finish_backward();assert zeroed==2
for name in mask:assert torch.equal(m.get_submodule(name).w.grad,torch.tensor(0.))
before={n:m.get_submodule(n).w.detach().clone() for n in mask}
opt.step()
assert all(not torch.equal(before[n],m.get_submodule(n).w.detach()) for n in mask)
control.close()
# Isolate stream identity and ensure no gradients reach bypassed weights.
b=Model();ctl=LCSB(b,names,.5,0,1042);ctl.begin(1)
name=next(iter(ctl.skipped));x=torch.ones(2,requires_grad=True);y=torch.ones(2,requires_grad=True)
a,z=b.get_submodule(name)(x,y);(3*a.sum()+2*z.sum()).backward()
assert torch.equal(x.grad,torch.full((2,),2.)) and torch.equal(y.grad,torch.full((2,),3.))
assert b.get_submodule(name).w.grad is None
ctl.close()
# Selection independent of external RNG; ceil selection counts.
a=LCSB(Model(),names,.3,0,42);b=LCSB(Model(),names,.3,0,42)
for step in range(1,10):assert a.begin(step)==b.begin(step) and len(a.skipped)==2
a.close();b.close()
print('PASS: CPU forward identity, stream gradients, skipped gradients, momentum update, warmup, deterministic masks.')

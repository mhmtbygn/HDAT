"""Small exhaustive checks of revised theorem conditions, not cipher security tests."""
from itertools import product
import numpy as np

def test_pointwise_and_single_chain():
 for a,b,k1,k2 in product(range(4),repeat=4):
  x=np.array([a,b]); q=x.copy(); q[0]^=1
  def chain(v):
   c0=int(v[0])^k1; return np.array([c0,int(v[1])^k2^c0])
  assert np.count_nonzero((x^np.array([k1,k2]))!=(q^np.array([k1,k2])))==1
  assert np.count_nonzero(chain(x)!=chain(q))==2

def test_composition_cancellation():
 def f(x):return (x[0],x[0]^x[1])
 for x in product(range(4),repeat=2):
  assert f(f(x))==x
  q=(x[0]^1,x[1]); assert f(f(x))[1]==f(f(q))[1]

def test_tv_bound():
 # Injective digest-to-mask mapping need not give uniform bytes.
 p=np.array([.5,.5,0,0]); u=np.ones(4)/4
 assert np.isclose(1-p@p,.5) and np.isclose(1-u@u,.75)
 joint=np.outer(p,p); ideal=np.outer(u,u); tv=np.abs(joint-ideal).sum()/2
 assert abs((1-p@p)-(1-u@u))<=tv

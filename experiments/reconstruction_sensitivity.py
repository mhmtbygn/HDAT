"""E21: paired, targeted S12 reconstruction sensitivity; alternatives are not author code."""
from pathlib import Path
import sys, hashlib, math
import numpy as np,pandas as pd
from skimage import data,color,transform
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hdat import ciphers as C,metrics as M

def all_stats(P):
 m=np.asarray(P,float).ravel(); sd=m.std() or 1.; kx=m.mean()/255; ky=1/(1+math.exp(-float(((m-m.mean())**3).mean()/sd**3))); kw=1/(1+math.exp(-float(((m-m.mean())**4).mean()/sd**4-3))); return np.array([kx,ky,(kx+ky)/2,kw])
class WholeImage(C.S12):
 name='S12_whole_image'; stats=staticmethod(all_stats)
class Nucleotide(C.S12):
 name='S12_per_nucleotide'
 def encrypt(self,P,src,dig):
  H,W=P.shape; L=H*W
  assert src.chaotic
  r=src.raw(4*L); q=lambda v,m: np.mod(np.floor(np.nan_to_num(1e8*np.abs(v),posinf=0.0)),m).astype(np.int64)
  perm=np.argsort(r[:L,0],kind='stable'); R=q(r[:L,2],8); F=q(r[:L,3],2); Kd=q(r[:,4],4).reshape(4,L).T
  x=np.asarray(P,np.int64).ravel()[C.zigzag_rect(H,W)][perm]; E=C.AR_ENC[R[:,None],C.sym4(x)]; E=np.where(F[:,None]==1,C.AR_COMP[E],E)
  return C.unsym4(C.AR_DEC[R[:,None],E^Kd]).reshape(H,W).astype(np.uint8)
def main():
 rng=np.random.default_rng(21021);rows=[]
 for nm in ['camera','coins','astronaut']:
  im=getattr(data,nm)(); im=color.rgb2gray(im) if im.ndim==3 else im.astype(float)/255; P=np.round(transform.resize(im,(64,64),anti_aliasing=True)*255).astype(np.uint8)
  for k in range(2):
   key=hashlib.sha512(f'E21-key-{k}'.encode()).digest(); perts=[]
   for j in range(4):
    i=int(rng.integers(P.size));b=int(rng.integers(8));Q=P.copy();Q.flat[i]^=1<<b;perts.append((i,b,Q))
   for label,typ in [('baseline_otsu_one_base',C.S12),('whole_image_one_base',WholeImage),('otsu_four_bases',Nucleotide)]:
    for cfg in ['full','frozen']:
     C.clear_cache(); sc=typ(); a=C.run(sc,cfg,P,key,P_base=P)[0]
     for j,(i,b,Q) in enumerate(perts):
      c=C.run(sc,cfg,Q,key,P_base=P)[0];rows.append(dict(variant=label,config=cfg,image=nm,key=k,pert=j,index=i,bit=b,npcr_percent=M.npcr_byte(a,c)*100,uaci_percent=M.uaci(a,c)*100,entropy=M.shannon_entropy(a)))
 df=pd.DataFrame(rows);assert len(df)==144;df.to_csv(ROOT/'results/E21_s12_sensitivity.csv',index=False);s=df.groupby(['variant','config']).agg(n=('npcr_percent','size'),npcr_percent=('npcr_percent','mean'),uaci_percent=('uaci_percent','mean'),entropy=('entropy','mean')).reset_index();s.to_csv(ROOT/'tables/T_E21_s12_sensitivity.csv',index=False);print(s.to_string(index=False))
if __name__=='__main__':main()

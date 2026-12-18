"""Verify the archived experiment design, summaries and rule outputs; no new encryption runs."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
from hdat.certificates import issue
ROOT=Path(__file__).resolve().parent
R=ROOT/'results'; T=ROOT/'tables'

def main():
    raw=pd.concat([pd.read_csv(f) for f in sorted(R.glob('E1_ablation_*.csv'))],ignore_index=True)
    assert len(raw)==15120
    assert raw.scheme.nunique()==14 and raw.config.nunique()==9 and raw.image.nunique()==30
    assert not raw.duplicated(['scheme','config','image','key','pert']).any()
    assert (raw.groupby(['scheme','config']).size()==120).all()
    assert (raw.groupby(['scheme','config','image']).size()==4).all()
    assert raw[['npcr_byte','npcr_pixel','uaci','bhd','msb_dis']].apply(lambda x:x.between(0,1).all()).all()
    # Independently recompute raw means and compare with every archived E1 NPCR/UACI summary.
    means=raw.groupby(['scheme','config'])[['npcr_byte','uaci']].mean().stack().rename('raw_mean').reset_index().rename(columns={'level_2':'metric'})
    summary=pd.read_csv(T/'T_E1_ablation_summary.csv'); summary=summary[summary.metric.isin(['npcr_byte','uaci'])]
    z=means.merge(summary,on=['scheme','config','metric'],validate='one_to_one')
    assert len(z)==252 and np.allclose(z.raw_mean,z['mean'],atol=1e-12,rtol=0)
    # Matched perturbations: every configuration of a scheme flips the same bit at the same position.
    pos=raw.groupby(['scheme','image','key','pert'])[['bit','row','col','channel']].nunique()
    assert (pos==1).all().all()
    # The test images are fixed: the raw digests agree with the manifest.
    from hdat.data import load_images
    load_images()  # raises if a raw source image differs from data/test_images_manifest.json
    print('PASS E1: 15,120 unique matched records; 252 raw means agree with tables; perturbations identical across configurations')
    # Regenerate rule outputs in memory, do not overwrite the archive.
    original=json.loads((R/'certificates.json').read_text())
    fresh=json.loads(json.dumps(issue(str(ROOT)),default=float))
    assert len(fresh)==126 and len({(x['scheme'],x['certificate']) for x in fresh})==126
    assert json.dumps(original,sort_keys=True)==json.dumps(fresh,sort_keys=True)
    mat=pd.read_csv(T/'T_certificate_matrix.csv',index_col=0)
    assert all(mat.loc[c['certificate'],c['scheme']]==c['status'] for c in fresh)
    print('PASS certificates: 126 regenerated records and matrix agree with archived evidence')
    r=pd.read_csv(R/'E23_reference_summary.csv'); r=r[r.deterministic]; y=r.L1_intrinsic_diffusion.astype(bool)
    assert len(r)==19 and y.sum()==5
    lo=r.loc[~y,'npcr_frozen'].max(); hi=r.loc[y,'npcr_frozen'].min()
    rows=[]
    for threshold in [.90,.93,.95,.98,.99,.995292169004512,.997,.999]:
        pred=r.npcr_frozen>=threshold
        rows.append(dict(threshold_percent=100*threshold,TP=int((pred&y).sum()),FP=int((pred&~y).sum()),TN=int((~pred&~y).sum()),FN=int((~pred&y).sum())))
    expected=pd.read_csv(T/'T_E23_threshold_robustness.csv')
    pd.testing.assert_frame_equal(pd.DataFrame(rows),expected,check_dtype=False,atol=1e-12)
    print(f'PASS E23: all 19 reference labels separated for threshold in ({100*lo:.8f}%, {100*hi:.8f}%] (descriptive only)')

if __name__=='__main__':main()

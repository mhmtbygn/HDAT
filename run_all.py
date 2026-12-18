"""Reproduce E1–E25 in a NEW workspace, never modifying the submitted archive.
E17 requires the external S8 reference archive; otherwise it is retained and explicitly
marked as archived-only in reproduction_status.json. The full run is CPU intensive.
"""
import argparse, json, shutil, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
ALL = ','.join(f'S{i}' for i in range(1, 15))
STAGES = [[f'E{i}', '--schemes', ALL] if i in (1,2,3,4,5,16) else [f'E{i}']
          for i in [*range(1,17),18,19]]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True, help='New, nonexistent directory outside the submitted package')
    p.add_argument('--s8-reference', type=Path, help='Extracted S8 authors’ code (Zenodo v6)')
    a = p.parse_args(); dest = a.output.resolve()
    if dest == ROOT or ROOT in dest.parents or dest.exists():
        p.error('--output must be a new directory outside the source package')
    ref = a.s8_reference.resolve() if a.s8_reference else None
    if ref and not all((ref / n).is_file() for n in ('dnachaos.py','lscm.c')):
        p.error('--s8-reference must contain dnachaos.py and lscm.c')
    shutil.copytree(ROOT, dest, ignore=shutil.ignore_patterns('__pycache__','.pytest_cache','*.pyc','*.so','SHA256SUMS.txt'))
    status = {}; record = dest / 'reproduction_status.json'
    def save(): record.write_text(json.dumps(status, indent=2)+'\n')
    def run(label, *args):
        status[label] = 'running'; save()
        try: subprocess.run([sys.executable, *args], cwd=dest, check=True)
        except BaseException: status[label] = 'failed or interrupted'; save(); raise
        status[label] = 'rerun completed'; save()
    # Preserve only the independently archived E17 result if no reference is available.
    for f in (dest / 'results').glob('E[0-9]*'):
        if f.is_file() and (f.name != 'E17_s8_reference.json' or ref): f.unlink()
    for f in (dest / 'tables').glob('*.csv'): f.unlink()
    for f in (dest / 'results').glob('*.json'):
        if f.name in ('summary.json','certificates.json','fig3_influence_fractions.json'): f.unlink()
    status['E17'] = 'pending' if ref else 'archived only; external reference not supplied'; save()
    for st in STAGES: run(st[0], 'experiments/run_experiments.py', *st)
    if ref: run('E17','experiments/check_s8_reference.py',str(ref))
    run('summary','experiments/analyse.py')
    for label, script in [('E20','revision_analysis'),('E21','reconstruction_sensitivity'),('E22','nist_known_answer'),('E23','reference_calibration'),('E24','published_ablation_check')]:
        run(label,f'experiments/{script}.py')
    run('E9b','experiments/state_bounds.py')
    run('mechanisms','experiments/collect_mechanisms.py')
    run('certificates','-c',"from hdat import certificates as c; c.write('.')")
    for s in ('S8','S9','S10','S12','S14'): run('E25','experiments/key_robustness.py',s)
    run('E25','experiments/key_robustness.py','--summary')
    run('threshold_scope','experiments/threshold_scope.py')
    run('summary_tables','experiments/summary_tables.py')
    run('heldout','experiments/heldout_audit.py')
    run('figures','experiments/make_figures.py')
    run('paper_values','experiments/paper_values.py')
    run('supp_values','experiments/supp_values.py')
    # Reruns using OS randomness are not expected to match the archived numbers exactly.
    print('Reproduction status:', record)

if __name__ == '__main__': main()

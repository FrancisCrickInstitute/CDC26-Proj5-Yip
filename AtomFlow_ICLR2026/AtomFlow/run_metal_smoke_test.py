"""Reproduce synthetic preparation, 20 adapter updates and checkpoint inference.

This validates software execution. It does not create experimental training data
or establish that the generated protein binds the ligand.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent


def run(command, log):
    with log.open('w',encoding='utf-8') as stream:
        process=subprocess.Popen([sys.executable,'-u',*map(str,command)],cwd=HERE,
                                 stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,
                                 encoding='utf-8',errors='replace')
        for line in process.stdout:
            print(line,end='',flush=True);stream.write(line);stream.flush()
        if process.wait()!=0:
            raise RuntimeError(f'Smoke stage failed; see {log}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--full-generation',action='store_true')
    args=p.parse_args()
    out=Path(args.out).resolve()
    if out.exists():
        p.error('Refusing to overwrite an existing smoke directory.')
    if not (HERE/'checkpoint/atomflow.pt').exists():
        p.error('The original checkpoint must exist at checkpoint/atomflow.pt.')
    # Reuse the explicit synthetic fixture used by the unit tests.
    sys.path.insert(0,str(HERE/'tests'))
    from test_metal_extension import make_fixture
    from prepare_metal_dataset import prepare
    out.mkdir(parents=True)
    make_fixture(out/'fixture')
    prepare(out/'fixture/complex.pdb',out/'fixture/ligand.sdf',out/'fixture/map.json',
            out/'prepared',out/'fixture/annotations.json',source_kind='synthetic')
    manifest=dict(version=1,records=[dict(id='synthetic_fixture',path='prepared',split='train',group='synthetic_fixture')])
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    run([HERE/'train_metal_adapter.py','--manifest',out/'manifest.json','--out',out/'training',
         '--smoke-test','--steps','20','--eval-every','10','--lr','0.001','--seed','42','--device',args.device],out/'training.log')
    run([HERE/'run_metal_design.py','--checkpoint',out/'training/last.pt',
         '--ligand-file',out/'fixture/ligand.sdf','--annotations',out/'fixture/annotations.json',
         '--ligand-mode','joint','--length','100','--seed','42',
         '--sampling-steps','100' if args.full_generation else '3','--max-attempts','1',
         '--device',args.device,'--out',out/'generation/design.pdb'],out/'generation.log')
    summary=json.loads((out/'training/summary.json').read_text())
    metadata=json.loads((out/'generation/design.pdb.json').read_text())
    if not summary['completed'] or metadata['checkpoint_purpose']!='smoke_test_only':
        raise RuntimeError('Unexpected smoke checkpoint status.')
    print(f'Synthetic software smoke test completed: {out}')


if __name__=='__main__':
    main()

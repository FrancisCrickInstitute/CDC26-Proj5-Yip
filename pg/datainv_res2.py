import re
import pandas as pd
from pathlib import Path
P = Path('/nemo/project/proj-datachallenge/2026/proj5-yip/data/processed')
ft = pd.read_csv(P/'finetune/manifest.csv', low_memory=False)
scm = pd.read_csv(P/'pretrain/scope_manifest.csv', low_memory=False)
pb = pd.read_csv(P/'pretrain/pdbbind.csv', low_memory=False)

print('== finetune resolution sentinels ==')
print('total rows', len(ft))
for lab, m in [('< 0', ft.resolution < 0), ('== -1.0', ft.resolution == -1.0),
               ('== 0', ft.resolution == 0), ('(0,3]', (ft.resolution > 0) & (ft.resolution <= 3)),
               ('> 3', ft.resolution > 3), ('> 10', ft.resolution > 10)]:
    print(f'  {lab:10s} {int(m.sum()):6d}')
print('distinct values <=0 :', sorted(ft.loc[ft.resolution <= 0, 'resolution'].unique())[:10])
print('top 8 largest resolutions:', sorted(ft.resolution.unique())[-8:])
neg = ft[ft.resolution < 0]
print('rows with resolution<0 by tier:', neg.tier.value_counts().to_dict())
print('rows with resolution<0 by split:', neg.split.value_counts().to_dict())
use = ft[(ft.fits_512==True) & (ft.lig_complete==True) & (ft.resolution<=3.0)]
print('usable rows total:', len(use), ' of which resolution<0:', int((use.resolution<0).sum()))
print('usable with res<0 by tier x split:')
u2 = use[use.resolution<0]
if len(u2):
    print(pd.crosstab(u2.tier, u2.split).to_string())
print('usable if sentinel excluded (0 < res <= 3):',
      len(ft[(ft.fits_512==True)&(ft.lig_complete==True)&(ft.resolution>0)&(ft.resolution<=3.0)]))
print('  by tier x split:')
u3 = ft[(ft.fits_512==True)&(ft.lig_complete==True)&(ft.resolution>0)&(ft.resolution<=3.0)]
print(pd.crosstab(u3.tier, u3.split, margins=True).to_string())

print()
print('== scope_manifest read_error aggregate ==')
st = scm.status.astype(str)
re_mask = st.str.startswith('read_error')
print('ok:', int((st=='ok').sum()), ' length_filtered:', int((st=='length_filtered').sum()),
      ' read_error rows:', int(re_mask.sum()), ' total:', len(scm))
pdbs = st[re_mask].str.extract(r'/([0-9a-z]{4})\.cif\.gz')[0]
print('distinct missing PDB entries (scope):', pdbs.nunique())
print('distinct read_error messages:', st[re_mask].nunique())

print()
print('== pdbbind resolution NaN (NMR) ==')
print('NaN:', int(pb.resolution.isna().sum()))
print('NaN & fits_512:', int((pb.resolution.isna() & (pb.fits_512==True)).sum()))
print('NaN by split:', pb[pb.resolution.isna()].split.value_counts().to_dict())
print()
print('== tier A usable test: distinct clusters & pdb entries ==')
a = use[(use.tier=='A')]
print('tier A usable:', len(a), 'clusters:', a.cluster.nunique(), 'pdb entries:', a.pdb.nunique(),
      'comp_ids:', a.comp_id.nunique())
at = a[a.split=='test']
print('tier A usable TEST:', len(at), 'clusters:', at.cluster.nunique(), 'pdb:', at.pdb.nunique(),
      'comp_ids:', at.comp_id.nunique())
atm = at[at.a_subtype=='transition_metal_organometallic']
print('  of which transition_metal_organometallic:', len(atm), 'clusters:', atm.cluster.nunique(),
      'comp_ids:', atm.comp_id.nunique())
av = a[a.split=='val']
print('tier A usable VAL:', len(av), 'clusters:', av.cluster.nunique(), 'comp_ids:', av.comp_id.nunique())
print('DONE_R2')

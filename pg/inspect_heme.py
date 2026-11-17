"""What the data package actually encodes for a metal site, using haem as the example.

Prints, for one Fe-protoporphyrin (HEM) site: the bonds RDKit sees from the CCD, the
Fe-N distances, the Fe displacement from the porphyrin plane, and which protein atoms
coordinate the metal -- i.e. exactly the chemistry the current featurisation has to carry.
"""
import sys
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parent))
from atomflow.data import resolve_path, PROCESSED  # noqa: E402

RDLogger.DisableLog("rdApp.*")
site = sys.argv[1] if len(sys.argv) > 1 else "101m_HEM"

df = pd.read_csv(PROCESSED / "finetune/manifest.csv", low_memory=False)
r = df[df.site_id == site].iloc[0]
print(f"== {site}: tier {r.tier}, metals {r.metals}, {r.n_lig_heavy:.0f} heavy atoms, "
      f"{r.metal_protein_contacts:.0f} metal-protein contact(s), min dist {r.min_metal_protein_dist} A")

mol = Chem.MolFromMolFile(str(resolve_path(r.ligand_path)), sanitize=False, removeHs=False)
props = list(mol.GetPropNames())
names = (mol.GetProp("atom_names").split(",") if "atom_names" in props
         else [a.GetSymbol() + str(a.GetIdx()) for a in mol.GetAtoms()])
pos = mol.GetConformer().GetPositions()
fe = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "Fe"][0]
atom = mol.GetAtomWithIdx(fe)

print(f"\nSDF properties present: {props}")
print(f"Fe: degree {atom.GetDegree()}, formal charge {atom.GetFormalCharge()}, "
      f"aromatic {atom.GetIsAromatic()}, hybridisation {atom.GetHybridization()}")
print("bonds RDKit sees from the CCD:")
for b in atom.GetBonds():
    o = b.GetOtherAtomIdx(fe)
    d = np.linalg.norm(pos[fe] - pos[o])
    print(f"   Fe-{names[o]:<4s} ({mol.GetAtomWithIdx(o).GetSymbol():<2s})  "
          f"{str(b.GetBondType()):<8s} {d:.2f} A")

ns = [i for i, a in enumerate(mol.GetAtoms()) if a.GetSymbol() == "N"]
near_n = sorted(ns, key=lambda i: np.linalg.norm(pos[fe] - pos[i]))[:5]
print("nearest N atoms: " + ", ".join(
    f"{names[i]} {np.linalg.norm(pos[fe]-pos[i]):.2f}" for i in near_n))

P = np.array([pos[i] for i in ns if np.linalg.norm(pos[fe] - pos[i]) < 2.6])
if len(P) >= 3:
    c = P.mean(0)
    normal = np.linalg.svd(P - c)[2][2]
    print(f"porphyrin plane from {len(P)} pyrrole N; Fe sits "
          f"{abs((pos[fe]-c) @ normal):.2f} A out of that plane")

st = gemmi.read_structure(str(resolve_path(r.protein_path)))
st.remove_hydrogens()
near, cas = [], []
for ch in st[0]:
    for res in ch:
        for a in res:
            d = float(np.linalg.norm(np.array([a.pos.x, a.pos.y, a.pos.z]) - pos[fe]))
            label = f"{res.name}{res.seqid.num}"
            if d < 5.0:
                near.append((round(d, 2), label, a.name))
            if a.name == "CA":
                cas.append((round(d, 2), label))
print("\nprotein atoms within 5 A of Fe:")
for d, res, an in sorted(near)[:8]:
    print(f"   {d:5.2f} A  {res:<10s} {an}")
print("nearest residue CA (what the model actually tokenises):")
for d, res in sorted(cas)[:4]:
    print(f"   {d:5.2f} A  {res}")

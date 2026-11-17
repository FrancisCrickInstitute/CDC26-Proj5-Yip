"""Structure -> SiteRecord. Model-agnostic, human-reviewable, run once.

Design contract
---------------
1. OUTPUT IS CHEMISTRY, NOT TENSORS. A SiteRecord describes what is in the
   structure. It contains no feature decisions, so the featuriser can be
   rewritten without re-parsing a single mmCIF.
2. CURATION MAY REJECT. Unlike featurisation, this stage is allowed to refuse a
   record - but a rejection is written with the same schema plus a reason, so
   "how many did we drop and why" is answerable.
3. NOTHING IS PROMOTED SILENTLY. Protein contacts are emitted as candidates
   with status="candidate_only". Only a human may turn one into a label.
4. GEOMETRY IS A MEASUREMENT, NOT A LABEL. The full CShM vector over every
   candidate polyhedron is stored, so downstream code can use a soft target.
5. BARE IONS AND COMPLEXES SHARE ONE SCHEMA. A bare ion is simply a record whose
   ligand-internal donor count is zero. No separate code path.

    python curate.py --pdb-id 1CA2 --comp-id ZN  --out curated/1CA2_ZN
    python curate.py --pdb-id 1A6M --comp-id HEM --out curated/1A6M_HEM --emit-legacy
"""
from __future__ import annotations
import argparse, hashlib, itertools, json, sys, urllib.request
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from metal_geometry import classify, donor_angles, IDEAL     # noqa: E402

SCHEMA_VERSION = "SiteRecord/2"
RCSB_ASSEMBLY = "https://files.rcsb.org/download/{pid}-assembly{n}.cif"
RCSB_ENTRY    = "https://files.rcsb.org/download/{pid}.cif"
RCSB_LIGAND   = "https://files.rcsb.org/ligands/download/{comp}.cif"

LIGAND_DONOR_ELEMENTS  = {"N", "O", "S", "SE", "CL", "BR", "I", "F", "P"}
PROTEIN_DONOR_ELEMENTS = {"N", "O", "S", "SE"}
LIGAND_DONOR_CUTOFF    = 3.2
CANDIDATE_CUTOFF       = 3.5
B_FACTOR_SUSPECT       = 60.0      # a metal this disordered should not teach geometry
SYMMETRY_OCCUPANCIES   = {2: 0.50, 3: 0.33, 4: 0.25, 6: 0.17}
BITE_ANGLE_MIN         = 40.0      # below this, two "donors" are one eta-1 ligand
FIRST_SHELL_CUTOFF     = 2.8       # for the full-sphere geometry measurement


def _fetch(url, dest):
    dest = Path(dest)
    if not dest.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "AtomFlow-metalprep/1"})
        with urllib.request.urlopen(req, timeout=60) as r:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(r.read())
    blob = dest.read_bytes()
    return {"url": url, "path": str(dest), "sha256": hashlib.sha256(blob).hexdigest(),
            "bytes": len(blob), "downloaded_utc": datetime.now(timezone.utc).isoformat()}


def _fetch_structure(pid, assembly, cache):
    """Prefer the biological assembly; fall back to the entry and flag it.

    Structures live in the cache, never in the output directory: they are large,
    they are byte-identical on every re-run, and the SiteRecord already pins them
    by URL + sha256, so a copy beside the record adds nothing but repo weight.
    """
    cache = Path(cache); cache.mkdir(parents=True, exist_ok=True)
    try:
        return _fetch(RCSB_ASSEMBLY.format(pid=pid, n=assembly),
                      cache / f"{pid}-assembly{assembly}.cif"), []
    except Exception:
        return (_fetch(RCSB_ENTRY.format(pid=pid), cache / f"{pid}.cif"),
                ["NO_ASSEMBLY_FILE_used_asymmetric_unit"])


def _ccd_bonds(comp_id, cache):
    prov = _fetch(RCSB_LIGAND.format(comp=comp_id), Path(cache) / f"{comp_id}.cif")
    import gemmi
    block = gemmi.cif.read(str(Path(cache) / f"{comp_id}.cif")).sole_block()
    order = {"SING": 1, "DOUB": 2, "TRIP": 3, "AROM": 12}
    rows = block.find("_chem_comp_bond.", ["atom_id_1", "atom_id_2", "value_order"])
    return [(gemmi.cif.as_string(r[0]), gemmi.cif.as_string(r[1]),
             order.get(gemmi.cif.as_string(r[2]).upper(), 0)) for r in rows], prov


def apply_ccd_formal_charges(atoms, cache):
    """Copy explicit CCD formal charges, including zero; never infer oxidation state.

    Missing CCD values stay None. Reliability here means source-backed, not
    experimentally measured oxidation state or a charge estimate from geometry.
    """
    import gemmi
    tables = {}
    for comp in {a['resname'] for a in atoms}:
        path = Path(cache) / f'{comp}.cif'
        table = {}
        if path.exists():
            block = gemmi.cif.read(str(path)).sole_block()
            for r in block.find('_chem_comp_atom.', ['atom_id', 'charge']):
                value = gemmi.cif.as_string(r[1])
                if value not in ('', '?', '.'):
                    table[gemmi.cif.as_string(r[0])] = int(value)
        tables[comp] = table
    for a in atoms:
        value = tables[a['resname']].get(a['atom'])
        if value is not None and not a.get('formal_charge_reliable'):
            a['formal_charge'] = value
            a['formal_charge_reliable'] = True
            a['formal_charge_source'] = f"CCD:{a['resname']}:{a['atom']}:_chem_comp_atom.charge"
        a.setdefault('formal_charge', None)
        a.setdefault('formal_charge_reliable', False)
        a.setdefault('oxidation_state', None)


def _drop_eta1_duplicates(indices, xyz_of, mpos, same_endon_group=None):
    """Keep one donor per ligand arm.

    A bound dioxygen (1A6M) puts O1 at 1.81 A and O2 at 2.68 A from the iron, so a
    pure distance cut calls both of them donors and the resulting "L-M-L angle" of
    22.9 degrees changes the shape measure. This heuristic is restricted to
    atoms in the same OXY component. Other close-angle pairs are retained.
    """
    kept, dropped = list(indices), []
    if same_endon_group is None:
        return kept, dropped
    changed = True
    while changed and len(kept) > 1:
        changed = False
        for a, b in itertools.combinations(kept, 2):
            if not same_endon_group(a, b):
                continue
            va = np.asarray(xyz_of(a)) - mpos
            vb = np.asarray(xyz_of(b)) - mpos
            ang = np.degrees(np.arccos(np.clip(
                va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb)), -1, 1)))
            if ang < BITE_ANGLE_MIN:
                far = a if np.linalg.norm(va) > np.linalg.norm(vb) else b
                kept.remove(far); dropped.append((far, round(ang, 1)))
                changed = True
                break
    return kept, dropped


def _residue_class(res):
    """ligand_fragment | polymer | water. A metal complex is frequently deposited as
    several components (PT + NH3 + NH3), so CCD code alone cannot define membership."""
    import gemmi
    if res.is_water():
        return "water"
    info = gemmi.find_tabulated_residue(res.name)
    if info is not None and (info.is_amino_acid() or info.is_nucleic_acid()):
        return "polymer"
    return "ligand_fragment"


def _component_instances(st, comp_id, altloc):
    import gemmi
    out = []
    for chain in st[0]:
        for res in chain:
            if res.name != comp_id:
                continue
            atoms = [{"chain": chain.name, "resname": res.name, "resid": res.seqid.num,
                      "icode": res.seqid.icode.strip(), "atom": a.name,
                      "element": a.element.name.upper(),
                      "is_metal": bool(a.element.is_metal),
                      "xyz": [a.pos.x, a.pos.y, a.pos.z],
                      "occupancy": a.occ, "b_iso": a.b_iso}
                     for a in res
                     if a.altloc in ("\0", " ", "", altloc) and a.element.name != "H"]
            if atoms:
                out.append(atoms)
    return out


def curate(pdb_id, comp_id, out, assembly=1, altloc="A", cache="_rcsb_cache",
           structure_path=None, instance_index=None):
    import gemmi
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    pid, flags = pdb_id.upper(), []

    if structure_path is None:
        prov_struct, f0 = _fetch_structure(pid, assembly, cache)
    else:
        source = Path(structure_path).resolve()
        blob = source.read_bytes()
        prov_struct = {"url": source.as_uri(), "path": str(source),
                       "sha256": hashlib.sha256(blob).hexdigest(), "bytes": len(blob),
                       "source_kind": "user_supplied_structure"}
        f0 = ["LOCAL_INPUT_used_as_supplied_no_assembly_expansion"]
    flags += f0
    st = gemmi.read_structure(prov_struct["path"])
    st.setup_entities()
    if len(st) > 1:
        flags.append(f"MULTI_MODEL({len(st)})_used_first")

    def reject(reason):
        rec = {"schema_version": SCHEMA_VERSION, "record_id": f"{pid}_{comp_id}",
               "status": "rejected", "rejection_reason": reason,
               "pdb_id": pid, "comp_id": comp_id,
               "provenance": {"structure": prov_struct}, "qc_flags": flags}
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "site_record.json").write_text(json.dumps(rec, indent=2))
        print(f"REJECTED {pid}/{comp_id}: {reason}")
        return rec

    instances = _component_instances(st, comp_id, altloc)
    if not instances:
        return [reject(f"component {comp_id} absent from the selected structure")]
    selected = 0 if instance_index is None else instance_index
    if selected < 0 or selected >= len(instances):
        return [reject(f"instance index {selected} outside 0..{len(instances)-1}")]
    if len(instances) > 1:
        flags.append(f"MULTIPLE_INSTANCES({len(instances)})_used_index_{selected}")
    site = instances[selected]

    metals = [i for i, a in enumerate(site) if a["is_metal"]]
    if not metals:
        return [reject(f"no metal atom in component {comp_id}")]
    if len(metals) > 1:
        flags.append(f"POLYNUCLEAR_CLUSTER({len(metals)}_metals)")

    bonds, prov_ccd = _ccd_bonds(comp_id, cache)
    name_to_idx = {a["atom"]: i for i, a in enumerate(site)}
    edges = [{"i": name_to_idx[a1], "j": name_to_idx[a2],
              "order": o, "type": ("coord_ligand" if
                  site[name_to_idx[a1]]["is_metal"] != site[name_to_idx[a2]]["is_metal"]
                  else "covalent"), "provenance": "declared"}
             for a1, a2, o in bonds if a1 in name_to_idx and a2 in name_to_idx]
    if not edges and len(site) > 1:
        flags.append("NO_CCD_BONDS_MATCHED")

    base_site, base_edges, base_flags = [dict(a) for a in site], list(edges), list(flags)
    cluster_members = [{"index": i, "element": site[i]["element"], "atom": site[i]["atom"]}
                       for i in metals]
    records = []
    for rank, mi in enumerate(metals):
        multi = len(metals) > 1
        rec_id = f"{pid}_{comp_id}" + (f"_{site[mi]['atom']}" if multi else "")
        rec_dir = Path(out) / (site[mi]["atom"] if multi else "")
        cluster_meta = None
        if multi:
            cluster_meta = {"cluster_id": f"{pid}_{comp_id}", "size": len(metals),
                            "members": cluster_members, "this_metal_index": mi,
                            "note": "one record per metal; bridging donors appear in "
                                    "more than one record, linked by cluster_id."}

        flags = list(base_flags)
        site = [dict(a) for a in base_site]
        edges = [dict(e) for e in base_edges]
        mpos = np.array(site[mi]["xyz"])

        # --- absorb attached non-polymer fragments into the ligand ---------
        # 8BRC deposits cisplatin as PT + NH3 + NH3; membership is geometric, not by CCD code.
        ns = gemmi.NeighborSearch(st, 5.0).populate()
        mark = gemmi.Position(*mpos)
        own = {(a["chain"], a["resid"], a["icode"]) for a in site}
        absorbed = {}
        fragment_provenance = []
        for m in ns.find_atoms(mark, "\0", radius=LIGAND_DONOR_CUTOFF):
            cra = m.to_cra(st[0])
            if m.image_idx != 0 or cra.atom.occ <= 0 or cra.atom.pos.dist(mark) > LIGAND_DONOR_CUTOFF:
                continue  # only explicit Cartesian neighbours, never unexpanded symmetry images
            key = (cra.chain.name, cra.residue.seqid.num, cra.residue.seqid.icode.strip())
            if key in own or _residue_class(cra.residue) != "ligand_fragment":
                continue
            absorbed.setdefault(key, cra.residue)
        for key, res in absorbed.items():
            start = len(site)
            for a in res:
                if a.element.name == "H" or a.altloc not in ("\0", " ", "", altloc):
                    continue
                site.append({"chain": key[0], "resname": res.name, "resid": key[1],
                             "icode": key[2], "atom": a.name, "element": a.element.name.upper(),
                             "is_metal": bool(a.element.is_metal),
                             "xyz": [a.pos.x, a.pos.y, a.pos.z],
                             "occupancy": a.occ, "b_iso": a.b_iso})
            frag_bonds, frag_prov = _ccd_bonds(res.name, cache)
            fragment_provenance.append(frag_prov)
            lookup = {site[j]["atom"]: j for j in range(start, len(site))}
            for a1, a2, order in frag_bonds:
                if a1 in lookup and a2 in lookup:
                    i,j=lookup[a1],lookup[a2]
                    edges.append(dict(i=i, j=j, order=order,
                                      type="coord_ligand" if site[i]["is_metal"] != site[j]["is_metal"] else "covalent",
                                      provenance="declared", component=res.name))
            own.add(key)
        if absorbed:
            names = sorted({r.name for r in absorbed.values()})
            flags.append(f"LIGAND_SPLIT_absorbed({'+'.join(names)})")

        # --- quality of the metal itself ---------------------------------------
        mocc, mb = site[mi]["occupancy"], site[mi]["b_iso"]
        if mocc < 1.0:
            flags.append(f"PARTIAL_OCCUPANCY({mocc:.2f})")
            for n, target in SYMMETRY_OCCUPANCIES.items():
                if abs(mocc - target) < 0.03:
                    flags.append(f"OCCUPANCY_SUGGESTS_{n}FOLD_SYMMETRY_sphere_may_be_incomplete")
                    break
        if mb > B_FACTOR_SUSPECT:
            flags.append(f"HIGH_B_FACTOR({mb:.0f})")

        # --- ligand-internal donors --------------------------------------------
        lig_donors = [i for i, a in enumerate(site)
                      if i != mi and a["element"] in LIGAND_DONOR_ELEMENTS
                      and np.linalg.norm(np.array(a["xyz"]) - mpos) <= LIGAND_DONOR_CUTOFF]
        lig_donors, eta1 = _drop_eta1_duplicates(lig_donors, lambda i: site[i]["xyz"], mpos,
            lambda a,b: site[a]["resname"] == site[b]["resname"] == "OXY"
            and (site[a]["chain"], site[a]["resid"]) == (site[b]["chain"], site[b]["resid"]))
        if eta1:
            flags.append("ETA1_DUPLICATES_dropped("
                         + ",".join(f"{site[i]['atom']}@{a}deg" for i, a in eta1) + ")")
        for i in lig_donors:
            site[i]["donor_role"] = "ligand_donor"
            for e in edges:
                if {e["i"], e["j"]} == {mi, i}:
                    e["type"] = "coord_ligand"
                    break
            else:
                edges.append({"i": mi, "j": i, "order": 1,
                              "type": "coord_ligand", "provenance": "inferred"})
        for a in site:
            a.setdefault("donor_role", "not_donor")
            a.setdefault("formal_charge", None)
            a.setdefault("formal_charge_reliable", False)
            a.setdefault("oxidation_state", None)
        apply_ccd_formal_charges(site, cache)

        geometry = None
        if len(lig_donors) >= 2:
            pts = [site[i]["xyz"] for i in lig_donors]
            shape, cs, scores = classify(pts, mpos)
            geometry = {"coordination_number": len(lig_donors),
                        "best_shape": shape, "best_cshm": round(cs, 3),
                        "cshm_scores": {k: round(v, 3) for k, v in scores.items()},
                        "angles_deg": [round(x, 1) for x in donor_angles(pts, mpos)],
                        "donor_distances": {site[i]["atom"]:
                                            round(float(np.linalg.norm(np.array(site[i]["xyz"]) - mpos)), 3)
                                            for i in lig_donors},
                        "basis": "ligand_internal_donors_only"}
            if cs > 10:
                flags.append(f"GEOMETRY_AMBIGUOUS(cshm={cs:.1f})")
        else:
            flags.append("NO_LIGAND_INTERNAL_DONORS_geometry_undetermined")

        # --- polymer / water contacts: candidates only --------------------------
        seen, candidates = set(), []
        for m in ns.find_atoms(mark, "\0", radius=CANDIDATE_CUTOFF):
            cra = m.to_cra(st[0])
            if m.image_idx != 0 or cra.atom.occ <= 0 or cra.atom.pos.dist(mark) > CANDIDATE_CUTOFF:
                continue
            key = (cra.chain.name, cra.residue.seqid.num, cra.residue.seqid.icode.strip())
            if key in own:
                continue
            if cra.atom.element.name.upper() not in PROTEIN_DONOR_ELEMENTS:
                continue
            if cra.atom.altloc not in ("\0", " ", "", altloc):
                continue
            k2 = (cra.chain.name, cra.residue.seqid.num, cra.residue.seqid.icode, cra.atom.name)
            if k2 in seen:
                continue
            seen.add(k2)
            candidates.append({"chain": cra.chain.name, "resname": cra.residue.name,
                               "resid": cra.residue.seqid.num, "icode": cra.residue.seqid.icode.strip(), "atom": cra.atom.name,
                               "xyz": [cra.atom.pos.x, cra.atom.pos.y, cra.atom.pos.z],
                               "element": cra.atom.element.name.upper(),
                               "residue_class": _residue_class(cra.residue),
                               "is_water": cra.residue.is_water(),
                               "distance_A": round(cra.atom.pos.dist(mark), 3),
                               "status": "candidate_only"})
        candidates.sort(key=lambda c: c["distance_A"])

        # --- full first coordination shell -------------------------------------
        # The chemically meaningful geometry spans the ligand/protein boundary: in 8BRC
        # the platinum is held by two ammines, a methionine sulfur and a water. We report
        # it separately and mark it provisional, because the protein donors it uses are
        # still candidates. It is a MEASUREMENT, not a supervision target.
        shell = [{"source": "ligand", "label": site[i]["atom"], "xyz": site[i]["xyz"],
                  "element": site[i]["element"],
                  "distance_A": round(float(np.linalg.norm(np.array(site[i]["xyz"]) - mpos)), 3)}
                 for i in lig_donors]
        for c in candidates:
            if c["distance_A"] <= FIRST_SHELL_CUTOFF:
                shell.append({"source": "water" if c["is_water"] else "protein",
                              "label": f'{c["resname"]}{c["resid"]}.{c["atom"]}',
                              "xyz": c["xyz"], "element": c["element"],
                              "distance_A": c["distance_A"], "chain": c["chain"],
                              "resid": c["resid"], "resname": c["resname"], "atom": c["atom"]})
        # positions for the protein side come from the structure
        for e in shell:
            if e["xyz"] is None:
                for ch in st[0]:
                    if ch.name != e["chain"]:
                        continue
                    for res in ch:
                        if res.seqid.num == e["resid"] and res.name == e["resname"]:
                            for at in res:
                                if at.name == e["atom"]:
                                    e["xyz"] = [at.pos.x, at.pos.y, at.pos.z]
        shell = [e for e in shell if e["xyz"] is not None]
        keep, eta1b = _drop_eta1_duplicates(list(range(len(shell))),
                                            lambda i: shell[i]["xyz"], mpos)
        shell = [shell[i] for i in keep]
        geometry_full = None
        if not shell:
            flags.append(f"NO_DONORS_WITHIN_{FIRST_SHELL_CUTOFF}A_check_cutoff_or_assembly")
        if len(shell) >= 2:
            pts = [e["xyz"] for e in shell]
            shape, cs, scores = classify(pts, mpos)
            geometry_full = {
                "coordination_number": len(shell),
                "best_shape": shape, "best_cshm": round(cs, 3),
                "cshm_scores": {k: round(v, 3) for k, v in scores.items()},
                "angles_deg": [round(x, 1) for x in donor_angles(pts, mpos)],
                "donors": [{"label": e["label"], "element": e["element"],
                            "source": e["source"], "distance_A": e["distance_A"]} for e in shell],
                "basis": f"all donors within {FIRST_SHELL_CUTOFF} A, ligand + protein + water",
                "provisional": True,
                "note": "protein donors here are still candidate_only; this geometry is a "
                        "measurement for review, never a training target."}

        record = {
            "schema_version": SCHEMA_VERSION,
            "record_id": rec_id,
            "status": "curated_unreviewed",
            "pdb_id": pid, "comp_id": comp_id, "assembly": assembly, "altloc": altloc,
            "metal_index": mi,
            "atoms": site,
            "edges": edges,
            "geometry": geometry,
            "geometry_full_shell": geometry_full,
            "protein_candidates": candidates,
            "counts": {"atoms": len(site), "ligand_internal_donors": len(lig_donors),
                       "protein_candidates": len([c for c in candidates if not c["is_water"]]),
                       "water_candidates": len([c for c in candidates if c["is_water"]])},
            "cluster": cluster_meta,
        "qc_flags": flags,
            "provenance": {"structure": prov_struct, "ccd": prov_ccd, "fragments": fragment_provenance},
            "review": {"reviewed": False, "reviewer": None,
                       "coordination_labels": [],
                       "note": "protein_candidates are distances only; a human must "
                               "review before any becomes a coordination label."},
        }
        rec_dir.mkdir(parents=True, exist_ok=True)
        (rec_dir / "site_record.json").write_text(json.dumps(record, indent=2))

        print(f"{rec_id}  metal={site[mi]['element']}  atoms={len(site)}  "
              f"ligand-donors={len(lig_donors)}  protein-candidates={record['counts']['protein_candidates']}")
        if geometry:
            print(f"  geometry (ligand-internal): {geometry['best_shape']} "
                  f"(CShM={geometry['best_cshm']})  angles={geometry['angles_deg']}")
        if geometry_full:
            srcs = "+".join(sorted({d["source"] for d in geometry_full["donors"]}))
            print(f"  geometry (full shell, CN={geometry_full['coordination_number']}, {srcs}): "
                  f"{geometry_full['best_shape']} (CShM={geometry_full['best_cshm']})")
            print(f"    donors: " + ", ".join(f"{d['label']}({d['source'][0]}) {d['distance_A']}"
                                              for d in geometry_full["donors"]))
        print(f"  flags: {flags or 'none'}")
        records.append(record)
    return records



def emit_legacy(record, out):
    """Also write the (ligand.sdf, atom_map.json, annotations.json) triple that the
    existing prepare_metal_dataset.py consumes, so this stage is a drop-in upstream."""
    from rdkit import Chem
    from rdkit.Geometry import Point3D
    out = Path(out)
    atoms, mi = record["atoms"], record["metal_index"]
    rw = Chem.RWMol()
    for a in atoms:
        at = Chem.Atom(Chem.GetPeriodicTable().GetAtomicNumber(a["element"].capitalize()))
        if a.get('formal_charge_reliable') and a.get('formal_charge') is not None:
            at.SetFormalCharge(int(a['formal_charge']))
        at.SetNoImplicit(True)
        rw.AddAtom(at)
    bt = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE,
          3: Chem.BondType.TRIPLE, 12: Chem.BondType.AROMATIC}
    for e in record["edges"]:
        i, j = e["i"], e["j"]
        if rw.GetBondBetweenAtoms(i, j):
            continue
        if e["type"] == "coord_ligand":
            if atoms[i]["is_metal"]:
                i,j=j,i
            rw.AddBond(i,j,Chem.BondType.DATIVE)
        elif e["provenance"] == "declared":
            rw.AddBond(i,j,bt[e["order"]])
    mol = rw.GetMol()
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i, a in enumerate(atoms):
        conf.SetAtomPosition(i, Point3D(*a["xyz"]))
    mol.AddConformer(conf)
    mol.SetProp('unknown_formal_charge_indices', json.dumps(
        [i for i, a in enumerate(atoms) if not a.get('formal_charge_reliable')]))
    mol.SetProp('formal_charge_policy', 'Explicit CCD values; unknown encoded as 0 with mask; no oxidation-state inference')
    Chem.SanitizeMol(mol)
    with Chem.SDWriter(str(out / "ligand.sdf")) as w:
        w.SetForceV3000(True)
        w.write(mol)
    (out / "atom_map.json").write_text(json.dumps(
        [{"ligand_index": i, "chain": a["chain"], "resname": a["resname"],
          "resid": a["resid"], "icode": a["icode"], "atom": a["atom"]}
         for i, a in enumerate(atoms)], indent=2))
    g = record.get("geometry")
    sites = []
    if g:
        # reviewed=False on purpose: metal_geometry_loss must refuse it until a human signs off.
        sites = [{"metal": mi,
                  "donors": [i for i, a in enumerate(atoms) if a.get("donor_role") == "ligand_donor"],
                  "geometry": g["best_shape"], "reviewed": False,
                  "source": record["provenance"]["structure"]["url"]}]
    (out / "annotations.json").write_text(json.dumps(
        {"inputs": {"unknown_formal_charge_indices": [i for i,a in enumerate(atoms) if not a.get("formal_charge_reliable")]}, "geometry_sites": sites, "protein_coordination_labels": []}, indent=2))
    print(f"  legacy triple written to {out}/ (geometry_sites reviewed=false)")


def emit_mmcif(record, out, cache):
    """Export a source-preserving mmCIF with explicit evidence for connections."""
    from metalprep.export_curated_mmcif import export
    return export([record], out, cache)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pdb-id", required=True)
    p.add_argument("--comp-id", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--assembly", type=int, default=1)
    p.add_argument("--altloc", default="A")
    p.add_argument("--cache", default="_rcsb_cache")
    p.add_argument("--emit-legacy", action="store_true",
                   help="also write ligand.sdf/atom_map.json/annotations.json")
    p.add_argument("--emit-mmcif", action="store_true",
                   help="also write the whole complex as mmCIF with struct_conn metalc")
    a = p.parse_args()
    recs = curate(a.pdb_id, a.comp_id, a.out, a.assembly, a.altloc, a.cache)
    good = [r for r in recs if r["status"] != "rejected"]
    for r in good:
        d = Path(a.out) / (r["atoms"][r["metal_index"]]["atom"] if r.get("cluster") else "")
        if a.emit_legacy:
            emit_legacy(r, d)
        if a.emit_mmcif:
            emit_mmcif(r, d, a.cache)
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())

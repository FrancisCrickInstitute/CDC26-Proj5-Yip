"""Curate raw structures into protein mmCIF, ligand SDF and an auditable CSV.

Existing package: --curated-package PATH --out NEW_DIR --cache CCD_CACHE
New structure:   --input complex.pdb --comp-id HEM --out NEW_DIR --cache CCD_CACHE
RCSB structure:  --pdb-id 1CYO --comp-id HEM --out NEW_DIR --cache CCD_CACHE
Ambiguous component instances require explicit --instance (zero based).
"""
from __future__ import annotations

import argparse
import collections
import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sys

import gemmi
import numpy as np
from rdkit import Chem
from handoff_qc import clean_protein, expand_deposited_assembly, verify_expanded_contacts, write_contract

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'AtomFlow' if (HERE / 'AtomFlow').is_dir() else HERE))

FIELDS = ['site_id', 'pdb_id', 'comp_id', 'protein_path', 'ligand_path',
          'split', 'tier', 'resolution', 'n_res', 'n_lig_heavy', 'n_tokens',
          'fits_512', 'lig_complete', 'qc_status', 'qc_flags', 'record_aliases',
          'metadata_path', 'contract_path', 'requires_charge_mask', 'requires_donor_mask',
          'source_path', 'handoff_status', 'reason', 'duplicate_of']


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def safe_id(value):
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', value) or value in {'.', '..'}:
        raise ValueError(f'unsafe identifier: {value!r}')
    return value


def protein_export(source, dest, altloc):
    """Keep amino-acid heavy atoms in first MODEL/shared+selected altloc.

    Remove nonpositive-occupancy atoms and incomplete-backbone residues explicitly.
    Preserve observed coordinates and record every removal. Never rebuild atoms.
    """
    st = gemmi.read_structure(str(source))
    while len(st) > 1:
        del st[-1]
    if not len(st):
        raise ValueError('no MODEL in protein source')
    cleanup = clean_protein(st, altloc)
    for ci in range(len(st[0]) - 1, -1, -1):
        if len(st[0][ci]) == 0:
            del st[0][ci]
    snapshots, skipped, zero, n_res = [], [], 0, 0
    for chain in st[0]:
        for res in chain:
            names = [a.name for a in res]
            if len(set(names)) != len(names):
                raise ValueError(f'duplicate atom names in {chain.name}/{res.seqid}')
            if all(n in names for n in ('N', 'CA', 'C')):
                n_res += 1
            else:
                skipped.append(f'{chain.name}/{res.name}/{res.seqid}')
            for a in res:
                xyz = [a.pos.x, a.pos.y, a.pos.z]
                if not all(math.isfinite(v) for v in xyz):
                    raise ValueError('non-finite protein coordinates')
                snapshots.append((chain.name, str(res.seqid), res.name, a.name, xyz))
                zero += a.occ <= 0
    if n_res == 0:
        raise ValueError('no complete amino-acid backbone')
    # Protein-only output must not contain dangling connections to removed ligand atoms.
    st.connections.clear()
    st.make_mmcif_document().write_file(str(dest))
    parsed = gemmi.read_structure(str(dest))
    check = [(c.name, str(r.seqid), r.name, a.name, [a.pos.x, a.pos.y, a.pos.z])
             for c in parsed[0] for r in c for a in r]
    if check != snapshots:
        raise ValueError('protein mmCIF round-trip changed atom identity/coordinates')
    return dict(**cleanup, n_res=n_res, protein_atoms=len(snapshots),
                missing_backbone_residues=skipped, zero_occupancy_protein_atoms=zero,
                protein_coordinate_roundtrip_exact=True)


def component_audit(record, cache, evidence_dir):
    groups = collections.defaultdict(list)
    for a in record['atoms']:
        groups[(a['chain'], a['resname'], a['resid'], a['icode'])].append(a)
    checks = []
    for (chain, comp, resid, icode), atoms in sorted(groups.items()):
        path = cache / f'{safe_id(comp)}.cif'
        item = dict(chain=chain, component=comp, resid=resid, icode=icode)
        if not path.exists():
            item['complete'] = None
            item['reason'] = 'CCD unavailable; no completeness assumption'
        else:
            b = gemmi.cif.read(str(path)).sole_block()
            names = {gemmi.cif.as_string(r[0]) for r in
                     b.find('_chem_comp_atom.', ['atom_id', 'type_symbol'])
                     if gemmi.cif.as_string(r[1]).upper() not in {'H', 'D'}}
            observed = [a['atom'] for a in atoms]
            item.update(missing=sorted(names - set(observed)),
                        extra=sorted(set(observed) - names), ccd_sha256=sha(path))
            item['complete'] = bool(names) and set(observed) == names and len(observed) == len(set(observed))
            evidence_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, evidence_dir / path.name)
        checks.append(item)
    complete = (False if any(c['complete'] is False for c in checks) else
                True if all(c['complete'] is True for c in checks) else '')
    return complete, checks


def resolution_from_source(source, pid, cache):
    # Prefer actual input metadata; fallback to original entry only for RCSB/curated packages.
    for p in (source, cache / f'{pid}.cif'):
        if p.exists():
            value = gemmi.read_structure(str(p)).resolution
            if math.isfinite(value) and value > 0:
                return value, dict(path=str(p.resolve()), sha256=sha(p))
    return '', None


def molecular_key(mol, coords, protein_hash):
    # Includes atom order, coordinates, graph direction/order, charge and stereochemistry.
    # Deliberately conservative: only exact equivalent inputs are deduplicated.
    content = [protein_hash,
               [(a.GetAtomicNum(), a.GetFormalCharge(), str(a.GetChiralTag())) for a in mol.GetAtoms()],
               coords.tolist(),
               sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx(), str(b.GetBondType()), str(b.GetStereo()))
                      for b in mol.GetBonds())]
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def inputs(args, out):
    if args.curated_package:
        pack = args.curated_package.resolve()
        man = json.loads((pack / 'manifest.json').read_text(encoding='utf-8'))
        items = []
        overrides = json.loads(args.assembly_overrides.read_text()) if args.assembly_overrides else {}
        for s in man['sites']:
            if s['pdb_id'] in overrides:
                cfg=overrides[s['pdb_id']]
                sub=copy.copy(args)
                sub.curated_package=None; sub.input=None; sub.pdb_id=s['pdb_id']; sub.comp_id=s['comp_id']
                sub.assembly=cfg['assembly']; sub.instance=cfg['instance']; sub.expand_assembly=True
                new, errors, _=inputs(sub, out / 'assembly_recuration' / s['record_id'])
                if errors or not new:raise ValueError(f'assembly re-curation failed: {s["record_id"]}')
                for r, ligand, source in new:
                    r['supersedes_record_id']=s['record_id']
                    items.append((r,ligand,source))
                continue
            path = pack / s['site_record']
            rec = json.loads(path.read_text(encoding='utf-8'))
            # Rebuild from the source-backed atom/edge record after assigning charges.
            # Updating charges on a previously sanitized SDF can retain stale radical,
            # valence and stereo properties from its earlier neutral-atom representation.
            from metalprep.curate import apply_ccd_formal_charges, emit_legacy
            apply_ccd_formal_charges(rec['atoms'], args.cache)
            regenerated = out / 'regenerated_ligands' / safe_id(rec['record_id'])
            regenerated.mkdir(parents=True, exist_ok=True)
            emit_legacy(rec, regenerated)
            items.append((rec, regenerated / 'ligand.sdf', pack / s['structure']))
        return items, man.get('rejections', []), dict(kind='curated_package', manifest_sha256=sha(pack / 'manifest.json'))
    from metalprep.curate import curate, emit_legacy, _fetch_structure, _component_instances, _fetch, RCSB_ENTRY
    pid = safe_id(args.pdb_id.upper() if args.pdb_id else args.input.stem.upper())
    comp = safe_id(args.comp_id.upper())
    entry = args.input.resolve() if args.input else Path(_fetch(RCSB_ENTRY.format(pid=pid), args.cache/f'{pid}.cif')['path'])
    assembly_audit=None
    if args.expand_assembly:
        evidence=out/'assembly_evidence'
        evidence.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(entry,evidence/f'{pid}_entry.cif')
        source=evidence/f'{pid}_assembly{args.assembly}.cif'
        assembly_audit=expand_deposited_assembly(entry,args.assembly,source)
        dump(evidence/'assembly_audit.json',assembly_audit)
    else:
        source = entry if args.input else Path(_fetch_structure(pid, args.assembly, args.cache)[0]['path'])
    st = gemmi.read_structure(str(source))
    matches = _component_instances(st, comp, args.altloc)
    if len(matches) > 1 and args.instance is None:
        raise ValueError(f'{len(matches)} {comp} instances: specify --instance 0..{len(matches)-1}; no silent selection')
    stage = out / 'curation_records'
    records = curate(pid, comp, stage, args.assembly, args.altloc, args.cache,
                     structure_path=source if args.input or args.expand_assembly else None, instance_index=args.instance)
    items, rejected = [], []
    for r in records:
        if r['status'] == 'rejected':
            rejected.append(r)
            continue
        if args.input and not args.expand_assembly:
            r['assembly'] = None  # supplied coordinates do not prove an assembly number
        if assembly_audit:
            r['assembly']=args.assembly
            r['record_id']+=f'_assembly{args.assembly}'
            r['assembly_repair']=assembly_audit
            r['assembly_contacts']=verify_expanded_contacts(r,entry,source,assembly_audit)
            if not r['assembly_contacts']['verified']:
                raise ValueError('expanded assembly did not match deposited protein-metal contacts')
            r['qc_flags']=[f for f in r['qc_flags'] if 'sphere_may_be_incomplete' not in f and not f.startswith('LOCAL_INPUT')]
            r['qc_flags'].append('DEPOSITED_ASSEMBLY_PROTEIN_METAL_CONTACTS_VERIFIED')
        if args.instance is not None:
            r['record_id'] += f'_instance{args.instance}'
        folder = stage / (r['atoms'][r['metal_index']]['atom'] if r.get('cluster') else '')
        try:
            emit_legacy(r, folder)
        except Exception as e:
            r['sdf_export_error'] = f'{type(e).__name__}: {e}'
        dump(folder / 'site_record.json', r)
        items.append((r, folder / 'ligand.sdf', source))
    return items, rejected, dict(kind='local_structure' if args.input else 'RCSB', source_sha256=sha(source))


def run(args):
    from metalprep.curate import apply_ccd_formal_charges
    if args.out.exists():
        raise FileExistsError('Output already exists; use a fresh directory to preserve previous data.')
    out = args.out.resolve()
    out.mkdir(parents=True)
    folder = out / 'data/processed/finetune'
    folder.mkdir(parents=True)
    items, rejects, provenance = inputs(args, out)
    rows, excluded, protein_cache, seen = [], [], {}, {}
    for rec, sdf, source in items:
        apply_ccd_formal_charges(rec['atoms'], args.cache)
        site = safe_id(rec['record_id'])
        pid = safe_id(rec['pdb_id'])
        dest = folder / 'curated_inputs' / site
        dest.mkdir(parents=True)
        rel = lambda p: p.relative_to(out / 'data').as_posix()
        row = dict.fromkeys(FIELDS, '')
        row.update(site_id=site, pdb_id=pid, comp_id=rec['comp_id'],
                   metadata_path=rel(dest / 'metadata.json'), record_aliases=site+(';' + rec['supersedes_record_id'] if rec.get('supersedes_record_id') else ''))
        reasons, flags = [], list(rec.get('qc_flags', []))
        source_dest = folder / 'source_structures' / f'{pid}_{sha(source)[:12]}{source.suffix}'
        source_dest.parent.mkdir(exist_ok=True)
        if not source_dest.exists():
            shutil.copyfile(source, source_dest)
        row['source_path'] = rel(source_dest)
        key = (sha(source), rec.get('altloc', 'A'))
        audit = {}
        try:
            if key not in protein_cache:
                protein = folder / 'proteins' / f'{pid}_{key[0][:12]}_{key[1]}.cif'
                protein.parent.mkdir(exist_ok=True)
                protein_cache[key] = protein, protein_export(source, protein, key[1])
            protein, cached_audit = protein_cache[key]
            audit=copy.deepcopy(cached_audit)
            row.update(protein_path=rel(protein), n_res=audit['n_res'])
            if audit['missing_backbone_residues']:
                flags.append(f"PG_SKIPS_INCOMPLETE_BACKBONES:{len(audit['missing_backbone_residues'])}")
            if audit['zero_occupancy_protein_atoms']:
                flags.append(f"ZERO_OCCUPANCY_PROTEIN_ATOMS_RETAINED:{audit['zero_occupancy_protein_atoms']}")
            flags.append(f"REMOVED_NONPOSITIVE_OCCUPANCY_ATOMS:{len(audit['removed_zero_occupancy_atoms'])}")
            flags.append(f"REMOVED_INCOMPLETE_BACKBONE_RESIDUES:{len(audit['removed_incomplete_backbone_residues'])}")
            missing_donors=sum(not r['donor_complete'] for r in audit['protein_residue_contract'])
            row['requires_donor_mask']=bool(missing_donors)
            if missing_donors:flags.append(f'MISSING_PROTEIN_DONORS_REQUIRES_MASK:{missing_donors}')
        except Exception as e:
            reasons.append(f'protein_export_error:{e}')
        resolution, res_source = resolution_from_source(source, pid, args.cache if not args.input else out / '_no_entry_fallback')
        if res_source is not None:
            evidence = Path(res_source['path'])
            evidence_dest = folder / 'resolution_evidence' / f'{pid}_{res_source["sha256"][:12]}{evidence.suffix}'
            evidence_dest.parent.mkdir(exist_ok=True)
            if not evidence_dest.exists():
                shutil.copyfile(evidence, evidence_dest)
            res_source['path'] = rel(evidence_dest)
        row['resolution'] = resolution
        complete, completeness = component_audit(rec, args.cache, folder / 'ccd_evidence')
        row['lig_complete'] = complete
        if complete is False:
            reasons.append('ligand_incomplete_vs_CCD')
        if complete == '':
            flags.append('LIGAND_COMPLETENESS_UNKNOWN')
        if resolution == '':
            flags.append('RESOLUTION_UNKNOWN')
        if any(a.get('occupancy', 1) <= 0 for a in rec['atoms']):
            reasons.append('zero_occupancy_ligand_atom')
        flags.append('SPLIT_AND_TIER_UNASSIGNED')
        unknown = [i for i, a in enumerate(rec['atoms']) if not a.get('formal_charge_reliable')]
        row['requires_charge_mask']=bool(unknown)
        if unknown:
            flags.append('SDF_CHARGE_PLACEHOLDERS_NOT_VERIFIED_CHARGES')
        duplicate_key = None
        if not sdf.exists():
            reasons.append('ligand_sdf_missing')
        else:
            row['ligand_path'] = rel(dest / 'ligand.sdf')
            try:
                mol = Chem.MolFromMolFile(str(sdf), sanitize=False, removeHs=False)
                if mol is None or mol.GetNumConformers() == 0:
                    raise ValueError('unreadable SDF or missing conformer')
                charge_updates = []
                for i, a in enumerate(rec['atoms']):
                    previous = mol.GetAtomWithIdx(i).GetFormalCharge()
                    value = int(a['formal_charge']) if a.get('formal_charge_reliable') else 0
                    mol.GetAtomWithIdx(i).SetFormalCharge(value)
                    if previous != value:
                        charge_updates.append(dict(index=i, before=previous, after=value,
                                                   source=a.get('formal_charge_source') if a.get('formal_charge_reliable') else 'unknown_zero_placeholder'))
                mol.SetProp('unknown_formal_charge_indices', json.dumps(unknown))
                mol.SetProp('formal_charge_policy', 'Explicit CCD values; unknown encoded as 0 with mask; no oxidation-state inference')
                with Chem.SDWriter(str(dest / 'ligand.sdf')) as writer:
                    writer.SetForceV3000(True)
                    writer.write(mol)
                written = Chem.MolFromMolFile(str(dest / 'ligand.sdf'), sanitize=False, removeHs=False)
                if written is None or written.GetNumAtoms() != mol.GetNumAtoms():
                    raise ValueError('written SDF could not be read')
                if [a.GetFormalCharge() for a in written.GetAtoms()] != [a.GetFormalCharge() for a in mol.GetAtoms()]:
                    raise ValueError('SDF charge round-trip mismatch')
                before_graph = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), str(b.GetBondType()), str(b.GetStereo())) for b in mol.GetBonds()]
                after_graph = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), str(b.GetBondType()), str(b.GetStereo())) for b in written.GetBonds()]
                if before_graph != after_graph:
                    raise ValueError('SDF bond graph changed on writing')
                mol = written
                if any(a.GetAtomicNum() == 1 for a in mol.GetAtoms()):
                    raise ValueError('expected curated heavy-atom SDF')
                xyz = np.asarray(mol.GetConformer().GetPositions())
                reference = np.asarray([a['xyz'] for a in rec['atoms']])
                if xyz.shape != reference.shape or not np.isfinite(xyz).all() or not np.allclose(xyz, reference, atol=5e-5, rtol=0):
                    raise ValueError('SDF/record coordinate mismatch')
                if [a.GetSymbol().upper() for a in mol.GetAtoms()] != [a['element'].upper() for a in rec['atoms']]:
                    raise ValueError('SDF/record atom order mismatch')
                # Check each ligand atom in the actual complex, including its coordinate frame.
                original = gemmi.read_structure(str(source))
                lookup = collections.defaultdict(list)
                for c in original[0]:
                    for r in c:
                        for a in r:
                            lookup[(c.name, r.name, r.seqid.num, r.seqid.icode.strip(), a.name)].append([a.pos.x, a.pos.y, a.pos.z])
                for a in rec['atoms']:
                    k = (a['chain'], a['resname'], a['resid'], a['icode'], a['atom'])
                    if not any(np.allclose(x, a['xyz'], atol=5e-5, rtol=0) for x in lookup[k]):
                        raise ValueError('ligand atom not found at matching source coordinates')
                row['n_lig_heavy'] = mol.GetNumAtoms()
                if row['n_res'] != '':
                    row['n_tokens'] = row['n_res'] + row['n_lig_heavy']
                    row['fits_512'] = row['n_tokens'] <= 512
                    if not row['fits_512']:
                        reasons.append('exceeds_pg_default_512_tokens')
                    duplicate_key = molecular_key(mol, xyz, sha(protein))
                audit.update(ligand_coordinate_max_error_A=float(np.max(np.abs(xyz-reference))),
                             ligand_atoms_match_complex_source=True,
                             charge_updates=charge_updates, ligand_graph_roundtrip_exact=True,
                             dative_bonds=sum(b.GetBondType() == Chem.BondType.DATIVE for b in mol.GetBonds()))
                audit['sdf_bond_stereo'] = [dict(i=b.GetBeginAtomIdx(), j=b.GetEndAtomIdx(),
                    bond_type=str(b.GetBondType()), stereo=str(b.GetStereo())) for b in mol.GetBonds()]
                if row['protein_path']:
                    write_contract(dest/'handoff_contract.json',rec,protein,dest/'ligand.sdf',audit)
                    row['contract_path']=rel(dest/'handoff_contract.json')
            except Exception as e:
                reasons.append(f'ligand_validation_error:{e}')
        row['qc_flags'] = ';'.join(flags)
        row['qc_status'] = 'warnings_present' if flags else 'passed'
        row['handoff_status'] = 'blocked' if reasons else 'loader_input_ready_assignments_pending'
        row['reason'] = ';'.join(reasons)
        if not reasons and duplicate_key in seen:
            primary = seen[duplicate_key]
            row.update(handoff_status='duplicate', duplicate_of=primary['site_id'], reason='identical_protein_and_ligand_input')
            primary['record_aliases'] += ';' + site
            excluded.append(row)
        elif reasons:
            excluded.append(row)
        else:
            seen[duplicate_key] = row
            rows.append(row)
        dump(dest / 'site_record.json', rec)
        dump(dest / 'metadata.json', dict(site_record='site_record.json', audit=audit,
             completeness=completeness, resolution_source=res_source, qc_flags=flags,
             unknown_formal_charge_indices=unknown, oxidation_state_assignment='not_performed',
             assembly_contacts=rec.get('assembly_contacts'),
             assembly_repair=rec.get('assembly_repair'),
             split_assignment='unassigned', tier_assignment='unassigned',
             chemistry_review_status=rec.get('status'),
             note='Source/geometry candidates are evidence, not verified coordination labels. Read the charge-known mask alongside SDF zero placeholders.'))
    for rec in rejects:
        excluded.append(dict(site_id=rec['record_id'], pdb_id=rec['pdb_id'], comp_id=rec['comp_id'],
                             handoff_status='rejected', reason=rec['rejection_reason']))
    write_csv(folder / 'manifest.csv', rows)
    write_csv(folder / 'not_directly_usable.csv', excluded)
    write_csv(folder / 'all_records.csv', rows + excluded)
    reviews = []
    for row in rows:
        triggers = [f for f in row['qc_flags'].split(';') if any(tag in f for tag in
                    ('CHARGE_PLACEHOLDER', 'ZERO_OCCUPANCY_PROTEIN_ATOMS_RETAINED', 'MISSING_PROTEIN_DONORS',
                     'sphere_may_be_incomplete', 'HIGH_B_FACTOR', 'COMPLETENESS_UNKNOWN'))]
        if triggers:
            reviews.append(dict(row, reason=';'.join(triggers), handoff_status='loader_readable_review_needed'))
    write_csv(folder / 'review_required.csv', reviews)
    summary = dict(input_records=len(items), original_rejections=len(rejects),
                   manifest_unique_rows=len(rows),
                   manifest_rows_with_review_notes=len(reviews),
                   excluded_by_status=dict(collections.Counter(r['handoff_status'] for r in excluded)),
                   source=provenance, split_tier='blank; team assignment required',
                   output_contract='protein mmCIF + ligand SDF + CSV + QC metadata',
                   featurization_performed=False, training_performed=False,
                   coordinate_policy='observed coordinates retained; occupancy/backbone filtering audited; assembly expansion only when explicit',
                   deduplication='exact ordered ligand graph/coordinates and protein file hash only; not sequence clustering')
    dump(out / 'export_summary.json', summary)
    dump(out / 'SHA256SUMS.json', {p.relative_to(out).as_posix(): sha(p) for p in sorted(out.rglob('*')) if p.is_file()})
    print(json.dumps(summary, indent=2))
    return 0 if rows else 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--curated-package', type=Path)
    group.add_argument('--input', type=Path)
    group.add_argument('--pdb-id')
    p.add_argument('--comp-id')
    p.add_argument('--instance', type=int)
    p.add_argument('--assembly', type=int, default=1)
    p.add_argument('--expand-assembly', action='store_true', help='apply deposited entry assembly operators and verify metal contacts')
    p.add_argument('--assembly-overrides', type=Path, help='explicit per-PDB assembly/instance choices for an existing curated package')
    p.add_argument('--altloc', default='A')
    p.add_argument('--cache', type=Path, default=Path('_rcsb_cache'))
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if not args.curated_package and not args.comp_id:
        p.error('--comp-id is required for a new structure; ligand identity is not guessed')
    if len(args.altloc) != 1 or not args.altloc.isalnum():
        p.error('--altloc must be one alphanumeric character')
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())

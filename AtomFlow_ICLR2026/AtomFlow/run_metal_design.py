"""AtomFlow with explicit metal features and prepared SDF/MOL2 input.

joint resamples ligand and protein together; fixed constrains the prepared ligand.
Fixed geometry is a user-supplied condition, not learned geometry recovery.
"""
import argparse
import hashlib
import json
import random
import re
import sys
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'atomflow'))


def load_cfg():
    src = (HERE / 'app.py').read_text(encoding='utf-8')
    match = re.search(r'^cfg=DictConfig\(.*\)$', src, re.M)
    if not match:
        raise RuntimeError('Could not find cfg assignment in app.py')
    ns = {'DictConfig': DictConfig}
    exec(match.group(0), ns)
    return ns['cfg']


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--smiles')
    group.add_argument('--ligand-file', help='Prepared SDF or MOL2')
    ap.add_argument('--ligand-mode', choices=['joint', 'fixed'], default='joint')
    ap.add_argument('--annotations', help='JSON with an inputs section for coordination/stereo')
    ap.add_argument('--checkpoint', default=str(HERE/'checkpoint'/'atomflow.pt'))
    ap.add_argument('--length', type=int, default=100)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', default='design.pdb')
    ap.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    ap.add_argument('--sampling-steps', type=int, default=100)
    ap.add_argument('--max-attempts', type=int, default=3)
    args = ap.parse_args()
    if args.length < 1:
        ap.error('--length must be positive')
    if args.ligand_mode == 'fixed' and not args.ligand_file:
        ap.error('fixed mode requires a prepared --ligand-file')
    if args.ligand_file and Path(args.ligand_file).suffix.lower() not in ('.sdf', '.mol2'):
        ap.error('Use SDF/MOL2; PDB/mmCIF references go through prepare_metal_dataset.py')
    output = Path(args.out).resolve()
    sdf_output = output.with_suffix('.ligand.sdf')
    if output.exists() or output.with_suffix(output.suffix+'.json').exists() or sdf_output.exists():
        ap.error('Refusing to overwrite existing output; select a new --out')
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    if device == 'cuda' and not torch.cuda.is_available():
        ap.error('CUDA is unavailable in this Python environment')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    from gm import FlowMatching
    from model.denoise import Denoise
    from model.metal_adapter import load_compatible_checkpoint
    from data.data_pipeline import AllAtomDataPipeline, make_complex_feature
    from data.feature_pipeline import AllAtomFeaturePipeline
    from entity.entity_constants import atom_order
    from atomflow_utils import get_generation_pdb
    from metal_support import configure_metal_mode
    cfg = configure_metal_mode(load_cfg())
    model = Denoise(cfg)
    fm = FlowMatching(model=model, cfg=cfg)
    loaded = torch.load(args.checkpoint, weights_only=False, map_location='cpu')
    if loaded.get('purpose') == 'smoke_test_only':
        print('SMOKE-TEST CHECKPOINT: not a validated trained model.')
    elif loaded.get('purpose') == 'experimental_adapter_finetune':
        print('EXPERIMENTAL adapter checkpoint: independent generation evaluation is required.')
    fresh = load_compatible_checkpoint(fm, loaded.get('state_dict', loaded))
    if fresh:
        print('UNTRAINED metal adapter: no learned metal improvement is claimed.')
    ligand_path = str(Path(args.ligand_file).resolve()) if args.ligand_file else f'{args.smiles}.smiles'
    if args.ligand_mode == 'fixed':
        from entity.molecule_processing import mol_from_file
        prepared_ligand = mol_from_file(ligand_path)
        if prepared_ligand is None or not prepared_ligand.GetConformer().Is3D():
            ap.error('fixed mode requires a prepared 3D ligand conformer, not a 2D drawing')
    annotations = None
    if args.annotations:
        annotation_document = json.loads(Path(args.annotations).read_text())
        if 'inputs' not in annotation_document:
            ap.error('Annotation document must contain an inputs section')
        annotations = annotation_document['inputs']
    entities = AllAtomDataPipeline().process_data('EXP', {
        'entities': [{'is_target': True, 'length': args.length, 'type': 'protein'},
                     {'path': [ligand_path], 'type': 'molecule', 'annotations': annotations}],
        'is_distillation': False, 'resolution': 1.0}, '', 'predict')
    if entities is None:
        raise ValueError('Ligand feature preparation failed; see parsing error above.')
    data = make_complex_feature(entities)
    # Match the exact centering transform, including its numerical denominator.
    ligand_positions = data['all_atom_positions'][:, atom_order['*MolAtom'], :]
    ligand_mask = data['all_atom_mask'][:, atom_order['*MolAtom']]
    center = ligand_positions.sum(0) / (ligand_mask.sum() + 1e-5)
    batch = AllAtomFeaturePipeline(cfg.data).process_features(data, 'predict')
    batch = fm.data_postprocess(batch, 0, 'predict')
    batch = {k: v[None, ...].to(device) for k, v in batch.items()}
    print(f'Device={device}; tokens={batch["token_type"].shape[-1]}; ligand_mode={args.ligand_mode}')
    started = time.perf_counter()
    with torch.no_grad():
        model.to(device).eval()
        result = fm.sample(batch, steps=args.sampling_steps, max_attempts=args.max_attempts,
                           fixed_ligand=args.ligand_mode == 'fixed')
    if args.ligand_mode == 'fixed':
        result['prot_traj'] = result['prot_traj'] + center
    pdb = get_generation_pdb(batch, result)
    # PDB alone loses DATIVE/stereo semantics. Export the input graph with final coordinates.
    from rdkit import Chem
    from entity.molecule_processing import mol_from_file
    output_mol = mol_from_file(ligand_path)
    final_ligand = result['prot_traj'][0, 0, args.length:, atom_order['*MolAtom'], :]
    if output_mol.GetNumAtoms() != len(final_ligand):
        raise RuntimeError('Output graph/coordinate atom mapping mismatch.')
    output_mol.RemoveAllConformers()
    conformer = Chem.Conformer(len(final_ligand))
    for i, xyz in enumerate(final_ligand):
        conformer.SetAtomPosition(i, [float(v) for v in xyz])
    output_mol.AddConformer(conformer)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(pdb, encoding='utf-8')
    with Chem.SDWriter(str(sdf_output)) as writer:
        writer.SetForceV3000(True)
        writer.write(output_mol)
    metadata = dict(vars(args), device_used=device, fresh_adapter=fresh,
                    sampling_seconds=time.perf_counter()-started,
                    smoke_test=args.sampling_steps != 100 or not 100 <= args.length <= 225,
                    output_frame='input_ligand_frame' if args.ligand_mode == 'fixed' else 'generated',
                    ligand_center=center.tolist(), torch_version=torch.__version__,
                    chemical_input_annotations=annotations,
                    checkpoint_purpose=loaded.get('purpose', 'original_checkpoint'),
                    checkpoint_training_step=loaded.get('step'),
                    ligand_sdf_output=str(sdf_output),
                    checkpoint_sha256=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
                    config=OmegaConf.to_container(cfg, resolve=True))
    output.with_suffix(output.suffix+'.json').write_text(json.dumps(metadata, indent=2))
    print(f'Wrote {output} in {metadata["sampling_seconds"]:.2f}s')


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)

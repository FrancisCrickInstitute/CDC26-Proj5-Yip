"""Experimental adapter-only fine-tuning on explicitly prepared references.

Synthetic/generated records require --smoke-test and produce a smoke-only
checkpoint. Experimental mode requires separate train/validation groups.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from omegaconf import OmegaConf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'atomflow'))
from run_metal_design import load_cfg
from metal_support import configure_metal_mode
from entity.metal_features import FEATURE_VERSION
from data.feature_pipeline import AllAtomFeaturePipeline
from gm import FlowMatching
from gm.flow.metal_training import make_noisy_batch, self_condition_positions, training_loss
from model.denoise import Denoise
from model.metal_adapter import load_compatible_checkpoint


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def load_records(manifest_path, cfg, smoke_test=False, max_tokens=256):
    """Require user-curated grouping; hashes also block exact reference leakage."""
    manifest_path = Path(manifest_path).resolve()
    document = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
    if document.get('version') != 1 or not document.get('records'):
        raise ValueError('Manifest requires version=1 and nonempty records.')
    result, seen_ids, seen_paths = [], set(), set()
    for row in document['records']:
        if set(row) != {'id', 'path', 'split', 'group'}:
            raise ValueError('Each record requires exactly id, path, split, group.')
        if any(not isinstance(v, str) or not v.strip() for v in row.values()):
            raise ValueError('Manifest fields must be nonempty strings.')
        path = (manifest_path.parent / row['path']).resolve()
        if row['id'] in seen_ids or path in seen_paths or row['split'] not in ('train', 'validation'):
            raise ValueError('Duplicate record/path or invalid split.')
        seen_ids.add(row['id']); seen_paths.add(path)
        metadata = json.loads((path/'metadata.json').read_text(encoding='utf-8'))
        if metadata.get('feature_version') != FEATURE_VERSION:
            raise ValueError('Unsupported prepared feature version.')
        if metadata.get('source_kind') not in ('experimental', 'synthetic', 'generated'):
            raise ValueError('Unknown source_kind.')
        if metadata['source_kind'] != 'experimental' and not smoke_test:
            raise ValueError('Nonexperimental references require --smoke-test.')
        if not metadata.get('structure_sha256') or not metadata.get('geometry_sites'):
            raise ValueError('Reference requires provenance and reviewed geometry_sites.')
        if metadata.get('protein_coordination_labels'):
            raise ValueError('Protein side-chain coordination targets are not supported by this trainer.')
        with np.load(path/'features.npz', allow_pickle=False) as archive:
            raw = dict(archive)
        clean = AllAtomFeaturePipeline(cfg.data).process_features(raw, 'predict')
        n = len(clean['seq_mask'])
        offset = metadata['ligand_token_offset']
        if not 0 < offset < n <= max_tokens:
            raise ValueError(f'Record {row["id"]}: invalid protein/ligand count or exceeds --max-tokens.')
        from entity import entity_constants as ec
        if not (clean['entity_type'][:offset, ec.entity_type_order['protein']] == 1).all() or not (
                clean['entity_type'][offset:, ec.entity_type_order['molecule']] == 1).all():
            raise ValueError('Token order does not match ligand_token_offset.')
        if not clean['all_atom_mask'][:offset, [ec.atom_order[x] for x in ('N','CA','C')]].bool().all():
            raise ValueError('Every protein residue must have N, CA and C for training.')
        if not clean['all_atom_mask'][offset:, ec.atom_order['*MolAtom']].bool().all():
            raise ValueError('Missing ligand coordinates.')
        for value in clean.values():
            if value.is_floating_point() and not torch.isfinite(value).all():
                raise ValueError('Nonfinite prepared features.')
        sites = metadata['geometry_sites']
        for site in sites:
            indices = [site['metal']] + site['donors']
            if any(type(i) is not int or not offset <= i < n for i in indices):
                raise ValueError('Only explicitly represented ligand atoms may be geometry targets.')
            if clean['metal_atom_feat'][site['metal'],119] != 1:
                raise ValueError('Geometry site center is not a metal.')
        # Validate reviewed labels, reference distances, indices before training starts.
        from gm.flow.metal_geometry_loss import metal_geometry_loss
        ref = clean['pseudo_beta']
        metal_geometry_loss(ref, ref, sites)
        result.append(dict(row, path=str(path), clean=clean, metadata=metadata,
                           features_sha256=digest(path/'features.npz'), metadata_sha256=digest(path/'metadata.json')))
    train = [r for r in result if r['split'] == 'train']
    val = [r for r in result if r['split'] == 'validation']
    if not train or (not val and not smoke_test):
        raise ValueError('Training needs train records; experimental mode also needs validation records.')
    for key in ('group', 'structure_sha256', 'features_sha256'):
        get = lambda r: r['metadata'][key] if key == 'structure_sha256' else r[key]
        if {get(r) for r in train} & {get(r) for r in val}:
            raise ValueError(f'Train/validation leakage detected by {key}.')
    sequences = lambda rows: {h for r in rows for h in r['metadata'].get('protein_observed_sequence_hashes', {}).values()}
    if sequences(train) & sequences(val):
        raise ValueError('Train/validation leakage detected by observed protein sequence.')
    return result


def freeze_base(fm):
    for parameter in fm.parameters():
        parameter.requires_grad_(False)
    for parameter in fm.model.metal_adapter.parameters():
        parameter.requires_grad_(True)
    # Frozen network stays deterministic; eval() does not disable autograd.
    fm.eval()
    return list(fm.model.metal_adapter.parameters())


def state_hash(state):
    h = hashlib.sha256()
    for key, value in sorted(state.items()):
        if '.metal_adapter.' not in key:
            h.update(key.encode()); h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def make_probes(fm, records, device, seed):
    probes = []
    devices = [torch.cuda.current_device()] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        for record in records:
            clean = {k: v.to(device) for k, v in record['clean'].items()}
            # Same held-fixed noising probes before/after; no optimizer uses these batches.
            for t in (.2, .6, 1.):
                probes.append((record, clean, make_noisy_batch(fm, clean, t)))
    return probes


@torch.no_grad()
def evaluate_probes(fm, probes, geometry_weight, pair_weight):
    rows, predictions = [], []
    for record, clean, batch in probes:
        output = fm.model(batch)
        loss = training_loss(output, batch, clean, record['metadata']['geometry_sites'], geometry_weight, pair_weight)
        rows.append(dict(id=record['id'], split=record['split'], t=float(batch['t'].item()),
                         **{k: float(v) for k,v in loss.items()}))
        predictions.append(output['final_rigids'].detach().cpu())
    means = {key: float(np.mean([r[key] for r in rows])) for key in loss}
    return dict(mean=means, records=rows), predictions


def train(args):
    out = Path(args.out).resolve()
    if out.exists():
        raise FileExistsError('Refusing to overwrite training output directory.')
    numeric = (args.lr, args.grad_clip, args.geometry_weight, args.pair_weight)
    if not all(math.isfinite(v) for v in numeric) or args.lr <= 0 or args.grad_clip <= 0 or min(numeric[2:]) < 0:
        raise ValueError('Invalid optimizer/loss hyperparameters.')
    if args.steps < 1 or args.eval_every < 1 or args.threads < 1:
        raise ValueError('steps, eval-every and threads must be positive.')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA unavailable.')
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    cfg = configure_metal_mode(load_cfg())
    records = load_records(args.manifest, cfg, args.smoke_test, args.max_tokens)
    fm = FlowMatching(model=Denoise(cfg), cfg=cfg)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if saved.get('purpose') == 'smoke_test_only' and not args.smoke_test:
        raise ValueError('A synthetic smoke checkpoint cannot initialize an experimental run.')
    fresh = load_compatible_checkpoint(fm, saved.get('state_dict', saved))
    parameters = freeze_base(fm)
    base_hash = state_hash(fm.state_dict())
    initial_adapter = {k: v.detach().clone() for k,v in fm.model.metal_adapter.state_dict().items()}
    fm.to(device)
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.)
    train_records = [r for r in records if r['split'] == 'train']
    validation = [r for r in records if r['split'] == 'validation']
    probe_records = validation or train_records
    probes = make_probes(fm, probe_records, device, args.seed + 100000)
    purpose = 'smoke_test_only' if args.smoke_test else 'experimental_adapter_finetune'
    provenance = [{k:v for k,v in r.items() if k not in ('clean','metadata')} |
                  {'source_kind':r['metadata']['source_kind'],'structure_sha256':r['metadata']['structure_sha256']}
                  for r in records]
    config = dict(arguments=vars(args), purpose=purpose, fresh_adapter=fresh, device=str(device),
                  trainable_parameters=sum(p.numel() for p in parameters), feature_version=FEATURE_VERSION,
                  checkpoint_sha256=digest(args.checkpoint), manifest_sha256=digest(args.manifest),
                  records=provenance, torch_version=torch.__version__,
                  evaluation_kind='held_out_reference_probes' if validation else 'training_reference_new_noise_probes',
                  objective='experimental aligned backbone/ligand denoising + pair distances + metal geometry',
                  model_config=OmegaConf.to_container(cfg, resolve=True),
                  source_hashes={str(p.relative_to(HERE)):digest(p) for p in
                                 [Path(__file__), HERE/'atomflow/gm/flow/metal_training.py',
                                  HERE/'atomflow/gm/flow/metal_geometry_loss.py', HERE/'atomflow/model/denoise.py',
                                  HERE/'atomflow/model/metal_adapter.py']})
    out.mkdir(parents=True)
    write_json(out/'config.json', config)
    started = time.perf_counter()
    before, initial_predictions = evaluate_probes(fm, probes, args.geometry_weight, args.pair_weight)
    write_json(out/'evaluation_before.json', before)
    print(f'{purpose}: {len(train_records)} train records, {len(validation)} validation records; '
          f'{config["trainable_parameters"]} trainable parameters; device={device}', flush=True)
    best = float('inf')
    def checkpoint(name, step):
        payload = dict(state_dict={k:v.detach().cpu().clone() for k,v in fm.state_dict().items()},
                       optimizer_state_dict=optimizer.state_dict(), step=step, purpose=purpose,
                       training_config=config, base_weights_sha256=base_hash)
        tmp = out/(name+'.tmp')
        torch.save(payload, tmp); tmp.replace(out/name)
    gradient_norms = []
    with (out/'train.jsonl').open('w', encoding='utf-8') as log:
        for step in range(1, args.steps+1):
            record = random.choice(train_records)
            clean = {k:v.to(device) for k,v in record['clean'].items()}
            t = float(torch.empty(()).uniform_(.05, 1.).item())
            batch = make_noisy_batch(fm, clean, t)
            conditioned = random.random() < .5
            if conditioned:
                with torch.no_grad():
                    batch['sc_cb_pos'] = self_condition_positions(fm.model(batch), batch)
            optimizer.zero_grad(set_to_none=True)
            losses = training_loss(fm.model(batch), batch, clean, record['metadata']['geometry_sites'],
                                   args.geometry_weight, args.pair_weight)
            if not all(torch.isfinite(v).all() for v in losses.values()):
                raise FloatingPointError('Nonfinite loss; optimizer not updated.')
            losses['total'].backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in parameters):
                raise FloatingPointError('Missing/nonfinite adapter gradient; optimizer not updated.')
            norm = torch.nn.utils.clip_grad_norm_(parameters, args.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            if any(not torch.isfinite(p).all() for p in parameters):
                raise FloatingPointError('Nonfinite adapter weights after update.')
            gradient_norms.append(float(norm))
            metrics = dict(step=step, record=record['id'], t=t, self_conditioned=conditioned,
                           grad_norm=float(norm), **{k:float(v.detach()) for k,v in losses.items()})
            log.write(json.dumps(metrics, allow_nan=False)+'\n'); log.flush()
            if step == 1 or step % args.eval_every == 0 or step == args.steps:
                evaluated, _ = evaluate_probes(fm, probes, args.geometry_weight, args.pair_weight)
                write_json(out/f'evaluation_step{step:05d}.json', evaluated)
                if validation and evaluated['mean']['total'] < best:
                    best = evaluated['mean']['total']; checkpoint('best_validation.pt', step)
                print(f'step={step}/{args.steps} loss={metrics["total"]:.6f} '
                      f'probe={evaluated["mean"]["total"]:.6f} grad_norm={float(norm):.6f}', flush=True)
    if state_hash(fm.state_dict()) != base_hash:
        raise RuntimeError('Frozen base weights changed.')
    checkpoint('last.pt', args.steps)
    after, final_predictions = evaluate_probes(fm, probes, args.geometry_weight, args.pair_weight)
    # Re-load the saved state and compare predictions on exactly the same input.
    reload_fm = FlowMatching(model=Denoise(cfg), cfg=cfg)
    reload_fresh = load_compatible_checkpoint(reload_fm, torch.load(out/'last.pt', map_location='cpu', weights_only=False)['state_dict'])
    freeze_base(reload_fm)
    reload_fm.to(device).eval()
    _, reloaded_predictions = evaluate_probes(reload_fm, probes, args.geometry_weight, args.pair_weight)
    reload_error = max(float((a-b).abs().max()) for a,b in zip(final_predictions,reloaded_predictions))
    reload_state_equal = all(torch.equal(v.detach().cpu(), reload_fm.state_dict()[k].detach().cpu())
                             for k,v in fm.state_dict().items())
    if reload_fresh or not reload_state_equal or not all(torch.allclose(a,b,rtol=1e-5,atol=1e-5)
                                                       for a,b in zip(final_predictions,reloaded_predictions)):
        raise RuntimeError(f'Checkpoint reload mismatch: state_equal={reload_state_equal}, max_abs_error={reload_error}.')
    delta = max(float((v.detach().cpu()-initial_adapter[k]).abs().max()) for k,v in fm.model.metal_adapter.state_dict().items())
    prediction_delta = max(float((a[...,4:]-b[...,4:]).abs().max()) for a,b in zip(initial_predictions,final_predictions))
    if delta == 0 or not any(g > 0 for g in gradient_norms):
        raise RuntimeError('Training failed to update adapter weights.')
    summary = dict(completed=True, purpose=purpose, steps=args.steps, total_seconds=time.perf_counter()-started,
                   base_weights_unchanged=True, adapter_max_abs_change=delta,
                   probe_coordinate_max_abs_change_A=prediction_delta, checkpoint_reload_max_abs_error=reload_error,
                   checkpoint_state_exact_match=reload_state_equal,
                   probe_loss_before=before['mean'], probe_loss_after=after['mean'],
                   evaluation_kind=config['evaluation_kind'],
                   limitations=['Prototype objective, not reproduction of the paper training recipe.',
                                'No protein side-chain donor tokens or binding validation.',
                                'Smoke results do not measure generalization.'])
    write_json(out/'summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--checkpoint', default=str(HERE/'checkpoint/atomflow.pt'))
    p.add_argument('--smoke-test', action='store_true')
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--grad-clip', type=float, default=1.)
    p.add_argument('--geometry-weight', type=float, default=1.)
    p.add_argument('--pair-weight', type=float, default=.1)
    p.add_argument('--eval-every', type=int, default=50)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', choices=['auto','cpu','cuda'], default='auto')
    p.add_argument('--max-tokens', type=int, default=256)
    p.add_argument('--threads', type=int, default=2)
    args = p.parse_args()
    if Path(args.out).exists():
        p.error('Refusing to overwrite training output directory.')
    try:
        train(args)
    except Exception as error:
        out = Path(args.out)
        if (out/'config.json').exists() and not (out/'summary.json').exists():
            write_json(out/'failure.json', dict(error_type=type(error).__name__, error=str(error)))
        raise


if __name__ == '__main__':
    main()

"""Explicit protocol transition for a train-only memorization diagnostic.

Transfer generator/optimizer/AMP/EMA intact, declare the changed training pool,
and start a NEW coverage ledger. This is not an in-place resume of old coverage.
"""
from .common import load_tensor_file
from .corpus import file_sha256
from .coverage_training import restore_rng
import json
from pathlib import Path


def initialize_train_subset(trainer,parent):
    evidence=trainer.config.get('initialization',{})
    if evidence.get('kind')!='explicit_train_subset_transition':
        raise ValueError('Subset transfer must be declared in the frozen configuration')
    if file_sha256(parent)!=evidence.get('parent_sha256'):
        raise ValueError('Parent checkpoint hash differs')
    source=Path(evidence['source_train_manifest'])
    if file_sha256(source)!=evidence['source_train_manifest_sha256']:
        raise ValueError('Source train manifest changed')
    saved=load_tensor_file(parent);protocol=saved['protocol']
    if saved['schema']!=trainer.schema or protocol['mode']!='reconstruction':
        raise ValueError('Expected a completed main reconstruction checkpoint')
    if protocol['manifest_sha256']!=evidence['source_train_manifest_sha256']:
        raise ValueError('Parent did not train on this declared source pool')
    if any(protocol['config'][k]!=trainer.config[k] for k in ('model','audio','train')):
        raise ValueError('Transfer cannot silently change model, audio or optimizer recipe')
    if protocol['center']!=trainer.center or protocol['context']!=trainer.context:
        raise ValueError('Context convention changed during transfer')
    source_data=json.loads(source.read_text(encoding='utf-8'))
    if source_data['data_protocol']['split']!='train':raise ValueError('Source must be train only')
    allowed={r['audio_sha256']:r['features'] for r in source_data['items'] if r['split']=='train'}
    if any(allowed.get(r['audio_sha256'])!=r['features'] for r in trainer.data.rows):
        raise ValueError('Subset contains an unknown/nontrain feature')
    if trainer.step or trainer.ledger.draws or trainer.schedule.cursor:
        raise ValueError('Protocol transition requires a fresh trainer/ledger')
    trainer.model.load_state_dict(saved['model'],strict=True)
    trainer.optimizer.load_state_dict(saved['optimizer']);trainer.scaler.load_state_dict(saved['scaler'])
    trainer.parent_updates=saved['parent_updates']+saved['step']
    # Newly constructed GAN critic/optimizer remain fresh. Restore the SAME
    # parent generator RNG in both branches, after all model construction.
    restore_rng(saved['rng'])

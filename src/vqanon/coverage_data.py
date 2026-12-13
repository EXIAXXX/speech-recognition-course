"""Context-aligned tiles and objectives for the explicit frame-coverage protocol."""
import functools
import math
from collections import defaultdict
import torch
import torch.nn.functional as F
from .common import load_tensor_file
from .features import read_manifest
from .corpus import file_sha256
from .training import d_loss, g_losses


def padded_slice(value, start, length, fill=0.):
    end = start+length
    real = value[..., max(0,start):min(value.size(-1),end)]
    return F.pad(real, (max(0,-start), max(0,end-value.size(-1))), value=fill)


class CoverageDataset:
    def __init__(self, manifest, config, center=128, context=32):
        self.manifest_path = str(manifest); self.digest = file_sha256(manifest)
        self.manifest = read_manifest(manifest); self.rows = self.manifest['items']
        if self.manifest.get('data_protocol',{}).get('split') != 'train' or any(r.get('split')!='train' for r in self.rows):
            raise ValueError('Coverage training accepts train features only')
        if self.manifest['audio_config'] != config['audio']:
            raise ValueError('Feature/training audio config mismatch')
        if center < 2 or center%2 or context < 0 or context%2:
            raise ValueError('Center/context must preserve even encoder grid')
        self.center, self.context = center, context
        self.hop = config['audio']['hop_length']; self.sr = config['audio']['sample_rate']
        self.lengths = [round(r['duration_seconds']*self.sr)//self.hop for r in self.rows]

    @functools.lru_cache(maxsize=8)
    def load(self, index):
        row = self.rows[index]; d = load_tensor_file(row['features'])
        n = d['mel'].size(-1)
        if n != self.lengths[index] or d['wave'].numel()//self.hop != n:
            raise ValueError('Cached lengths differ from frozen training manifest')
        if d['metadata']['audio_sha256'] != row['audio_sha256']:
            raise ValueError('Feature provenance mismatch')
        if d['audio_config'] != self.manifest['audio_config']:
            raise ValueError('Per-record feature configuration mismatch')
        if not all(torch.isfinite(d[k]).all() for k in ('mel','prosody','wave','speaker')):
            raise ValueError('Nonfinite cached feature')
        return d

    def batch(self, tiles, device):
        fields = defaultdict(list); width = self.center+2*self.context
        for index, start, valid in tiles:
            d = self.load(index); n = self.lengths[index]; left = start-self.context
            if start%2 or valid != min(self.center,n-start) or valid < 1:
                raise ValueError('Invalid tile or changed length')
            fields['mel'].append(padded_slice(d['mel'],left,width,math.log(1e-5)))
            fields['prosody'].append(padded_slice(d['prosody'],left,width))
            fields['speaker'].append(d['speaker'])
            fields['target_mel'].append(padded_slice(d['mel'],start,self.center,math.log(1e-5)))
            fields['wave'].append(padded_slice(d['wave'],start*self.hop,self.center*self.hop))
            frame_mask = torch.arange(self.center)<valid
            fields['frame_mask'].append(frame_mask)
            code_mask = torch.zeros(width)
            code_mask[self.context:self.context+valid] = 1
            fields['code_weights'].append(code_mask.reshape(-1,2).mean(-1))
            # Keep real waveform context (including a partial final hop) for
            # Mel analysis; padded output samples never enter any objective.
            positions = torch.arange(width*self.hop)+left*self.hop
            fields['source_wave_mask'].append((positions>=0)&(positions<d['wave'].numel()))
            fields['valid'].append(torch.tensor(valid))
        return {key:torch.stack(values).to(device) for key,values in fields.items()}


def reconstruction_terms(fake_full, batch, mel_fn, stft_fn, context, hop):
    """Mask physical padding before STFT, then score valid central frames only."""
    physical = fake_full.float()*batch['source_wave_mask']
    predicted, _ = mel_fn(physical)
    center_frames = batch['target_mel'].size(-1)
    predicted = predicted[:,:,context:context+center_frames]
    mask = batch['frame_mask'][:,None]
    # Normalize each recording by its own valid labels, then average tiles.
    mel = (((predicted-batch['target_mel']).abs()*mask).sum((1,2)) /
           (mask.sum((1,2))*predicted.size(1))).mean()
    fake = physical[:,context*hop:(context+center_frames)*hop]
    spectral = fake.new_zeros(())
    for valid in batch['valid'].unique().tolist():
        selected = batch['valid']==valid
        value,_ = stft_fn(fake[selected,:valid*hop],batch['wave'][selected,:valid*hop])
        spectral = spectral + value*(selected.sum()/len(fake))
    return mel, spectral, fake


def discriminator_terms(bank, fake, batch, hop, generator=False):
    """Crop every GAN and feature-matching input to its real central duration."""
    adversarial = fake.new_zeros((),dtype=torch.float32); matching = adversarial
    for valid in batch['valid'].unique().tolist():
        selected = batch['valid']==valid; weight = selected.sum()/len(fake)
        real = batch['wave'][selected,:valid*hop]; generated = fake[selected,:valid*hop]
        if generator:
            with torch.no_grad(): real_results = bank(real)
            adv, fm = g_losses(real_results, bank(generated))
            adversarial = adversarial+weight*adv; matching = matching+weight*fm
        else:
            adversarial = adversarial+weight*d_loss(bank(real),bank(generated.detach()))
    return adversarial,matching


class CoverageLedger:
    """Committed supervision only. Ranges record unique cached frame positions."""
    def __init__(self):
        self.draws=0; self.frames=0; self.updates=0; self.ranges={}

    def commit(self,tiles):
        for index,start,valid in tiles:
            spans=self.ranges.get(index,[])+[(start,start+valid)]
            merged=[]
            for a,b in sorted(spans):
                if merged and a<=merged[-1][1]:merged[-1]=(merged[-1][0],max(b,merged[-1][1]))
                else:merged.append((a,b))
            self.ranges[index]=merged;self.frames+=valid;self.draws+=1
        self.updates+=1

    @property
    def unique_frames(self):
        return sum(b-a for spans in self.ranges.values() for a,b in spans)

    def state_dict(self):
        return dict(draws=self.draws,frames=self.frames,updates=self.updates,ranges=self.ranges)

    def load_state_dict(self,state):
        self.draws=state['draws'];self.frames=state['frames'];self.updates=state['updates']
        self.ranges={int(i):[tuple(x) for x in spans] for i,spans in state['ranges'].items()}

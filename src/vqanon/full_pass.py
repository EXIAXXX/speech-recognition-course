"""Deterministic frame-coverage schedule, with transactional update cursors.

This is a new protocol primitive. Historical replacement samplers are unchanged.
"""
import hashlib
import json
import random


def recording_tiles(frames, center_frames=128):
    """Cover every cached frame with even starts; last tile can overlap/pad.

    Tuples contain (start_frame, valid_center_frames). Trailing waveform samples
    beyond floor(samples/hop) are outside this protocol and must be disclosed.
    """
    if frames < 1 or center_frames < 2 or center_frames % 2:
        raise ValueError('Positive length and positive even center width required')
    starts = list(range(0, max(1, frames-center_frames+1), center_frames))
    if starts[-1]+center_frames < frames:
        tail = max(0, (frames-center_frames+1)//2*2)
        if tail != starts[-1]: starts.append(tail)
    return [(start, min(center_frames, frames-start)) for start in starts]


class FullPassSchedule:
    """Reserve fixed tiles; commit only after a successful optimizer update.

    An update never crosses a pass boundary. The final effective batch may be
    smaller. Resume serializes epoch/cursor and a dataset/protocol fingerprint;
    an outstanding reservation is deliberately not checkpointable.
    """
    def __init__(self, frame_counts, manifest_sha256, seed=1101, center_frames=128):
        if not frame_counts or not manifest_sha256:
            raise ValueError('Nonempty training lengths and manifest digest required')
        self.base = [(i,start,valid) for i,n in enumerate(frame_counts)
                     for start,valid in recording_tiles(n,center_frames)]
        payload = dict(frame_counts=list(frame_counts), manifest_sha256=manifest_sha256,
                       seed=seed, center_frames=center_frames, schema=1)
        self.fingerprint = hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
        self.seed = seed; self.epoch = 0; self.cursor = 0; self.pending = None
        self._shuffle()

    def _shuffle(self):
        self.order = list(range(len(self.base)))
        random.Random(f'full-pass-v1:{self.seed}:{self.epoch}').shuffle(self.order)

    def begin(self, count):
        if count < 1 or self.pending is not None:
            raise ValueError('Positive batch size and no outstanding reservation required')
        if self.cursor == len(self.base):
            self.epoch += 1; self.cursor = 0; self._shuffle()
        end = min(self.cursor+count,len(self.base))
        self.pending = end
        return [self.base[self.order[p]] for p in range(self.cursor,end)]

    def commit(self):
        if self.pending is None: raise RuntimeError('Nothing reserved')
        self.cursor = self.pending; self.pending = None

    def rollback(self):
        self.pending = None

    def state_dict(self):
        if self.pending is not None: raise RuntimeError('Commit/rollback before saving cursor')
        return dict(fingerprint=self.fingerprint,epoch=self.epoch,cursor=self.cursor)

    def load_state_dict(self,state):
        if self.pending is not None: raise RuntimeError('Cannot restore during a reservation')
        if state['fingerprint'] != self.fingerprint:
            raise ValueError('Training manifest, lengths or scheduling protocol changed')
        if not isinstance(state['epoch'],int) or not isinstance(state['cursor'],int):
            raise ValueError('Integer epoch/cursor required')
        if state['epoch'] < 0 or not 0 <= state['cursor'] <= len(self.base):
            raise ValueError('Invalid epoch/cursor')
        self.epoch = state['epoch']; self.cursor = state['cursor']; self._shuffle()

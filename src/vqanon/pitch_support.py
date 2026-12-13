"""Conservative short low-F0 gap repair, using independent waveform evidence."""
import numpy as np

RECIPE = {'name':'low_pitch_gap_consensus_v1','sr':8000,'frame_length':1024,'hop_length':80,
    'fmin':50,'fmax':500,'min_voiced_probability':.8,'max_gap_frames':12,
    'max_fill_f0':90,'max_anchor_f0':110,'max_anchor_difference_semitones':2,
    'min_relative_energy':.05}


def fill_short_low_gaps(original, auxiliary, probability, energy):
    """Change only zero-F0 runs <=120ms, bounded by consistent voiced anchors.

    Both anchors must be <=110Hz; every filled frame needs pYIN>=.8 and
    F0<=90Hz within2semitones of the interpolated anchors. Never bridge a
    long pause or rewrite any existing nonzero F0. Source energy guards silence.
    """
    original,auxiliary,probability,energy=[np.asarray(v) for v in [original,auxiliary,probability,energy]]
    if original.ndim!=1 or not all(v.shape==original.shape for v in [auxiliary,probability,energy]):
        raise ValueError('Use aligned one-dimensional source-grid features')
    if not all(np.isfinite(v).all() for v in [original,auxiliary,probability,energy]):
        raise ValueError('Pitch evidence must be finite')
    result=original.copy(); voiced=original>0
    energy_floor=.05*np.median(energy[voiced]) if voiced.any() else np.inf
    transitions=np.diff(np.r_[False,~voiced,False].astype(int))
    for start,end in zip(np.flatnonzero(transitions==1),np.flatnonzero(transitions==-1)):
        if start==0 or end==len(original) or end-start>12:continue
        anchors=original[[start-1,end]]
        if np.any(anchors>110) or np.any(anchors<=0):continue
        if abs(12*np.log2(anchors[1]/anchors[0]))>2:continue
        predicted=np.exp(np.linspace(np.log(anchors[0]),np.log(anchors[1]),end-start+2)[1:-1])
        values=auxiliary[start:end]
        error=np.abs(12*np.log2(np.maximum(values,1)/predicted))
        valid=(probability[start:end]>=.8)&(values>=50)&(values<=90)&(error<=2)&(energy[start:end]>=energy_floor)
        result[start:end]=np.where(valid,values,result[start:end])
    return result


def auxiliary_pitch(wave, frames):
    import librosa
    resampled=librosa.resample(np.asarray(wave,dtype=np.float32),orig_sr=16000,target_sr=8000)
    f0,voiced,probability=librosa.pyin(resampled,sr=8000,frame_length=1024,hop_length=80,
        fmin=50,fmax=500,fill_na=0.)
    def align(values):
        return np.pad(values,(0,max(0,frames-len(values))),mode='edge')[:frames].astype(np.float32)
    return align(np.where(voiced,f0,0.)),align(np.nan_to_num(probability))

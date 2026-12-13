"""Differentiable train-only phonetic feature supervision through a frozen ASR.

Using this recognizer for training means its later WER is no longer an
independent evaluation. No ASR transcript is substituted into generated audio.
"""
import torch
import torch.nn.functional as F
from torch import nn


class FrozenSpeechFeatureLoss(nn.Module):
    def __init__(self, recognizer, layers=6):
        super().__init__()
        self.recognizer=recognizer.eval().requires_grad_(False)
        self.layers=layers

    def train(self,mode=True):
        super().train(mode)
        self.recognizer.eval()
        return self

    def features(self,wave):
        return self.recognizer.extract_features(wave,num_layers=self.layers)[0][-1]

    def forward(self,prediction,teacher):
        if prediction.shape!=teacher.shape or prediction.ndim!=2:
            raise ValueError('Matching batch waveforms required')
        estimate=self.features(prediction.float())
        with torch.no_grad():reference=self.features(teacher.detach().float())
        # Feature matching, without forcing a decoded word sequence or
        # waveform phase. Frame lengths are identical on both sides.
        return (1-F.cosine_similarity(estimate,reference,dim=-1)).mean()

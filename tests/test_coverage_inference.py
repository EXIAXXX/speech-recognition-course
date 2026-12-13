import torch
import pytest
from vqanon.coverage_inference import reconstruct_utterance


class PairGrid(torch.nn.Module):
    def forward(self,mel,prosody,speaker):
        # Emulate2x content reconstruction; an odd total would rescale the grid.
        assert mel.size(-1)%2==0
        value=mel[:,:1].unfold(-1,2,2).mean(-1).repeat_interleave(2,-1)
        return value[:,0].repeat_interleave(8,-1),None,None


@pytest.mark.parametrize('frames',[1,17,32,129])
def test_odd_utterance_keeps_every_existing_pair_and_returns_exact_duration(frames):
    model=PairGrid().eval()
    data=dict(mel=torch.arange(frames,dtype=torch.float32)[None],prosody=torch.zeros(2,frames),speaker=torch.ones(3))
    wave=reconstruct_utterance(model,data,'cpu',hop=8,context=8)
    assert wave.shape==(frames*8,)
    pairs=frames//2
    expected=torch.arange(pairs,dtype=torch.float32)*2+.5
    assert torch.equal(wave[:pairs*16],expected.repeat_interleave(16))
    # Waveform/reference fields are not allowed to leak into synthesis.
    data['wave']=torch.full((frames*8,),float('nan'))
    assert torch.equal(wave,reconstruct_utterance(model,data,'cpu',hop=8,context=8))


def test_bad_conditions_and_training_mode_are_rejected():
    data=dict(mel=torch.ones(1,17),prosody=torch.zeros(2,17),speaker=torch.ones(3))
    with pytest.raises(ValueError,match='eval'):reconstruct_utterance(PairGrid(),data,'cpu',hop=8)
    data['prosody'][0,0]=float('nan')
    with pytest.raises(ValueError,match='Nonfinite'):reconstruct_utterance(PairGrid().eval(),data,'cpu',hop=8)

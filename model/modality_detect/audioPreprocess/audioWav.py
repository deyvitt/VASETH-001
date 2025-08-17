import torch
import torchaudio
import torch.nn as nn

class AudioProcessor(nn.Module):
    def __init__(self, n_mfcc=40):
        super().__init__()
        self.n_mfcc = n_mfcc
        self.mfcc = torchaudio.transforms.MFCC(
            n_mfcc=n_mfcc,
            melkwargs={"n_fft": 400, "hop_length": 160}
        )
    
    def forward(self, waveform):
        # waveform: [batch, samples]
        mfcc_features = self.mfcc(waveform)
        return mfcc_features.transpose(1, 2)  # [batch, seq_len, features] 
"""
EEG-speech matching (paper Sec. 2.1).

  e_t = f_EEG(E_t) in R^d,   a_t^(i) = f_speech(A_t^(i)) in R^d   (d = 64)
  r_t^(i) = corr(e_t, a_t^(i))  (Pearson over the d dimensions)
  L_match = CE([r_t^(1), r_t^(2)], y_t)          - raw correlations, as written in the paper
  f_speech = pretrained wav2vec 2.0 features (pre-extracted, extract_w2v.py) + 1x1 convolutional projection

EEG encoders f_EEG:
  cnnt   : CNNT of Bollens et al. (Sci. Rep. 2025, ref. [23]) - N = 10 blocks, each block
           (1) convolution module: Conv1d with 64 filters, temporal kernel 64 -> LayerNorm -> GELU, skip connection
           (2) multi-head self-attention, h = 8 heads, skip connection
           (3) feed-forward: two fully connected layers, 4x expansion, skip connection
  fctnet : FCTNet (ref. [14], Ding et al., IEEE TBME 2025), the EEG encoder used by SGAD, implemented from that
           paper: frequency attention -> channel attention -> temporal attention (see FCTNet below). Default.
  cnnt_lite : deviation - see CNNTLite below.

Not specified anywhere (choices made here): how the encoder output sequence becomes e_t in R^d (mean over time),
how a_t becomes a vector (mean over time of the 1x1-conv projection), 'same' padding, post-norm LayerNorm in the
attention / feed-forward sub-layers of CNNT, dropout 0.1, the input of CNNT's first convolution (all
sub-band x channel signals stacked), the FCTNet details listed in its docstring.
"""

import math

import torch
import torch.nn as nn


def pearson(a, b, dim=-1):
    a = a - a.mean(dim, keepdim=True)
    b = b - b.mean(dim, keepdim=True)
    # eps inside the square root: norm() has an undefined gradient at a zero vector (NaN in training)
    return (a * b).sum(dim) / torch.sqrt((a * a).sum(dim) * (b * b).sum(dim) + 1e-8)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=4096):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, x):                                           # (B, L, D)
        return x + self.pe[: x.size(1)]


# ------------------------------------------------------------------ CNNT (ref. [23])
class CNNTBlock(nn.Module):
    def __init__(self, n_in, d_model=64, kernel=64, heads=8, dropout=0.1):
        super().__init__()
        # explicit 'same' padding (left (k-1)//2, right k//2): identical to padding="same", but avoids PyTorch's
        # warning / extra zero-padded copy for even kernel lengths such as 64
        self.pad = nn.ConstantPad1d(((kernel - 1) // 2, kernel // 2), 0.0)
        self.conv = nn.Conv1d(n_in, d_model, kernel)
        self.skip = nn.Identity() if n_in == d_model else nn.Conv1d(n_in, d_model, 1)
        self.ln_conv = nn.LayerNorm(d_model)
        self.act = nn.GELU()
        self.attn = nn.MultiheadAttention(d_model, heads, dropout=dropout, batch_first=True)
        self.ln_attn = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(4 * d_model, d_model))
        self.ln_ff = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):                                           # (B, n_in, T) -> (B, d, T)
        h = self.act(self.ln_conv(self.conv(self.pad(x)).transpose(1, 2))).transpose(1, 2)
        x = self.skip(x) + h                                        # (1) convolution module + skip
        s = x.transpose(1, 2)
        s = self.ln_attn(s + self.drop(self.attn(s, s, s, need_weights=False)[0]))   # (2) MHSA + skip
        s = self.ln_ff(s + self.drop(self.ff(s)))                                    # (3) feed-forward + skip
        return s.transpose(1, 2)


class CNNT(nn.Module):
    """(B, N, C, T) -> sequence (B, T, d)."""

    def __init__(self, n_bands, n_ch, d_model=64, n_blocks=10, kernel=64, heads=8, dropout=0.1):
        super().__init__()
        self.blocks = nn.Sequential(*[CNNTBlock(n_bands * n_ch if i == 0 else d_model, d_model, kernel, heads,
                                                dropout) for i in range(n_blocks)])

    def forward(self, x):
        return self.blocks(x.flatten(1, 2)).transpose(1, 2)


# ------------------------------------------------------------------ FCTNet (ref. [14])
class FCTNet(nn.Module):
    """
    FCTNet of Ding et al., IEEE TBME 2025 (ref. [14]), Sec. III-B and Fig. 3. (B, N, C, T) -> sequence (B, T, d).

      FA  E_f = sum_b sigmoid(W_f[b]) * E'_b                      (eq. 6; one trainable weight per sub-band)
      CA  v = Var_t(E_f);  W_c = sigmoid(W2 ReLU(W1 zscore(v)));  E_c = W_c * E_f      (eqs. 7-8)
      TA  X_l = Dropout_0.5(ReLU(Conv_l(X_{l-1}))), kernel 17, same padding, 2d -> 4d -> d channels (eq. 9)
          E_e = LN(MHSA(X_3^T) W_O) + X_3^T, h = 8 heads, d_h = d / h                (eqs. 10-13)
    Not given in the paper (choices made here): the hidden width of the CA layers (C // 4), W_f initialised to 0
    (all bands weighted 0.5), z-score over the channels of each sample, no positional encoding (none is described),
    attention without dropout.
    Deviation: Q, K, V are projected from LayerNorm(X_3) instead of X_3 (the residual "+ X_3" and the output LN of
    eq. 13 are unchanged). Without it the ReLU convolution outputs grow without bound during training (the Pearson
    loss is scale-invariant), the attention logits reach ~1e10 and the attention backward returns NaN.
    """

    def __init__(self, n_bands, n_ch, d_model=64, heads=8, kernel=17, dropout=0.5):
        super().__init__()
        self.w_f = nn.Parameter(torch.zeros(n_bands))                              # FA band weights
        self.ca = nn.Sequential(nn.Linear(n_ch, n_ch // 4), nn.ReLU(),             # CA: W1, ReLU, W2, sigmoid
                                nn.Linear(n_ch // 4, n_ch), nn.Sigmoid())
        convs, c_in = [], n_ch
        for c_out in (2 * d_model, 4 * d_model, d_model):                          # TA: 3 temporal convolutions
            convs += [nn.Conv1d(c_in, c_out, kernel, padding=kernel // 2), nn.ReLU(), nn.Dropout(dropout)]
            c_in = c_out
        self.convs = nn.Sequential(*convs)
        self.attn = nn.MultiheadAttention(d_model, heads, batch_first=True)        # W_Q, W_K, W_V, W_O
        self.ln_in = nn.LayerNorm(d_model)                                         # deviation, see docstring
        self.ln = nn.LayerNorm(d_model)

    def forward(self, x):
        e_f = (torch.sigmoid(self.w_f)[None, :, None, None] * x).sum(1)           # (B, C, T)   FA
        v = e_f.var(-1)                                                            # (B, C)
        v = (v - v.mean(-1, keepdim=True)) / (v.std(-1, keepdim=True) + 1e-6)
        e_c = self.ca(v)[:, :, None] * e_f                                         # (B, C, T)   CA
        x3 = self.convs(e_c).transpose(1, 2)                                       # (B, T, d)   TA
        h = self.ln_in(x3)
        return self.ln(self.attn(h, h, h, need_weights=False)[0]) + x3


# ------------------------------------------------------------------ CNNT-lite (deviation)
class CNNTLite(nn.Module):
    """
    NOT the published CNNT: the lighter conv + Transformer encoder of the earlier adapted SGAD version, which is
    the only EEG encoder that learned the EEG-speech matching on AASD (the faithful CNNT stayed at chance).
    Two temporal convolutions (kernel 9, BatchNorm, GELU; the second with stride 2) over all sub-band x channel
    inputs, sinusoidal positions, a 2-layer pre-norm Transformer (4 heads). (B, N, C, T) -> (B, T/2, d).
    """

    def __init__(self, n_bands, n_ch, d_model=64, heads=4, layers=2, dropout=0.2):
        super().__init__()
        self.front = nn.Sequential(
            nn.Conv1d(n_bands * n_ch, d_model, 9, padding=4), nn.BatchNorm1d(d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(d_model, d_model, 9, padding=4, stride=2), nn.BatchNorm1d(d_model), nn.GELU(),
            nn.Dropout(dropout))
        self.pos = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(d_model, heads, 2 * d_model, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False)

    def forward(self, x):
        return self.tf(self.pos(self.front(x.flatten(1, 2)).transpose(1, 2)))


# ------------------------------------------------------------------ matching model
class MatchModel(nn.Module):
    def __init__(self, encoder, n_bands, n_ch, speech_dim, d_model=64):
        super().__init__()
        self.eeg = {"cnnt": CNNT, "fctnet": FCTNet, "cnnt_lite": CNNTLite}[encoder](n_bands, n_ch, d_model)
        self.speech = nn.Conv1d(speech_dim, d_model, 1)                  # 1x1 convolutional projection

    def forward(self, eeg, speech):
        """eeg (B, N, C, T), speech (B, 2, Ds, T) -> e (B, d), r (B, 2), delta (B,) = r2 - r1."""
        e = self.eeg(eeg).mean(1).float()                               # Pearson in fp32 under autocast
        B = speech.shape[0]
        a = self.speech(speech.flatten(0, 1)).mean(-1).reshape(B, 2, -1).float()
        r = pearson(e[:, None], a)
        return {"e": e, "r": r, "delta": r[:, 1] - r[:, 0]}

"""from https://github.com/jaywalnut310/glow-tts"""

import math

import torch
import torch.nn as nn  # pylint: disable=consider-using-from-import
from einops import rearrange

import matcha.utils as utils  # pylint: disable=consider-using-from-import
from matcha.utils.model import sequence_mask

log = utils.get_pylogger(__name__)


class LayerNorm(nn.Module):
    def __init__(self, channels, eps=1e-4):
        super().__init__()
        self.channels = channels
        self.eps = eps

        self.gamma = torch.nn.Parameter(torch.ones(channels))
        self.beta = torch.nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        # fp32 island (audit C2): under CUDA fp16 autocast an fp16 input gave an fp16 mean and fp16 x - mean;
        # now the statistics and the affine are computed in fp32. In fp32 the ops, their order and the values
        # are unchanged (.float() and .to() of an fp32 tensor return it as is). The output keeps the dtype the
        # old code produced: fp32 under autocast (rsqrt autocasts to fp32), the input's dtype otherwise.
        out_dtype = torch.promote_types(x.dtype, self.gamma.dtype)
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            n_dims = len(x.shape)
            mean = torch.mean(x, 1, keepdim=True)
            variance = torch.mean((x - mean) ** 2, 1, keepdim=True)

            x = (x - mean) * torch.rsqrt(variance + self.eps)

            shape = [1, -1] + [1] * (n_dims - 2)
            x = x * self.gamma.float().view(*shape) + self.beta.float().view(*shape)
        return x.to(out_dtype)


class ConvReluNorm(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, kernel_size, n_layers, p_dropout):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.n_layers = n_layers
        self.p_dropout = p_dropout

        self.conv_layers = torch.nn.ModuleList()
        self.norm_layers = torch.nn.ModuleList()
        self.conv_layers.append(torch.nn.Conv1d(in_channels, hidden_channels, kernel_size, padding=kernel_size // 2))
        self.norm_layers.append(LayerNorm(hidden_channels))
        self.relu_drop = torch.nn.Sequential(torch.nn.ReLU(), torch.nn.Dropout(p_dropout))
        for _ in range(n_layers - 1):
            self.conv_layers.append(
                torch.nn.Conv1d(hidden_channels, hidden_channels, kernel_size, padding=kernel_size // 2)
            )
            self.norm_layers.append(LayerNorm(hidden_channels))
        self.proj = torch.nn.Conv1d(hidden_channels, out_channels, 1)
        self.proj.weight.data.zero_()
        self.proj.bias.data.zero_()

    def forward(self, x, x_mask):
        x_org = x
        for i in range(self.n_layers):
            x = self.conv_layers[i](x * x_mask)
            x = self.norm_layers[i](x)
            x = self.relu_drop(x)
        x = x_org + self.proj(x)
        return x * x_mask


def dp_stress_embedding(n, dim, seed):
    """S5 (research/35 §2): ``nn.Embedding(n, dim)`` with ``nn.Embedding``'s own N(0, 1) init, drawn from a private
    CPU generator seeded with ``seed``, inside ``torch.random.fork_rng``. No global RNG stream (CPU or CUDA) is
    read or advanced, so every other module gets the same initial weights as without it."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.random.fork_rng(devices=[]):
        weight = torch.randn(n, dim, generator=generator, device="cpu")
        return torch.nn.Embedding(n, dim, _weight=weight)


class DurationPredictor(nn.Module):
    def __init__(self, in_channels, filter_channels, kernel_size, p_dropout, extra_channels=0, out_channels=1):
        """``extra_channels`` (S5, research/35 §2): the first layer takes that many more input channels (the
        stress embedding), concatenated after ``in_channels``. The layer is built exactly as without them (same
        shape, same random draws); the weights of the extra channels are ``conv_1_extra``, (filter_channels,
        extra_channels, kernel_size), zero and bias-free, created with ``torch.zeros`` (no random numbers). The
        convolution is linear in its input channels, so ``conv_1(x) + conv1d(e, conv_1_extra)`` is the widened
        layer applied to ``cat([x, e])``; with zero extra weights the second term is exactly 0 and the output is
        bitwise the output without them. 0 (every other arm) creates nothing.

        ``out_channels`` (M1, docs/collab/contract/M1-brief.md §3.2): the width of the final 1x1 projection, as
        upstream SFM's ``output_channels`` (ydqmkkx/ShallowFlowMatching-TTS 4b8b06d, text_encoder.py:72-83). The
        SFM head ``proj_sfm`` uses ``n_feats + 2``; 1 (the default, every duration predictor) is unchanged."""
        super().__init__()
        self.in_channels = in_channels
        self.filter_channels = filter_channels
        self.p_dropout = p_dropout

        self.drop = torch.nn.Dropout(p_dropout)
        self.conv_1 = torch.nn.Conv1d(in_channels, filter_channels, kernel_size, padding=kernel_size // 2)
        self.norm_1 = LayerNorm(filter_channels)
        self.conv_2 = torch.nn.Conv1d(filter_channels, filter_channels, kernel_size, padding=kernel_size // 2)
        self.norm_2 = LayerNorm(filter_channels)
        self.proj = torch.nn.Conv1d(filter_channels, out_channels, 1)
        self.extra_channels = extra_channels
        if extra_channels > 0:
            self.conv_1_extra = torch.nn.Parameter(torch.zeros(filter_channels, extra_channels, kernel_size))

    def forward(self, x, x_mask, extra=None):
        """x: (B, in_channels, T_text); x_mask: (B, 1, T_text); extra: (B, extra_channels, T_text), required exactly
        when ``extra_channels > 0``. Returns logw (B, 1, T_text)."""
        if (extra is None) != (self.extra_channels == 0):
            raise ValueError(
                f"this duration predictor takes {self.extra_channels} extra input channels; got "
                f"{'none' if extra is None else tuple(extra.shape)}"
            )
        x = self.conv_1(x * x_mask)
        if extra is not None:
            x = x + torch.nn.functional.conv1d(extra * x_mask, self.conv_1_extra, padding=self.conv_1.padding)
        x = torch.relu(x)
        x = self.norm_1(x)
        x = self.drop(x)
        x = self.conv_2(x * x_mask)
        x = torch.relu(x)
        x = self.norm_2(x)
        x = self.drop(x)
        x = self.proj(x * x_mask)
        return x * x_mask


def build_sfm_heads(seed, hidden, n_feats, filter_channels, kernel_size, p_dropout):
    """M1 (docs/collab/contract/M1-brief.md §3.2 item 2): SFM's coarse projection ``proj_mu`` (Conv1d hidden ->
    n_feats, k1) and its head ``proj_sfm`` (``DurationPredictor(hidden, filter_channels, kernel_size, p_dropout,
    out_channels=n_feats + 2)``), in upstream's order (text_encoder.py:385-392 at 4b8b06d), with PyTorch's stock
    default inits drawn from the global CPU generator seeded with ``seed`` (``matcha.adapter.m1_init_seed``) inside
    ``torch.random.fork_rng``: the global RNG streams are left exactly as they were, so every other module of the model
    initialises as without them (gate D0b). Only the CPU default generator is seeded, never ``torch.manual_seed``,
    which would also reseed the CUDA generators that ``fork_rng(devices=[])`` doesn't restore (the D1 head's rule)."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"the M1 heads' init seed must be a non-negative int, got {seed!r}")
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        proj_mu = torch.nn.Conv1d(hidden, n_feats, 1)
        proj_sfm = DurationPredictor(hidden, filter_channels, kernel_size, p_dropout, out_channels=n_feats + 2)
    return proj_mu, proj_sfm


class RotaryPositionalEmbeddings(nn.Module):
    """
    ## RoPE module

    Rotary encoding transforms pairs of features by rotating in the 2D plane.
    That is, it organizes the $d$ features as $\frac{d}{2}$ pairs.
    Each pair can be considered a coordinate in a 2D plane, and the encoding will rotate it
    by an angle depending on the position of the token.
    """

    CACHE_LEN = 4096  # phoneme tokens (with blanks); SWARA utterances stay far below this

    def __init__(self, d: int, base: int = 10_000):
        r"""
        * `d` is the number of features $d$
        * `base` is the constant used for calculating $\Theta$
        """
        super().__init__()

        self.base = base
        self.d = int(d)
        # A7 (e): non-persistent buffers (built lazily in _build_cache), so .to()/.cuda() move them with the
        # module and state_dict keys stay as they were
        self.register_buffer("cos_cached", None, persistent=False)
        self.register_buffer("sin_cached", None, persistent=False)

    def _build_cache(self, x: torch.Tensor):
        r"""
        Cache $\cos$ and $\sin$ values
        """
        # Return if cache is already built
        if self.cos_cached is not None and x.shape[0] <= self.cos_cached.shape[0]:
            return

        # Build for at least CACHE_LEN positions at once. The cached values per position don't depend on the
        # cache length, but a cache that grows with the longest sequence seen so far makes torch.compile
        # recompile on every new maximum and gives a process-history-dependent graph, so a resumed run
        # compiles different kernels than an uninterrupted one (docs/ROUND1.md; s5b compile resume test).
        seq_len = max(x.shape[0], self.CACHE_LEN)

        # $\Theta = {\theta_i = 10000^{-\frac{2(i-1)}{d}}, i \in [1, 2, ..., \frac{d}{2}]}$
        theta = 1.0 / (self.base ** (torch.arange(0, self.d, 2).float() / self.d)).to(x.device)

        # Create position indexes `[0, 1, ..., seq_len - 1]`
        seq_idx = torch.arange(seq_len, device=x.device).float().to(x.device)

        # Calculate the product of position index and $\theta_i$
        idx_theta = torch.einsum("n,d->nd", seq_idx, theta)

        # Concatenate so that for row $m$ we have
        # $[m \theta_0, m \theta_1, ..., m \theta_{\frac{d}{2}}, m \theta_0, m \theta_1, ..., m \theta_{\frac{d}{2}}]$
        idx_theta2 = torch.cat([idx_theta, idx_theta], dim=1)

        # Cache them
        self.cos_cached = idx_theta2.cos()[:, None, None, :]
        self.sin_cached = idx_theta2.sin()[:, None, None, :]

    def _neg_half(self, x: torch.Tensor):
        # $\frac{d}{2}$
        d_2 = self.d // 2

        # Calculate $[-x^{(\frac{d}{2} + 1)}, -x^{(\frac{d}{2} + 2)}, ..., -x^{(d)},
        #             x^{(1)}, x^{(2)}, ..., x^{(\frac{d}{2})}]$
        return torch.cat([-x[:, :, :, d_2:], x[:, :, :, :d_2]], dim=-1)

    def forward(self, x: torch.Tensor):
        """
        * `x` is the Tensor at the head of a key or a query with shape `[seq_len, batch_size, n_heads, d]`
        """
        # Cache $\cos$ and $\sin$ values
        x = rearrange(x, "b h t d -> t b h d")

        self._build_cache(x)

        # Split the features, we can choose to apply rotary embeddings only to a partial set of features.
        x_rope, x_pass = x[..., : self.d], x[..., self.d :]

        # Calculate
        # $[-x^{(\frac{d}{2} + 1)}, -x^{(\frac{d}{2} + 2)}, ..., -x^{(d)}, x^{(1)}, x^{(2)}, ..., x^{(\frac{d}{2})}]$
        neg_half_x = self._neg_half(x_rope)

        x_rope = (x_rope * self.cos_cached[: x.shape[0]]) + (neg_half_x * self.sin_cached[: x.shape[0]])

        return rearrange(torch.cat((x_rope, x_pass), dim=-1), "t b h d -> b h t d")


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        channels,
        out_channels,
        n_heads,
        heads_share=True,
        p_dropout=0.0,
        proximal_bias=False,
        proximal_init=False,
    ):
        super().__init__()
        assert channels % n_heads == 0

        self.channels = channels
        self.out_channels = out_channels
        self.n_heads = n_heads
        self.heads_share = heads_share
        self.proximal_bias = proximal_bias
        self.p_dropout = p_dropout

        self.k_channels = channels // n_heads
        self.conv_q = torch.nn.Conv1d(channels, channels, 1)
        self.conv_k = torch.nn.Conv1d(channels, channels, 1)
        self.conv_v = torch.nn.Conv1d(channels, channels, 1)

        # from https://nn.labml.ai/transformers/rope/index.html
        self.query_rotary_pe = RotaryPositionalEmbeddings(self.k_channels * 0.5)
        self.key_rotary_pe = RotaryPositionalEmbeddings(self.k_channels * 0.5)

        self.conv_o = torch.nn.Conv1d(channels, out_channels, 1)
        self.drop = torch.nn.Dropout(p_dropout)

        torch.nn.init.xavier_uniform_(self.conv_q.weight)
        torch.nn.init.xavier_uniform_(self.conv_k.weight)
        if proximal_init:
            self.conv_k.weight.data.copy_(self.conv_q.weight.data)
            self.conv_k.bias.data.copy_(self.conv_q.bias.data)
        torch.nn.init.xavier_uniform_(self.conv_v.weight)

    def forward(self, x, c, attn_mask=None):
        q = self.conv_q(x)
        k = self.conv_k(c)
        v = self.conv_v(c)

        x, _ = self.attention(q, k, v, mask=attn_mask)  # A7 (d): the map is not kept

        x = self.conv_o(x)
        return x

    def attention(self, query, key, value, mask=None):
        b, d, t_s, t_t = (*key.size(), query.size(2))
        query = rearrange(query, "b (h c) t-> b h t c", h=self.n_heads)
        key = rearrange(key, "b (h c) t-> b h t c", h=self.n_heads)
        value = rearrange(value, "b (h c) t-> b h t c", h=self.n_heads)

        query = self.query_rotary_pe(query)
        key = self.key_rotary_pe(key)

        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(self.k_channels)

        if self.proximal_bias:
            assert t_s == t_t, "Proximal bias is only available for self-attention."
            scores = scores + self._attention_bias_proximal(t_s).to(device=scores.device, dtype=scores.dtype)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e4)
        p_attn = torch.nn.functional.softmax(scores, dim=-1)
        p_attn = self.drop(p_attn)
        output = torch.matmul(p_attn, value)
        output = output.transpose(2, 3).contiguous().view(b, d, t_t)
        return output, p_attn

    @staticmethod
    def _attention_bias_proximal(length):
        r = torch.arange(length, dtype=torch.float32)
        diff = torch.unsqueeze(r, 0) - torch.unsqueeze(r, 1)
        return torch.unsqueeze(torch.unsqueeze(-torch.log1p(torch.abs(diff)), 0), 0)


class FFN(nn.Module):
    def __init__(self, in_channels, out_channels, filter_channels, kernel_size, p_dropout=0.0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.filter_channels = filter_channels
        self.kernel_size = kernel_size
        self.p_dropout = p_dropout

        self.conv_1 = torch.nn.Conv1d(in_channels, filter_channels, kernel_size, padding=kernel_size // 2)
        self.conv_2 = torch.nn.Conv1d(filter_channels, out_channels, kernel_size, padding=kernel_size // 2)
        self.drop = torch.nn.Dropout(p_dropout)

    def forward(self, x, x_mask):
        x = self.conv_1(x * x_mask)
        x = torch.relu(x)
        x = self.drop(x)
        x = self.conv_2(x * x_mask)
        return x * x_mask


class Encoder(nn.Module):
    def __init__(
        self,
        hidden_channels,
        filter_channels,
        n_heads,
        n_layers,
        kernel_size=1,
        p_dropout=0.0,
        **kwargs,
    ):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.filter_channels = filter_channels
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.kernel_size = kernel_size
        self.p_dropout = p_dropout

        self.drop = torch.nn.Dropout(p_dropout)
        self.attn_layers = torch.nn.ModuleList()
        self.norm_layers_1 = torch.nn.ModuleList()
        self.ffn_layers = torch.nn.ModuleList()
        self.norm_layers_2 = torch.nn.ModuleList()
        for _ in range(self.n_layers):
            self.attn_layers.append(MultiHeadAttention(hidden_channels, hidden_channels, n_heads, p_dropout=p_dropout))
            self.norm_layers_1.append(LayerNorm(hidden_channels))
            self.ffn_layers.append(
                FFN(
                    hidden_channels,
                    hidden_channels,
                    filter_channels,
                    kernel_size,
                    p_dropout=p_dropout,
                )
            )
            self.norm_layers_2.append(LayerNorm(hidden_channels))

    def forward(self, x, x_mask, layers=None):
        """``layers`` (M1, docs/collab/contract/M1-brief.md §3.2): the indices of the layers to run, in order; None
        (the default, every caller but M1) runs all ``n_layers``. M1 runs ``range(n_layers - 1)`` at phone rate and
        ``range(n_layers - 1, n_layers)`` at frame rate, as upstream SFM's ``forward`` / ``forward_smooth``
        (text_encoder.py:315-339 at 4b8b06d)."""
        attn_mask = x_mask.unsqueeze(2) * x_mask.unsqueeze(-1)
        for i in range(self.n_layers) if layers is None else layers:
            x = x * x_mask
            y = self.attn_layers[i](x, x, attn_mask)
            y = self.drop(y)
            x = self.norm_layers_1[i](x + y)
            y = self.ffn_layers[i](x, x_mask)
            y = self.drop(y)
            x = self.norm_layers_2[i](x + y)
        x = x * x_mask
        return x


class TextEncoder(nn.Module):
    def __init__(
        self,
        encoder_type,
        encoder_params,
        duration_predictor_params,
        n_vocab,
        n_spks=1,
        spk_emb_dim=128,
        n_stress=0,
        word_dim=0,
        word_dropout=0.0,
        dp_stress=None,
    ):
        """``dp_stress`` (S5, research/35 §2): ``(n, dim, seed)`` or None. Per-token stress ids enter the duration
        predictor only: ``nn.Embedding(n, dim)`` (``dp_stress_embedding``, seeded with ``seed``, no global RNG
        draw), concatenated to the DP input after the ``torch.detach``, through ``dim`` zero-initialised extra
        input channels of the DP's first layer. The encoder, ``proj_m`` and ``mu`` never see stress, and the
        embedding is trained by the duration loss only. None (every other arm) creates nothing."""
        super().__init__()
        self.encoder_type = encoder_type
        self.n_vocab = n_vocab
        self.n_feats = encoder_params.n_feats
        self.n_channels = encoder_params.n_channels
        self.spk_emb_dim = spk_emb_dim
        self.n_spks = n_spks

        self.emb = torch.nn.Embedding(n_vocab, self.n_channels)
        torch.nn.init.normal_(self.emb.weight, 0.0, self.n_channels**-0.5)

        # Round 2 (S2): factorised lexical stress (0 none, 1 primary, 2 secondary, 3 unknown), added to the
        # phoneme embedding. Zero-initialised, so with n_stress > 0 the model starts identical to
        # the baseline; n_stress = 0 (Round 1) creates no parameters at all.
        self.stress_emb = None
        if n_stress > 0:
            self.stress_emb = torch.nn.Embedding(n_stress, self.n_channels)
            torch.nn.init.zeros_(self.stress_emb.weight)

        if encoder_params.prenet:
            self.prenet = ConvReluNorm(
                self.n_channels,
                self.n_channels,
                self.n_channels,
                kernel_size=5,
                n_layers=3,
                p_dropout=0.5,
            )
        else:
            self.prenet = lambda x, x_mask: x

        self.encoder = Encoder(
            encoder_params.n_channels + (spk_emb_dim if n_spks > 1 else 0),
            encoder_params.filter_channels,
            encoder_params.n_heads,
            encoder_params.n_layers,
            encoder_params.kernel_size,
            encoder_params.p_dropout,
        )

        self.proj_m = torch.nn.Conv1d(self.n_channels + (spk_emb_dim if n_spks > 1 else 0), self.n_feats, 1)
        self.proj_w = DurationPredictor(
            self.n_channels + (spk_emb_dim if n_spks > 1 else 0),
            duration_predictor_params.filter_channels_dp,
            duration_predictor_params.kernel_size,
            duration_predictor_params.p_dropout,
            extra_channels=dp_stress[1] if dp_stress else 0,
        )
        self.dp_stress_emb = None
        if dp_stress is not None:
            n, dim, seed = dp_stress
            self.dp_stress_emb = dp_stress_embedding(n, dim, seed)

        # H3.1 B1 (research/32 §1.3 and §8, research/26 A7(a)): contextual word features c (word_dim per token)
        # enter through two bias-free projections, P_mu on the encoder output and P_d on the duration predictor's
        # detached input. Both start at zero, created with torch.zeros so no random numbers are drawn and every
        # other module gets the same initial weights as the arm without features. word_dim = 0 creates nothing.
        self.word_dim, self.word_dropout = word_dim, word_dropout
        # M1 (SFM): the frame-rate layers and the two heads, added by MatchaTTS after every other module
        # (add_sfm_heads); 0 and None (every other arm) change nothing
        self.smoothing_layers = 0
        self.proj_mu = self.proj_sfm = None
        if word_dim > 0:
            hidden = self.n_channels + (spk_emb_dim if n_spks > 1 else 0)
            self.word_proj_mu = torch.nn.Parameter(torch.zeros(hidden, word_dim))
            self.word_proj_dp = torch.nn.Parameter(torch.zeros(hidden, word_dim))

    def add_sfm_heads(self, seed, filter_channels, kernel_size, p_dropout, smoothing_layers=1):
        """M1 (docs/collab/contract/M1-brief.md §3.2): from now on the last ``smoothing_layers`` encoder layers run at
        frame rate (``forward_smooth``), and ``proj_mu``/``proj_sfm`` are built from ``seed`` (``build_sfm_heads``).
        MatchaTTS calls this last, after the decoder, so no existing module's init draws move. Only one smoothing layer
        is implemented (upstream's)."""
        if smoothing_layers != 1:
            raise ValueError(f"M1: one smoothing layer (upstream SFM) is implemented, got {smoothing_layers}")
        if self.encoder.n_layers < 1:
            raise ValueError(f"M1: the smoothing layer is the encoder's last; the encoder has {self.encoder.n_layers}")
        if self.stress_emb is not None or self.dp_stress_emb is not None or self.word_dim > 0:
            raise ValueError("M1 (SFM) is built on R1-spk only: no stress ids, no dp_stress, no word features")
        self.proj_mu, self.proj_sfm = build_sfm_heads(
            seed, self.proj_w.in_channels, self.n_feats, filter_channels, kernel_size, p_dropout
        )
        self.smoothing_layers = smoothing_layers

    def forward_smooth(self, h, y_mask):
        """M1: upstream SFM's ``TextEncoder.forward_smooth`` (text_encoder.py:418-430 at 4b8b06d), op for op.

        h: the phone-rate encoder output upsampled by the alignment, (B, hidden, T_mel); y_mask: (B, 1, T_mel).
        Returns (X_g, X_h, t_hat, log_sigma2_hat): the coarse mel ``proj_mu(h6) * y_mask`` (B, n_feats, T_mel); the
        head's mel rows (B, n_feats, T_mel), rows 2.. of ``proj_sfm``; the frame mean of the sigmoid of its row 0 and
        the frame mean of its row 1, each (B, 1, 1). The two frame means are an fp32 island (autocast off, ``.float()``;
        brief §3.3); in fp32 the ops and values are upstream's."""
        n = self.encoder.n_layers
        h = self.encoder(h, y_mask, layers=range(n - self.smoothing_layers, n))
        x_g = self.proj_mu(h) * y_mask
        head = self.proj_sfm(h, y_mask)
        xp = head[:, 2:, :]
        with torch.autocast(device_type=head.device.type, enabled=False):
            m = y_mask.float()
            tp = torch.sigmoid(head[:, :1, :].float()) * m
            tp = torch.sum(tp, dim=-1, keepdim=True) / torch.sum(m, dim=-1, keepdim=True)
            logsigma_p = torch.sum(head[:, 1:2, :].float(), dim=-1, keepdim=True) / torch.sum(m, dim=-1, keepdim=True)
        return x_g, xp, tp, logsigma_p

    def _word_context(self, word_feats, word_idx, x):
        """c = dropout(gather(word_feats, word_idx)), (B, word_dim, T_text), in the projections' dtype.

        word_feats: (B, W_max + 1, word_dim), row 0 all zero ("no word" and padding); word_idx: (B, T_text) ints.
        Dropout is element-wise, training only; it draws from the global RNG, after the encoder stack.
        """
        if word_feats is None or word_idx is None:
            raise ValueError(f"this encoder takes word features (word_dim={self.word_dim}): give word_feats, word_idx")
        if word_feats.dim() != 3 or word_feats.shape[-1] != self.word_dim:
            raise ValueError(f"word_feats must be (B, W, {self.word_dim}), got {tuple(word_feats.shape)}")
        if tuple(word_idx.shape) != (x.shape[0], x.shape[-1]):
            raise ValueError(f"word_idx must be (B, T_text) = {(x.shape[0], x.shape[-1])}, got {tuple(word_idx.shape)}")
        feats = word_feats.to(self.word_proj_mu.dtype)
        index = word_idx.long().unsqueeze(-1).expand(-1, -1, self.word_dim)
        c = torch.gather(feats, 1, index)  # (B, T_text, word_dim)
        if self.training and self.word_dropout > 0:
            c = torch.nn.functional.dropout(c, self.word_dropout, training=True)
        return c.transpose(1, 2)

    def forward(
        self,
        x,
        x_lengths,
        spks=None,
        stress=None,
        word_feats=None,
        word_idx=None,
        dp_stress=None,
        return_dp_input=False,
    ):
        """Run forward pass to the transformer based encoder and duration predictor

        Args:
            x (torch.Tensor): text input
                shape: (batch_size, max_text_length)
            x_lengths (torch.Tensor): text input lengths
                shape: (batch_size,)
            spks (torch.Tensor, optional): speaker ids. Defaults to None.
                shape: (batch_size,)
            word_feats (torch.Tensor, optional): H3.1 word features, required exactly when word_dim > 0.
                shape: (batch_size, max_words + 1, word_dim), row 0 all zero
            word_idx (torch.Tensor, optional): each token's row of word_feats (0 = no word).
                shape: (batch_size, max_text_length)
            dp_stress (torch.Tensor, optional): S5 per-token stress ids for the duration predictor only, required
                exactly when the encoder has ``dp_stress``; such an encoder refuses ``stress``.
                shape: (batch_size, max_text_length)
            return_dp_input (bool): D1 only (research/35 §4): skip the duration predictor ``proj_w`` and return the
                input it would have seen in place of ``logw``: the detached ``x_dp`` (``+ P_d c`` with word features),
                with S5's stress embedding concatenated after it (``torch.cat([x_dp, emb], 1)``) when the encoder has
                ``dp_stress``. False (the default, every other caller) is unchanged.
                shape: (batch_size, n_channels (+ spk_emb_dim) (+ dp_stress dim), max_text_length)

        Returns:
            mu (torch.Tensor): average output of the encoder
                shape: (batch_size, n_feats, max_text_length)
            logw (torch.Tensor): log duration predicted by the duration predictor
                shape: (batch_size, 1, max_text_length)
            x_mask (torch.Tensor): mask for the text input
                shape: (batch_size, 1, max_text_length)
            h (torch.Tensor): M1 only (``smoothing_layers`` > 0), a fourth output: the phone-rate encoder output that
                ``mu`` (``proj_m``, the alignment projection) and the detached duration input come from
                shape: (batch_size, n_channels (+ spk_emb_dim), max_text_length)
        """
        if self.word_dim == 0 and (word_feats is not None or word_idx is not None):
            raise ValueError("this encoder has no word features (word_dim=0); got word_feats/word_idx")
        if self.dp_stress_emb is None:
            if dp_stress is not None:
                raise ValueError("this encoder has no duration-predictor stress (model.dp_stress null); got dp_stress")
        elif dp_stress is None:
            raise ValueError("S5 (model.dp_stress): the duration predictor needs per-token stress ids; got none")
        elif stress is not None:
            raise ValueError("S5 (model.dp_stress): stress ids go to the duration predictor only, not the encoder")
        x = self.emb(x)
        if self.stress_emb is not None:
            if stress is None:  # A7 (b): was skipped silently, giving a stress arm without its input
                raise ValueError("this encoder has stress embeddings (n_stress > 0); got stress=None")
            x = x + self.stress_emb(stress)
        x = x * math.sqrt(self.n_channels)
        x = torch.transpose(x, 1, -1)
        x_mask = torch.unsqueeze(sequence_mask(x_lengths, x.size(2)), 1).to(x.dtype)

        x = self.prenet(x, x_mask)
        if self.n_spks > 1:
            x = torch.cat([x, spks.unsqueeze(-1).repeat(1, 1, x.shape[-1])], dim=1)
        if self.smoothing_layers == 0:
            x = self.encoder(x, x_mask)
        else:  # M1: the phone-rate layers only; the rest run at frame rate in forward_smooth
            x = self.encoder(x, x_mask, layers=range(self.encoder.n_layers - self.smoothing_layers))
        c = None
        if self.word_dim > 0:
            c = self._word_context(word_feats, word_idx, x)
            x = (x + torch.matmul(self.word_proj_mu, c)) * x_mask  # h' = h + P_mu c
        mu = self.proj_m(x) * x_mask

        x_dp = torch.detach(x)
        if c is not None:
            x_dp = (x_dp + torch.matmul(self.word_proj_dp, c)) * x_mask  # sg(h') + P_d c: P_d gets dur_loss only
        # S5: the stress embedding joins the detached DP input, so it gets the duration loss only
        emb = None if self.dp_stress_emb is None else torch.transpose(self.dp_stress_emb(dp_stress), 1, -1)
        if return_dp_input:  # D1: the head's condition, exactly what proj_w would have seen; proj_w isn't called
            return mu, x_dp if emb is None else torch.cat([x_dp, emb], dim=1), x_mask
        logw = self.proj_w(x_dp, x_mask) if emb is None else self.proj_w(x_dp, x_mask, emb)

        if self.smoothing_layers > 0:  # M1: also the phone-rate hidden state (B, hidden, T_text), for forward_smooth
            return mu, logw, x_mask, x
        return mu, logw, x_mask

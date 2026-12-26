# Decoder architecture

The public entry points are [Decoder and inspect_model](../src/neurocore/models/__init__.py). [Layers](../src/neurocore/models/layers.py) contain all projections, residual paths and normalization. A decoder consumes integer IDs of shape B × T. Its output at index t predicts the token at t + 1. Cross-entropy and shifting live outside the network.

```mermaid
flowchart TD
  ids["Packed token IDs · B × T"] --> embed["Embedding table E · V × D"]
  learned["Optional position table P · C × D"] --> initial
  embed --> initial["Sum and dropout · B × T × D"]
  subgraph stack["Repeat L independent blocks"]
    initial --> n1["Pre-norm"]
    n1 --> qkv["Q · H heads / K,V · K heads"]
    qkv --> pos["Optional RoPE on Q, K"]
    pos --> attn["Masked attention · reference or SDPA"]
    attn --> proj["Output projection and dropout"]
    initial --> a["Residual sum"]
    proj --> a
    a --> n2["Pre-norm"]
    n2 --> ff["GELU or SwiGLU MLP · D → F → D"]
    ff --> drop["Dropout"]
    a --> b["Residual sum"]
    drop --> b
  end
  b --> final["Final norm"]
  final --> head["Head · E transpose if tied"]
  head --> logits["Logits · B × T × V"]
```

Each block receives the previous block's residual output. The embedding and initial dropout are applied once. V is the fitted vocabulary size, D is residual width, C is maximum context, H is the query head count, K is the key/value head count, and d = D/H. H must be divisible by K. RoPE also requires even d. F is the MLP's inner width. All linear projections omit biases.

## Positions and attention

With learned positions, the input for token i is $E[x_i]+P_i$. With rotary positions, the input is just $E[x_i]$. For pair index j starting at zero, angle $i b^{-2j/d}$ with base b (default 10,000) rotates adjacent coordinates of each query and key. [rotary.py](../src/neurocore/models/rotary.py) uses a shared nonpersistent sine/cosine table. Rotation preserves norm. Since $R_i^T R_j=R_{j-i}$, the dot product depends on relative displacement. Values are unchanged.

For query head h, the shared KV head is $g=\lfloor hK/H\rfloor$. After projection Q has shape [B,H,T,d] and K and V have shape [B,K,T,d]. For this paragraph, lower-case q,k,v denote their vectors. With i and j starting at zero,

$$
s_{ij}=q_{ih}^{T}k_{jg}/\sqrt d + M_{ij},\qquad
M_{ij}=\begin{cases}0 & j\le i\\-\infty & j>i.\end{cases}
$$

$$
a_{ij}=\frac{\exp(s_{ij})}{\sum_{r=0}^{i}\exp(s_{ir})},\qquad
o_{ih}=\sum_j \operatorname{Dropout}(a_{ij})v_{jg}.
$$

The reference path divides by the square root of head width, masks before softmax and returns pre-dropout weights on request. SDPA delegates the equivalent operation to PyTorch. Backend selection alone says nothing about the specific kernel chosen. GQA stores K heads per cache entry, then explicitly repeats them for attention. This portable choice can increase temporary memory. For incremental decoding with p previous keys, allow j ≤ p + i. Dropping the prefix invalidates position-dependent hidden states, so the generation loop rebuilds the entire shifted context.

Queries can attend across packed documents inside one data split. EOS and BOS mark boundaries. Training has no padding. In evaluation, causal attention prevents synthetic right-padding from affecting valid positions. Cross-entropy ignores padding labels of −100.

## Residual stream and normalization

Let $\langle x\rangle$ be the feature mean. LayerNorm centers each vector $u=x-\langle x\rangle$ and applies $\gamma u/\sqrt{\langle u^2\rangle+\epsilon}+\beta$. RMSNorm applies $\gamma x/\sqrt{\langle x^2\rangle+\epsilon}$. Low precision reductions use FP32. Each sublayer gets a separate learned norm.

$$
u=x+\operatorname{Dropout}(\operatorname{Attention}(N_1(x))),\qquad
y=u+\operatorname{Dropout}(\operatorname{MLP}(N_2(u))).
$$

GELU uses $\operatorname{GELU}(z)=z\Phi(z)$, with Φ the standard normal CDF. Its MLP computes $\operatorname{GELU}(xW_u)W_d$. SwiGLU computes $(\operatorname{SiLU}(xW_g)\odot xW_u)W_d$, where $\operatorname{SiLU}(z)=z\sigma(z)$. Matching MLP parameter counts requires reducing F to two thirds when adding the gate.

Weights are drawn from zero-mean normals with configurable standard deviation σ. Attention output and MLP down projections use $\sigma/\sqrt{2L}$. Norm scales start at one and offsets at zero. A tied output matrix reuses E. Its rows receive gradients from both lookup and classification.

## Budget check

For q = 2 with GELU or 3 with SwiGLU and n = 2D for LayerNorm or D for RMSNorm, unique parameters total

$$VD(1+\mathbf{1}_{untied})+CD\mathbf{1}_{learned}
+L(2D^2+2DKd+qDF+2n)+n.$$

The inspector enumerates actual parameters on PyTorch's meta device, counting shared objects once. Parameter memory is 4 bytes per FP32 scalar. FP32 training with AdamW typically retains gradients and two moment buffers as well, approximately 16 bytes per scalar before activations, temporary workspaces and allocator overhead.

## Research references

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762), 2017.
- Ba, Kiros and Hinton, [Layer Normalization](https://arxiv.org/abs/1607.06450), 2016. Zhang and Sennrich, [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467), 2019.
- Hendrycks and Gimpel, [GELU](https://arxiv.org/abs/1606.08415), 2016. Shazeer, [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202), 2020.
- Su et al., [RoFormer](https://arxiv.org/abs/2104.09864), 2021. Ainslie et al., [GQA](https://arxiv.org/abs/2305.13245), 2023.
- Sennrich, Haddow and Birch, [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909), 2016.
- Eldan and Li, [TinyStories](https://arxiv.org/abs/2305.07759), 2023.

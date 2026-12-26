# Architecture-Survey
A summarization of the development of model architecture

### DeepSeek:
    - DeepSeekV4
        - https://arxiv.org/pdf/2606.19348
        - Hybrid CSA  (Compressed Sparse Attention) and HCA (Heavily Compressed Attention) for attention layers, DeepSeekMoE for feed-forward layers, and strengthen conventional residual connections with mHC (Manifold-Constrained Hyper-Connections).
        - Standard HC: The standard HC expands the width of the residual stream by a factor of $𝑛_{hc}$. The
        update of the residual state is then formulated as: $X_{l+1} = B_lX_l + C_lF_l(A_lX_l)$, where $F_l$ denotes the $l$-th layer (MoE layer), $X_l = [x_{l,1}; \dots ; x_{l, n_{hc}}] \in R^{n_{hc} \times d}$, $A_l \in  R^{1 \times n_{hc}}$, $B_l \in R^{n_{hc} \times n_{hc}}$, $C_l \in R^{n_{hc} \times 1}$. $𝑛_{hc}$ is typically much smaller than the hidden size 𝑑. **Weaknesses**: Training will frequently exhibit numerical instability when stacking multiple layers.
        - mHC - constrain the residual mapping matrix $𝐵_𝑙$ to the manifold of doubly stochastic matrices.
    
    - Engram
        - https://arxiv.org/pdf/2601.07372
        - Augments the backbone by retrieving static 𝑁-gram memory and fusing it with dynamic hidden states via context-aware gating.
        - Only to specific layers to decouple memory from compute. In this paper, layer 4 and 15.
        - Tokenizer compression: Maximize semantic density, collapses raw token IDs into canonical identifiers based on normalized textual equivalence.
        - Multi-head hashing.
    
    - DeepseekV4.1
        - https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf
        - Applies casual encoder decoder, 40 causal transformer layers, 20-layer causal encoder and 20 layer decoder
        - 552B backbone parameters and 196B Engram parameters
        - 8B parameters activated during prefill and 16B during decoding
        - For decoder, the KV states are not derived from their respective hidden states. They are directly projected from the hidden state of the L/2 layer (the encoder output).
    
    - Dspark
        - https://github.com/deepseek-ai/DeepSpec/blob/main/DSpark_paper.pdf
        - General idea follows speculative decoding. What's new: Semiautoregressive generation + Confidence scheduled verification
        - Semiautoregressive generation: A Markov head or RNN head for sequential dependency.
        - Confidence scheduled verification: A confidence head predicts prefix survival probabilities
        - Hardware-aware prefix scheduler: Dynamically determines the optimal verification lengths based on current system load.


### Kimi:
    - Kimi K3
        - https://arxiv.org/pdf/2607.24653
        - Each block contains 3 Kimi Delta Attention (KDA) layers followed by 1 Gated MLA layer, with each attention layer paired with a Stable LatentMoE feed-forward network.
        - 


### GLM:
    - IndexCache
        - https://arxiv.org/pdf/2603.12201
        - Partitioning layers into a small set of Full layers that run their own indexers
        - A majority of Shared layers that simply reuse the nearest Full layer’s top-k indices.

    - GLM 5.3
        - 
        
    - GLM 5.4 
        - https://z.ai/blog/glm-5.4
        - Mid-training to loop



### MiMO:
    - MiMO
        - HySparse Hybrid Sparse Attention: https://arxiv.org/pdf/2602.03560
        - Each full attention layers is interleaved with multiple sparse attention layers
        -  Sparse attention directly reuses the KV cache and important token indices from the preceding full attention layer.
    
    - HySpare2 (mimo)
        - https://arxiv.org/abs/2609.26368
        - YOCO family architecture. Two level KV sharing.
        - Self-decoder adopts Full attention, and Sliding Window Attention
        - Cross-decoder adoptes Full attention and Sparse Attention.
    
    - MiMiMo
        - https://arxiv.org/abs/2612.13385v1
        - Adopts HySparse2 architecture
        - Loop the self-decoder part



### GPT-6 Astra:
    - Bring back loop transformers.


### Loop transformers history:
    - Universal transformers: https://arxiv.org/pdf/1807.03819
        - two recurrent time-steps 
        - repeatedly refines the hidden states
        - dynamic per-position halting mechanism
    
    - Looped Transformers are Better at Learning Learning Algorithms: https://arxiv.org/abs/2311.12424
        - Propose the looped transformer and start to train it
        - 
    
    - Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach: https://arxiv.org/abs/2502.05171
        - Huginn open source model
        - 3.5B parameters, 800B tokens pretraining, 2 layer prelude + 4 recurrence core + 2 layer coda
        - Could increase the recurrent compute when testing
    
    - Reasoning with Latent Thoughts: On the Power of Looped Transformers: https://arxiv.org/abs/2502.17416
        - Synthetic reasoning problems like addition, p-hop induction, and math problems, a k-layer transformer looped L times nearly matches the performance of a kL-layer non-looped model, and is significantly better than a k-layer model.
        - Language modeling -- on many downstream reasoning tasks, a language model with k-layers looped L times can be competitive to, if not better than, a kL-layer language model
        - latent thoughts and can simulate T steps of CoT with T loops
    
    - Scaling Latent Reasoning via Looped Language Models: https://arxiv.org/abs/2510.25741
        - Push towards the LoopLM pretraining
    
    - LoopFormer: https://arxiv.org/pdf/2602.11451
        - shortcut modulation
        - Training with more loop, inference with less loop


### Open Source LoopLM:
    - Bytedance Ouro
        - report: https://arxiv.org/abs/2510.25741
        - model: https://huggingface.co/ByteDance/Ouro-1.4B
        - 4 recurrent depth, 
        - supports adaptive exit mechanism
    - Boss recruitment Nanbeige
        - report: https://arxiv.org/abs/2607.22083
        - model: https://huggingface.co/Nanbeige/Nanbeige4.2-3B
    - Huginn
        - report: https://arxiv.org/abs/2502.05171
        - model: https://huggingface.co/tomg-group-umd/huginn-0125
        - 3.5B parameters, 800B tokens pretraining, 2 layer prelude + 4 recurrence core + 2 layer coda
    - Dory
        - model: https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16
        - Looped (latent-recurrent) normalized-GPT with interleaved sliding-window attention (SWA) and full-attention layers
        - architecture resembles Huginn


### YOCO Line:
    - Cross-Layer Attention
        - https://arxiv.org/pdf/2405.12981
        - KV caches reuse across layers
        
    - YOCO (You Only Cache Once)
        - https://arxiv.org/abs/2405.05254
        - Proposes decoder-decoder architecture.
        - First L/2 layer generates global KV cache.
        - Latter cross-decoders reuses the global KV cache.
        - Save prefilling latency and memory footage.
    
    - YOCO & Sparse Attn:
        - https://arxiv.org/pdf/2606.06467
        - Add a shared query-aware indexer to the end of self-decoder.
        - This sparse index is produced only once and is shared across the following cross-decoder layers.
        - Don't think this would work. Index selection is too hard.
    
    - YOCO & Loop
        - https://arxiv.org/abs/2604.01220
        - YOCO-U architecture. Loop the universal self-decoder.
        - The rest cross-decoder left unchanged.



# Method Pseudocode

> Non-executable research pseudocode for **S³AM: Adapting Single-Stream SAM for Unified Salient Object Detection**. This document exposes the conceptual data flow only. It intentionally omits concrete classes, tensor dimensions, stage schedules, layer counts, expert implementations, preprocessing constants, and checkpoint-loading details.

## Algorithm 1: Unified Single-Stream S³AM Forward Pass

```text
INPUT:
    primary image X_rgb
    optional auxiliary image X_aux        # depth, thermal, or empty for RGB-only
    modality indicator m                  # in {RGB, RGB-D, RGB-T}
    frozen pretrained SAM 2.1 encoder E   # Hiera trunk + frozen patch embedding

OUTPUT:
    salient-object probability map Y
    auxiliary boundary prediction Y_edge  # used during training

    # 1. Shared Patch Embedding & Modality-Specific Stem
1:  F_rgb <- FROZEN_PATCH_EMBED(X_rgb)
2:  IF m == RGB THEN
3:      X_aux_aligned <- ZERO_TENSOR
4:  ELSE
5:      X_aux_aligned <- MODALITY_RESIDUAL_STEM(X_aux, m)
6:  END IF
7:  F_aux <- FROZEN_PATCH_EMBED(X_aux_aligned)

    # 2. MoSE: Mixture of Subband Experts (applied BEFORE positional encoding)
8:  (R_low, R_high) <- HAAR_SWT_DECOMPOSE(F_rgb)
9:  (A_low, A_high) <- HAAR_SWT_DECOMPOSE(F_aux)
10: pairs <- {
        CONCAT(R_low,  A_low),            # low-low
        CONCAT(R_low,  A_high),           # low-high
        CONCAT(R_high, A_low),            # high-low
        CONCAT(R_high, A_high)            # high-high
    }
11: routing_weights <- IMAGE_CONDITIONED_ROUTER(pairs)
12: F_fused <- SUM_n routing_weights[n] * SUBBAND_EXPERT_n(pairs[n])
13: F <- F_rgb + F_fused + POSITIONAL_ENCODING

    # 3. Auxiliary Wavelet Pyramid & Supervised Auxiliary Saliency Head
14: {(A_s^L, A_s^H)}_{s=1..4} <- AUX_WAVELET_PYRAMID(X_aux_aligned)
15: p_aux <- AUX_SALIENCY_HEAD(A_2^L, A_3^L, A_4^L)
16: c_aux <- 1 - BINARY_ENTROPY(p_aux)
17: (p_prior, c_prior) <- STOP_GRADIENT(p_aux, c_aux)

    # 4. Frozen Hiera Backbone with Dense Mutual Reliability Adapters (MRAs)
18: FOR each encoder block i across stages s = 1..4 DO
19:     IF block i has an attached MRA THEN
20:         E_i <- BOTTLENECK_DOWN(F)
21:         (E_i^L, E_i^H) <- LOCAL_LOW_HIGH_SPLIT(E_i)
22:         (A_i^L, A_i^H) <- ALIGN_AUX_BANDS(A_s^L, A_s^H)
23:         cues <- {
                BAND_COSINE_CONSISTENCY(E_i^L, A_i^L),
                BAND_COSINE_CONSISTENCY(E_i^H, A_i^H),
                SIGNED_ENERGY_DOMINANCE(E_i^L, A_i^L),
                SIGNED_ENERGY_DOMINANCE(E_i^H, A_i^H),
                HF_NORMALIZED_AGREEMENT(E_i^H, A_i^H),
                LOCAL_CONTEXT_MAPS(E_i, A_i),
                p_prior, c_prior
            }
24:         (g_rgb, g_lf, g_hf) <- SPATIAL_RELIABILITY_GATE(cues)
25:         delta_F <- LEARNABLE_SCALE * UP_PROJECT(
                g_rgb * E_i + lambda_l * g_lf * A_i^L + lambda_h * g_hf * A_i^H
            )
26:         F <- FROZEN_ENCODER_BLOCK_i(F + delta_F)
27:     ELSE
28:         F <- FROZEN_ENCODER_BLOCK_i(F)
29:     END IF
30:     IF block i ends stage s THEN APPEND(stage_features, F)
31: END FOR

    # 5. HSSD: Hypernetwork-Guided Semantic-Structural Decoder & HR Refiner
32: fpn_features <- TRAINABLE_FPN_NECK(stage_features)
33: U_sam, mask_token <- SAM_SEMANTIC_BRANCH(fpn_features, MODALITY_PROMPT(m))
34: U_str <- CONVNEXT_STRUCTURAL_BRANCH(fpn_features, GATED_HF_SKIPS(A_1^H, A_2^H))
35: G_dec <- SPATIAL_FUSION_GATE(U_sam, U_str)
36: U_fuse <- G_dec * U_sam + (1 - G_dec) * U_str
37: coarse_logits <- HYPERNETWORK_MLP(mask_token)^T * U_fuse
38: (Y_logits, Y_edge_logits) <- HR_BOUNDARY_REFINER(
        coarse_logits, U_fuse, SHALLOW_RGB_FEATS(X_rgb), GATED_SHALLOW_AUX(X_aux_aligned)
    )
39: Y      <- UPSAMPLE_AND_SIGMOID(Y_logits)
40: Y_edge <- UPSAMPLE_AND_SIGMOID(Y_edge_logits)
41: RETURN Y, Y_edge
```

## Algorithm 2: Unified Multi-Task Training Objective

```text
INPUT:
    final prediction Y, intermediate predictions {Y_k}, boundary prediction Y_edge
    auxiliary coarse prediction p_aux, MoSE routing weights alpha
    binary ground-truth saliency mask G, modality indicator m

1:  w <- BOUNDARY_EMPHASIS_WEIGHT(G)
2:  L_mask <- WEIGHTED_BCE(Y, G, w) + WEIGHTED_IOU(Y, G, w) + DICE_LOSS(Y, G)
3:  L_ds   <- MEAN_k MASK_LOSS(Y_k, G, w)
4:  G_edge <- MORPHOLOGICAL_BOUNDARY(G)
5:  L_edge <- BCE_LOSS(Y_edge, G_edge) + DICE_LOSS(Y_edge, G_edge)
6:  L_aux  <- BCE_DOMINANT_LOSS(p_aux, G) * (0.05 if m == RGB else 1.0)
7:  L_lb   <- EXPERT_LOAD_BALANCE_PENALTY(alpha)
8:  L_total <- L_mask + l1 * L_edge + l2 * L_ds + l3 * L_aux + l4 * L_lb
9:  UPDATE only trainable adaptation modules, FPN neck, and active decoder parameters
```

## Deliberately Omitted from This Preview

- Executable network definitions and package imports.
- Exact channel widths, stage locations, expert architectures, LoRA placement, and routing details.
- Dataset loaders, joint sampling ratios, augmentation, normalization, and resize policy.
- Parameter-freezing schedules, optimizer parameter groups, EMA, and checkpoint merging.
- Complete decoder implementation and inference/postprocessing scripts.

These details will be released together with the full codebase and checkpoints upon acceptance.

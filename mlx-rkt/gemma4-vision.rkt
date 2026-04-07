#lang racket/base

;;; gemma4-vision.rkt — Gemma 4 vision encoder + multimodal embedding
;;;
;;; Architecture:
;;;   - Patch embedder: image -> patches -> linear(768->1152) + 2D position embeddings
;;;   - 27-layer ViT encoder: bidirectional attention with 2D RoPE, gated GELU MLP
;;;   - Spatial pooling: 3x3 average pool, scale by sqrt(hidden)
;;;   - Standardization: (x - std_bias) * std_scale
;;;   - Vision-to-text projection: RMSNorm(no scale) + quantized linear(1152->5376)

(require racket/list
         racket/string
         racket/match
         racket/math
         racket/class
         racket/draw
         ffi/unsafe
         "mlx.rkt"
         "mlx-c-ffi.rkt")

(provide vision-forward
         embed-vision-project
         make-vision-position-ids
         patchify-image
         replace-image-tokens
         load-and-preprocess-image
         parse-vision-config
         vision-config-patch-size
         vision-config-hidden-size
         vision-config-num-hidden-layers
         vision-config-num-attention-heads
         vision-config-head-dim
         vision-config-intermediate-size
         vision-config-rms-norm-eps
         vision-config-pooling-kernel-size
         vision-config-position-embedding-size
         vision-config-rope-theta)

;; ============================================================
;; Vision config
;; ============================================================

(struct vision-config
  (hidden-size
   num-hidden-layers
   num-attention-heads
   head-dim
   intermediate-size
   rms-norm-eps
   patch-size
   pooling-kernel-size
   position-embedding-size
   rope-theta)
  #:transparent)

(define (parse-vision-config js)
  (define vc (hash-ref js 'vision_config))
  (vision-config
   (hash-ref vc 'hidden_size)
   (hash-ref vc 'num_hidden_layers)
   (hash-ref vc 'num_attention_heads)
   (hash-ref vc 'head_dim)
   (hash-ref vc 'intermediate_size)
   (hash-ref vc 'rms_norm_eps)
   (hash-ref vc 'patch_size)
   (hash-ref vc 'pooling_kernel_size)
   (hash-ref vc 'position_embedding_size)
   (hash-ref (hash-ref vc 'rope_parameters) 'rope_theta)))

;; ============================================================
;; Weight access helpers
;; ============================================================

(define (get-w weights name)
  (hash-ref weights name
            (lambda () (error 'vision "weight not found: ~a" name))))

;; Unquantized linear: x @ W^T  (vision weights are bf16, not quantized)
(define (vlinear weights key x)
  (mx-matmul x (mx-transpose (get-w weights key))))

;; ============================================================
;; GELU tanh approximation (exact PyTorch match)
;; ============================================================

(define sqrt-2/pi (sqrt (/ 2.0 pi)))
(define gelu-coeff (mx-astype (mx-from-float 0.044715) 'bfloat16))
(define gelu-sqrt2pi (mx-astype (mx-from-float sqrt-2/pi) 'bfloat16))
(define gelu-half (mx-astype (mx-from-float 0.5) 'bfloat16))
(define gelu-one (mx-astype (mx-from-float 1.0) 'bfloat16))

(define (mx-gelu-tanh x)
  (define x3 (mx* x (mx* x x)))
  (mx* gelu-half
       (mx* x (mx+ gelu-one
                    (mx-tanh (mx* gelu-sqrt2pi
                                  (mx+ x (mx* gelu-coeff x3))))))))

;; ============================================================
;; RMSNorm
;; ============================================================

(define (rms-norm weights key x eps)
  (mx-rms-norm x (get-w weights key) eps))

(define (rms-norm-no-scale x eps)
  (mx-rms-norm x #f eps))

;; ============================================================
;; 2D RoPE for vision
;; ============================================================
;;
;; head_dim=72 is split into 2 halves of 36.
;; Each half gets standard rotary embedding for one spatial dimension.
;; position-ids: [B, num_patches, 2] where (:,:,0)=x, (:,:,1)=y
;;
;; inv_freq = 1 / (theta ^ (arange(0, 36, 2) / 36))  →  18 frequencies

(define (make-vision-rope-freqs head-dim theta)
  ;; spatial_dim = head_dim / 2 = 36
  ;; inv_freq = 1/(theta^(arange(0, spatial_dim, 2) / spatial_dim))
  (define spatial-dim (quotient head-dim 2))
  (define n-freqs (quotient spatial-dim 2))
  ;; Compute in Racket, create MLX array
  (define freqs
    (for/list ([i (in-range n-freqs)])
      (/ 1.0 (expt theta (/ (* 2.0 i) spatial-dim)))))
  (mx-astype (mx-array freqs (list n-freqs) #:dtype 'float32) 'bfloat16))

;; Apply rotary embedding to one half of head dimension
;; x: [B, n_heads, seq, half_head_dim]  (half_head_dim = 36)
;; positions: [B, seq]  (1D positions for this spatial dimension)
;; freqs: [half_head_dim/2]  (18 frequencies)
(define (apply-rope-1d x positions freqs)
  (match-define (list B nh seq hd) (mx-shape x))
  (define n-freqs (quotient hd 2))
  ;; angles = positions[:,:,newaxis] * freqs[newaxis,:]  → [B, seq, n_freqs]
  (define pos-f (mx-astype positions 'bfloat16))  ; [B, seq]
  (define pos-exp (mx-expand-dims pos-f 2))       ; [B, seq, 1]
  (define freq-exp (mx-reshape freqs (list 1 1 n-freqs)))  ; [1, 1, n_freqs]
  (define angles (mx* pos-exp freq-exp))  ; [B, seq, n_freqs]
  ;; Reshape to [B, 1, seq, n_freqs] for broadcast with [B, nh, seq, hd]
  (define ang (mx-expand-dims angles 1))  ; [B, 1, seq, n_freqs]
  (define cos-a (mx-cos ang))
  (define sin-a (mx-sin ang))
  ;; Split x into pairs: x1 = x[..., :n_freqs], x2 = x[..., n_freqs:]
  (define x1 (mx-slice x (list 0 0 0 0) (list B nh seq n-freqs)))
  (define x2 (mx-slice x (list 0 0 0 n-freqs) (list B nh seq hd)))
  ;; Rotate: [x1*cos - x2*sin, x1*sin + x2*cos]
  (define r1 (mx- (mx* x1 cos-a) (mx* x2 sin-a)))
  (define r2 (mx+ (mx* x1 sin-a) (mx* x2 cos-a)))
  (mx-concatenate (list r1 r2) 3))

;; Full 2D RoPE: split head_dim in half, apply 1D RoPE per dimension
;; q/k: [B, n_heads, seq, head_dim]
;; position-ids: [B, seq, 2] where dim 0=x positions, dim 1=y positions
(define (apply-vision-2d-rope x position-ids freqs)
  (match-define (list B nh seq hd) (mx-shape x))
  (define half (quotient hd 2))
  ;; Split head dimension
  (define x-part1 (mx-slice x (list 0 0 0 0) (list B nh seq half)))
  (define x-part2 (mx-slice x (list 0 0 0 half) (list B nh seq hd)))
  ;; Extract x and y positions: [B, seq]
  (define pos-x (mx-squeeze (mx-slice position-ids
                                       (list 0 0 0) (list B seq 1)) 2))
  (define pos-y (mx-squeeze (mx-slice position-ids
                                       (list 0 0 1) (list B seq 2)) 2))
  ;; Apply 1D RoPE to each half
  (define roped1 (apply-rope-1d x-part1 pos-x freqs))
  (define roped2 (apply-rope-1d x-part2 pos-y freqs))
  (mx-concatenate (list roped1 roped2) 3))

;; ============================================================
;; Vision attention (bidirectional, no causal mask)
;; ============================================================

(define (vision-attention weights prefix x position-ids vcfg rope-freqs)
  (define eps (vision-config-rms-norm-eps vcfg))
  (define n-heads (vision-config-num-attention-heads vcfg))
  (define head-dim (vision-config-head-dim vcfg))
  (match-define (list B seq _hidden) (mx-shape x))

  ;; Q, K, V projections (unquantized bf16 linear)
  (define q-raw (mx-reshape (vlinear weights (string-append prefix ".q_proj.linear.weight") x)
                            (list B seq n-heads head-dim)))
  (define k-raw (mx-reshape (vlinear weights (string-append prefix ".k_proj.linear.weight") x)
                            (list B seq n-heads head-dim)))
  (define v-raw (mx-reshape (vlinear weights (string-append prefix ".v_proj.linear.weight") x)
                            (list B seq n-heads head-dim)))

  ;; QK norms (learned scale) — V is NOT normalized
  (define q-normed (rms-norm weights (string-append prefix ".q_norm.weight") q-raw eps))
  (define k-normed (rms-norm weights (string-append prefix ".k_norm.weight") k-raw eps))

  ;; Transpose to [B, n_heads, seq, head_dim]
  (define q-t (mx-transpose q-normed '(0 2 1 3)))
  (define k-t (mx-transpose k-normed '(0 2 1 3)))
  (define v-t (mx-transpose v-raw '(0 2 1 3)))

  ;; 2D RoPE
  (define q-roped (apply-vision-2d-rope q-t position-ids rope-freqs))
  (define k-roped (apply-vision-2d-rope k-t position-ids rope-freqs))

  ;; Bidirectional attention (scale=1.0 — QK norms handle scaling)
  ;; No mask needed for vision (all patches attend to all patches)
  (define attn-out (mx-sdpa q-roped k-roped v-t 1.0 #:mask-mode ""))

  ;; Reshape back and output projection
  (define attn-flat (mx-reshape (mx-transpose attn-out '(0 2 1 3))
                                (list B seq (* n-heads head-dim))))
  (vlinear weights (string-append prefix ".o_proj.linear.weight") attn-flat))

;; ============================================================
;; Vision MLP (gated GELU tanh)
;; ============================================================

(define (vision-mlp weights prefix x)
  (define gate (vlinear weights (string-append prefix ".gate_proj.linear.weight") x))
  (define up   (vlinear weights (string-append prefix ".up_proj.linear.weight") x))
  (define activated (mx* (mx-gelu-tanh gate) up))
  (vlinear weights (string-append prefix ".down_proj.linear.weight") activated))

;; ============================================================
;; Vision encoder layer (pre+post norm sandwich)
;; ============================================================

(define (vision-encoder-layer weights layer-idx x position-ids vcfg rope-freqs)
  (define eps (vision-config-rms-norm-eps vcfg))
  (define prefix (format "vision_tower.encoder.layers.~a" layer-idx))

  ;; Self-attention block
  (define residual x)
  (define h (rms-norm weights (string-append prefix ".input_layernorm.weight") x eps))
  (define attn-out (vision-attention weights (string-append prefix ".self_attn")
                                     h position-ids vcfg rope-freqs))
  (define h2 (rms-norm weights (string-append prefix ".post_attention_layernorm.weight") attn-out eps))
  (define x2 (mx+ residual h2))

  ;; MLP block
  (define residual2 x2)
  (define h3 (rms-norm weights (string-append prefix ".pre_feedforward_layernorm.weight") x2 eps))
  (define mlp-out (vision-mlp weights (string-append prefix ".mlp") h3))
  (define h4 (rms-norm weights (string-append prefix ".post_feedforward_layernorm.weight") mlp-out eps))
  (mx+ residual2 h4))

;; ============================================================
;; Patch embedding + position encoding
;; ============================================================

;; Patchify an image: [B, C, H, W] → [B, num_patches, patch_size*patch_size*C]
;; Input pixel values should be in [0, 1] range.
(define (patchify-image pixels patch-size)
  (match-define (list B C H W) (mx-shape pixels))
  (define ph (quotient H patch-size))
  (define pw (quotient W patch-size))
  (define num-patches (* ph pw))
  (define patch-dim (* patch-size patch-size C))
  ;; Reshape [B, C, H, W] → [B, C, ph, ps, pw, ps] → [B, ph, pw, C, ps, ps] → [B, num_patches, patch_dim]
  ;; MLX doesn't have einops, so we'll reshape step by step:
  ;; [B, C, ph, ps, pw, ps]
  (define r1 (mx-reshape pixels (list B C ph patch-size pw patch-size)))
  ;; → [B, ph, pw, C, ps, ps] via transpose (0,2,4,1,3,5)
  (define r2 (mx-transpose r1 '(0 2 4 1 3 5)))
  ;; → [B, num_patches, patch_dim]
  (mx-reshape r2 (list B num-patches patch-dim)))

;; Compute 2D position IDs for patches
;; Returns: [1, num_patches, 2] where (:,:,0)=col_idx, (:,:,1)=row_idx
(define (make-vision-position-ids H W patch-size)
  (define ph (quotient H patch-size))
  (define pw (quotient W patch-size))
  (define num-patches (* ph pw))
  ;; Create grid positions in Racket, then as MLX array
  (define positions
    (for*/list ([row (in-range ph)]
                [col (in-range pw)])
      (list col row)))
  (define flat (apply append positions))
  (mx-reshape (mx-array flat (list (* num-patches 2)) #:dtype 'int32)
              (list 1 num-patches 2)))

;; Patch embedding: patchify + rescale + project + position embed
(define (patch-embed weights pixels vcfg)
  (define patch-size (vision-config-patch-size vcfg))
  (define hidden (vision-config-hidden-size vcfg))
  (match-define (list B C H W) (mx-shape pixels))

  ;; Patchify
  (define patches (patchify-image pixels patch-size))
  ;; Rescale from [0,1] to [-1,1]: 2*(x-0.5)
  (define two (mx-astype (mx-from-float 2.0) 'bfloat16))
  (define half (mx-astype (mx-from-float 0.5) 'bfloat16))
  (define patches-scaled (mx* two (mx- patches half)))

  ;; Linear projection: [B, num_patches, 768] → [B, num_patches, 1152]
  (define projected (vlinear weights "vision_tower.patch_embedder.input_proj.weight" patches-scaled))

  ;; 2D position embeddings from learned table [2, 10240, 1152]
  ;; positions: [1, num_patches, 2]
  (define position-ids (make-vision-position-ids H W patch-size))
  (define pos-table (get-w weights "vision_tower.patch_embedder.position_embedding_table"))
  ;; table shape: [2, 10240, hidden]
  ;; For each dimension d in {0,1}: take rows from table[d] using position_ids[:,:,d]
  (define num-patches (quotient (* H W) (* patch-size patch-size)))
  ;; x positions
  (define pos-x (mx-reshape (mx-slice position-ids (list 0 0 0) (list 1 num-patches 1))
                             (list num-patches)))
  (define pos-y (mx-reshape (mx-slice position-ids (list 0 0 1) (list 1 num-patches 2))
                             (list num-patches)))
  ;; table[0]: [10240, hidden], table[1]: [10240, hidden]
  (define table-x (mx-squeeze (mx-slice pos-table (list 0 0 0)
                                         (list 1 (vision-config-position-embedding-size vcfg) hidden))
                              0))
  (define table-y (mx-squeeze (mx-slice pos-table (list 1 0 0)
                                         (list 2 (vision-config-position-embedding-size vcfg) hidden))
                              0))
  ;; Gather: [num_patches, hidden]
  (define embed-x (mx-take table-x pos-x 0))
  (define embed-y (mx-take table-y pos-y 0))
  ;; Sum and add to projected: [1, num_patches, hidden]
  (define pos-embed (mx-reshape (mx+ embed-x embed-y) (list 1 num-patches hidden)))

  (values (mx+ projected pos-embed) position-ids))

;; ============================================================
;; Spatial pooling (3x3 average pool)
;; ============================================================

;; Average pool patches in k×k blocks.
;; x: [B, num_patches, hidden]
;; position-ids: [1, num_patches, 2]
;; k = pooling_kernel_size
;; Returns: [B, output_patches, hidden]
(define (vision-pool x position-ids vcfg)
  (define k (vision-config-pooling-kernel-size vcfg))
  (define hidden (vision-config-hidden-size vcfg))
  (match-define (list B num-patches _h) (mx-shape x))
  (define output-len (quotient num-patches (* k k)))
  (define scale (mx-astype (mx-from-float (sqrt (exact->inexact hidden))) 'bfloat16))

  ;; Compute pool indices from position IDs
  ;; For each patch at position (col, row), its pool index = floor(row/k) * (pw/k) + floor(col/k)
  ;; We build this in Racket since it's small and only done once
  (define pos-list
    (let ([pos-arr position-ids])
      ;; Read position IDs back to Racket
      (mx-eval! pos-arr)
      (define pos-shape (mx-shape pos-arr))
      (define np (list-ref pos-shape 1))
      (for/list ([i (in-range np)])
        (define col (mx-item-int (mx-reshape (mx-slice pos-arr (list 0 i 0) (list 1 (+ i 1) 1)) '())))
        (define row (mx-item-int (mx-reshape (mx-slice pos-arr (list 0 i 1) (list 1 (+ i 1) 2)) '())))
        (cons col row))))

  ;; Determine grid dimensions from positions
  (define max-col (add1 (apply max (map car pos-list))))
  (define max-row (add1 (apply max (map cdr pos-list))))
  (define pw-pooled (quotient max-col k))

  ;; Assign each patch to a pool index
  (define pool-indices
    (for/list ([p (in-list pos-list)])
      (+ (* (quotient (cdr p) k) pw-pooled)
         (quotient (car p) k))))

  ;; Build weight matrix [num_patches, output_len]: one-hot / k^2
  (define k2 (exact->inexact (* k k)))
  (define weight-data
    (for/list ([pi (in-list pool-indices)])
      (for/list ([j (in-range output-len)])
        (if (= j pi) (/ 1.0 k2) 0.0))))
  (define pool-weights
    (mx-astype
     (mx-array (apply append weight-data) (list num-patches output-len) #:dtype 'float32)
     'bfloat16))

  ;; Pool: x^T @ weights → [B, hidden, output_len] → transpose → [B, output_len, hidden]
  ;; Or equivalently: [B, num_patches, hidden]^T = [B, hidden, num_patches]
  ;; [B, hidden, num_patches] @ [num_patches, output_len] → [B, hidden, output_len]
  (define x-transposed (mx-transpose x '(0 2 1)))
  (define pooled-t (mx-matmul x-transposed pool-weights))
  (define pooled (mx-transpose pooled-t '(0 2 1)))

  ;; Scale by sqrt(hidden_size)
  (mx* pooled scale))

;; ============================================================
;; Full vision encoder forward pass
;; ============================================================

(define (vision-forward weights pixels vcfg)
  (define num-layers (vision-config-num-hidden-layers vcfg))
  (define eps (vision-config-rms-norm-eps vcfg))
  (define rope-freqs (make-vision-rope-freqs (vision-config-head-dim vcfg)
                                              (vision-config-rope-theta vcfg)))

  ;; Patch embedding + position encoding
  (define-values (h position-ids) (patch-embed weights pixels vcfg))

  ;; 27 encoder layers
  (define final-h
    (for/fold ([x h])
              ([i (in-range num-layers)])
      (when (= (modulo i 9) 0)
        (fprintf (current-error-port) "  vision layer ~a/~a...\n" i num-layers)
        (flush-output (current-error-port)))
      (vision-encoder-layer weights i x position-ids vcfg rope-freqs)))

  ;; Spatial pooling
  (define pooled (vision-pool final-h position-ids vcfg))

  ;; Standardization: (x - std_bias) * std_scale
  (define std-bias (get-w weights "vision_tower.std_bias"))
  (define std-scale (get-w weights "vision_tower.std_scale"))
  (mx* (mx- pooled std-bias) std-scale))

;; ============================================================
;; Vision-to-text projection (embed_vision)
;; ============================================================

;; The embedding projection is quantized (U32 weights with bf16 scales/biases)
(define (embed-vision-project weights vision-features
                              #:group-size group-size
                              #:bits bits
                              #:mode [mode "affine"])
  (define eps 1e-6)
  ;; RMSNorm without scale
  (define normed (rms-norm-no-scale vision-features eps))
  ;; Quantized linear projection: 1152 → 5376
  (define w (get-w weights "embed_vision.embedding_projection.weight"))
  (define s (get-w weights "embed_vision.embedding_projection.scales"))
  (define b (get-w weights "embed_vision.embedding_projection.biases"))
  (mx-quantized-matmul normed w s b
                       #:transpose #t
                       #:group-size group-size
                       #:bits bits
                       #:mode mode))

;; ============================================================
;; Token replacement: insert vision embeddings into text sequence
;; ============================================================

;; Replace image_token_id positions in text embeddings with vision features.
;; text-embeds: [B, seq_len, hidden]
;; vision-embeds: [B, num_vision_tokens, hidden]
;; input-ids: list of token IDs
;; image-token-id: the token ID to replace (258880)
;; Returns: [B, seq_len, hidden] with vision features at image token positions
(define (replace-image-tokens text-embeds vision-embeds input-ids image-token-id)
  (match-define (list B seq-len hidden) (mx-shape text-embeds))
  (define num-vision (list-ref (mx-shape vision-embeds) 1))

  ;; Find positions of image_token_id
  (define image-positions
    (for/list ([i (in-range (length input-ids))]
               #:when (= (list-ref input-ids i) image-token-id))
      i))

  (when (not (= (length image-positions) num-vision))
    (error 'replace-image-tokens
           "mismatch: ~a image token positions but ~a vision features"
           (length image-positions) num-vision))

  ;; Replace via slice-update for each vision token
  (for/fold ([embeds text-embeds])
            ([pos (in-list image-positions)]
             [vi (in-range num-vision)])
    (define feat (mx-slice vision-embeds (list 0 vi 0) (list B (+ vi 1) hidden)))
    (mx-slice-update embeds feat
                     (list 0 pos 0) (list B (+ pos 1) hidden))))

;; ============================================================
;; Image loading and preprocessing
;; ============================================================

;; Load an image file, resize to fit within the model's patch budget,
;; and return an MLX tensor [1, 3, H, W] in [0,1] range (bf16).
;;
;; Resizing logic (from HuggingFace Gemma4ImageProcessorFast):
;;   max_patches = vision_soft_tokens_per_image * pooling_kernel_size^2
;;   factor = sqrt(max_patches * patch_size^2 / (H * W))
;;   new_H = floor(H * factor / block) * block  where block = patch_size * pooling_kernel_size
;;   new_W = floor(W * factor / block) * block
(define (load-and-preprocess-image path vcfg
                                    #:vision-soft-tokens [soft-tokens 280])
  (define patch-size (vision-config-patch-size vcfg))
  (define pool-k (vision-config-pooling-kernel-size vcfg))
  (define block (* patch-size pool-k))  ; 48
  (define max-patches (* soft-tokens (* pool-k pool-k)))  ; 2520

  ;; Load bitmap
  (define bmp (read-bitmap path))
  (define orig-w (send bmp get-width))
  (define orig-h (send bmp get-height))
  (printf "  Image: ~ax~a\n" orig-w orig-h)

  ;; Compute target size
  (define factor (sqrt (/ (* max-patches patch-size patch-size)
                          (* orig-h orig-w))))
  (define new-h (* block (quotient (inexact->exact (floor (* orig-h factor))) block)))
  (define new-w (* block (quotient (inexact->exact (floor (* orig-w factor))) block)))
  (when (or (= new-h 0) (= new-w 0))
    (error 'load-and-preprocess-image "image too small after resize: ~ax~a" new-w new-h))
  (printf "  Resized: ~ax~a (~a patches)\n" new-w new-h
          (quotient (* new-h new-w) (* patch-size patch-size)))

  ;; Resize via racket/draw
  (define resized (make-bitmap new-w new-h))
  (define dc (send resized make-dc))
  (send dc set-smoothing 'smoothed)
  (send dc draw-bitmap-section-smooth bmp
        0.0 0.0 (exact->inexact new-w) (exact->inexact new-h)
        0.0 0.0 (exact->inexact orig-w) (exact->inexact orig-h))

  ;; Extract ARGB pixels → raw bytes
  (define pixel-bytes (make-bytes (* new-w new-h 4)))
  (send resized get-argb-pixels 0 0 new-w new-h pixel-bytes)

  ;; Convert ARGB bytes → channel-first RGB float data via C memory
  ;; Layout: [1, 3, H, W]
  (define n-pixels (* new-h new-w))
  (define buf (malloc _float (* 3 n-pixels)))
  (for ([row (in-range new-h)])
    (for ([col (in-range new-w)])
      (define px-offset (* (+ (* row new-w) col) 4))
      ;; ARGB layout: byte 0=A, 1=R, 2=G, 3=B
      (define r (bytes-ref pixel-bytes (+ px-offset 1)))
      (define g (bytes-ref pixel-bytes (+ px-offset 2)))
      (define b (bytes-ref pixel-bytes (+ px-offset 3)))
      (define i (+ (* row new-w) col))
      ;; Channel-first: R plane, then G, then B
      (ptr-set! buf _float i (/ (exact->inexact r) 255.0))
      (ptr-set! buf _float (+ n-pixels i) (/ (exact->inexact g) 255.0))
      (ptr-set! buf _float (+ (* 2 n-pixels) i) (/ (exact->inexact b) 255.0))))

  ;; Create MLX array
  (define shape-buf (list->int-ptr (list 1 3 new-h new-w)))
  (define arr (register-array!
               (mlx_array_new_data buf shape-buf 4 'float32)))
  ;; Convert to bf16
  (mx-astype arr 'bfloat16))

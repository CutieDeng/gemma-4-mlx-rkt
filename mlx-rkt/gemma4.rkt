#lang racket/base

;;; gemma4.rkt — Gemma 4 text-only forward pass
;;;
;;; Implements the language model portion of Gemma4ForConditionalGeneration.
;;; Text-only (no vision/audio) for chat inference.
;;;
;;; Architecture (31B, 6-bit quantized):
;;;   60 layers, hidden_size=5376, heads=32, kv_heads=16 (sliding) / 4 (full)
;;;   Pattern: 5 sliding + 1 full, repeated 10 times
;;;   Sliding window = 1024, full attention = causal
;;;   RoPE: sliding theta=10000, full theta=1M partial_rotary_factor=0.25
;;;   k_eq_v for full attention layers
;;;   Quantization: 6-bit affine, group_size=64

(require racket/match
         racket/list
         racket/hash
         racket/string
         ffi/unsafe
         json
         "mlx.rkt"
         "mlx-c-ffi.rkt")

(provide load-gemma4-model
         gemma4-forward
         gemma4-generate-step
         make-kv-cache)

;; ============================================================
;; Config
;; ============================================================

(struct gemma4-config
  (hidden-size
   num-hidden-layers
   num-attention-heads
   num-kv-heads             ; sliding attention kv heads
   num-global-kv-heads      ; full attention kv heads
   head-dim                 ; sliding attention head dim
   global-head-dim          ; full attention head dim
   intermediate-size
   vocab-size
   rms-norm-eps
   sliding-window
   layer-types              ; vector of "sliding_attention" / "full_attention"
   rope-theta-sliding
   rope-theta-full
   partial-rotary-factor
   final-logit-softcapping
   k-eq-v                   ; use k_eq_v for full attention
   num-kv-shared-layers
   embed-scale              ; sqrt(hidden_size)
   group-size               ; quantization group size
   bits                     ; quantization bits
   quant-mode)              ; quantization mode string
  #:transparent)

(define (parse-config config-path)
  (define js (call-with-input-file config-path read-json))
  (define tc (hash-ref js 'text_config))
  (define qc (hash-ref js 'quantization_config (λ () (hash-ref js 'quantization))))
  (define rope-params (hash-ref tc 'rope_parameters))
  (define sliding-rope (hash-ref rope-params 'sliding_attention))
  (define full-rope (hash-ref rope-params 'full_attention))
  (define hidden-size (hash-ref tc 'hidden_size))
  (gemma4-config
   hidden-size
   (hash-ref tc 'num_hidden_layers)
   (hash-ref tc 'num_attention_heads)
   (hash-ref tc 'num_key_value_heads)
   (hash-ref tc 'num_global_key_value_heads)
   (hash-ref tc 'head_dim)
   (hash-ref tc 'global_head_dim)
   (hash-ref tc 'intermediate_size)
   (hash-ref tc 'vocab_size)
   (hash-ref tc 'rms_norm_eps)
   (hash-ref tc 'sliding_window)
   (list->vector (hash-ref tc 'layer_types))
   (hash-ref sliding-rope 'rope_theta)
   (hash-ref full-rope 'rope_theta)
   (hash-ref full-rope 'partial_rotary_factor 1.0)
   (hash-ref tc 'final_logit_softcapping #f)
   (hash-ref tc 'attention_k_eq_v #f)
   (hash-ref tc 'num_kv_shared_layers 0)
   (sqrt hidden-size)
   (hash-ref qc 'group_size)
   (hash-ref qc 'bits)
   (hash-ref qc 'mode "default")))

;; ============================================================
;; Weight access helpers
;; ============================================================

;; weights is a hash: string -> mlx_array
;; Quantized linear has: name.weight, name.scales, name.biases

(define (get-weight weights name)
  (hash-ref weights name
            (λ () (error 'get-weight "weight not found: ~a" name))))

(define (has-weight? weights name)
  (hash-has-key? weights name))

;; Quantized linear: x @ W^T using quantized_matmul
(define (quantized-linear weights prefix x cfg)
  (define w (get-weight weights (string-append prefix ".weight")))
  (define s (get-weight weights (string-append prefix ".scales")))
  (define b (get-weight weights (string-append prefix ".biases")))
  (mx-quantized-matmul x w s b
                       #:transpose #t
                       #:group-size (gemma4-config-group-size cfg)
                       #:bits (gemma4-config-bits cfg)
                       #:mode (gemma4-config-quant-mode cfg)))

;; Standard RMSNorm: mx.fast.rms_norm(x, 1 + weight, eps)
;; This matches nn.RMSNorm which stores weight and adds 1 at runtime.
(define (rms-norm-standard weights prefix x eps)
  (define w (get-weight weights (string-append prefix ".weight")))
  (define w+1 (mx+ (mx-from-float 1.0) w))
  (mx-rms-norm x w+1 eps))

;; RMSNorm with weight used directly (no +1 offset) — for RMSNormZeroShift
(define (rms-norm-zero-shift weights prefix x eps)
  (define w (get-weight weights (string-append prefix ".weight")))
  (mx-rms-norm x w eps))

;; RMSNorm without weight
(define (rms-norm-no-scale x eps)
  (mx-rms-norm x #f eps))

;; ============================================================
;; GELU approximate (tanh variant)
;; ============================================================

;; gelu_approx(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
;; MLX has this as a built-in but mlx-c doesn't expose nn.gelu_approx.
;; We can compute it: sigmoid(1.702 * x) * x  is the "fast" approx
;; Actually the exact GELU tanh approx is what PyTorch uses.
;; Let's use: x * 0.5 * (1 + tanh(0.7978845608 * (x + 0.044715 * x^3)))

(define sqrt-2/pi 0.7978845608028654)
(define gelu-coeff 0.044715)

(define (mx-gelu-approx x)
  (define x3 (mx* x (mx* x x)))
  (define inner (mx* (mx-from-float sqrt-2/pi)
                     (mx+ x (mx* (mx-from-float gelu-coeff) x3))))
  (mx* (mx* (mx-from-float 0.5) x)
       (mx+ (mx-from-float 1.0) (mx-tanh inner))))

;; ============================================================
;; MLP
;; ============================================================

(define (mlp-forward weights prefix x cfg)
  ;; gate_proj, up_proj, down_proj
  (define gate (quantized-linear weights (string-append prefix ".gate_proj") x cfg))
  (define up (quantized-linear weights (string-append prefix ".up_proj") x cfg))
  (define activated (mx* (mx-gelu-approx gate) up))
  (quantized-linear weights (string-append prefix ".down_proj") activated cfg))

;; ============================================================
;; Attention
;; ============================================================

;; KV cache entry
(struct kv-cache
  ([keys #:mutable]       ; [B, n_kv_heads, seq_len, head_dim] or #f
   [values #:mutable]     ; same
   [offset #:mutable]     ; current position offset
   [max-size #:mutable])  ; max cache size (for sliding window), #f for full
  #:transparent)

(define (make-kv-cache cfg)
  (for/vector ([i (in-range (gemma4-config-num-hidden-layers cfg))])
    (define layer-type (vector-ref (gemma4-config-layer-types cfg) i))
    (kv-cache #f #f 0
              (if (string=? layer-type "sliding_attention")
                  (gemma4-config-sliding-window cfg)
                  #f))))

(define (cache-update! cache new-keys new-values)
  (cond
    [(not (kv-cache-keys cache))
     ;; First time
     (set-kv-cache-keys! cache new-keys)
     (set-kv-cache-values! cache new-values)
     (set-kv-cache-offset! cache (list-ref (mx-shape new-keys) 2))]
    [else
     ;; Concatenate along seq dim (axis=2)
     (define joined-k (mx-concatenate (list (kv-cache-keys cache) new-keys) 2))
     (define joined-v (mx-concatenate (list (kv-cache-values cache) new-values) 2))
     ;; Apply sliding window truncation if needed
     (define max-sz (kv-cache-max-size cache))
     (cond
       [(and max-sz (> (list-ref (mx-shape joined-k) 2) max-sz))
        (define total-len (list-ref (mx-shape joined-k) 2))
        (define start (- total-len max-sz))
        (define shape-k (mx-shape joined-k))
        ;; slice [B, heads, start:, head_dim]
        (set-kv-cache-keys! cache
          (mx-slice joined-k
                    (list 0 0 start 0)
                    (list (list-ref shape-k 0)
                          (list-ref shape-k 1)
                          total-len
                          (list-ref shape-k 3))))
        (set-kv-cache-values! cache
          (mx-slice joined-v
                    (list 0 0 start 0)
                    (list (list-ref shape-k 0)
                          (list-ref shape-k 1)
                          total-len
                          (list-ref shape-k 3))))]
       [else
        (set-kv-cache-keys! cache joined-k)
        (set-kv-cache-values! cache joined-v)])
     (set-kv-cache-offset! cache (list-ref (mx-shape (kv-cache-keys cache)) 2))]))

(define (attention-forward weights prefix x mask cache cfg layer-idx)
  (define layer-type (vector-ref (gemma4-config-layer-types cfg) layer-idx))
  (define is-sliding (string=? layer-type "sliding_attention"))
  (define eps (gemma4-config-rms-norm-eps cfg))

  ;; Head dimensions
  (define head-dim (if is-sliding
                       (gemma4-config-head-dim cfg)
                       (gemma4-config-global-head-dim cfg)))
  (define n-heads (gemma4-config-num-attention-heads cfg))
  (define n-kv-heads (if (and (not is-sliding)
                              (gemma4-config-k-eq-v cfg))
                         (gemma4-config-num-global-kv-heads cfg)
                         (gemma4-config-num-kv-heads cfg)))

  ;; RoPE dimensions
  (define rope-theta (if is-sliding
                         (gemma4-config-rope-theta-sliding cfg)
                         (gemma4-config-rope-theta-full cfg)))
  (define partial-factor (if is-sliding 1.0 (gemma4-config-partial-rotary-factor cfg)))
  (define rope-dims (exact-floor (* head-dim partial-factor)))

  (define use-k-eq-v (and (gemma4-config-k-eq-v cfg) (not is-sliding)))

  (match-define (list B L _) (mx-shape x))
  (define offset (kv-cache-offset cache))

  ;; Q, K projections
  (define queries-flat (quantized-linear weights (string-append prefix ".q_proj") x cfg))
  (define queries (mx-reshape queries-flat (list B L n-heads head-dim)))

  (define keys-raw (quantized-linear weights (string-append prefix ".k_proj") x cfg))
  (define keys-reshaped (mx-reshape keys-raw (list B L n-kv-heads head-dim)))

  ;; V projection (or k_eq_v)
  (define values-raw
    (if use-k-eq-v
        keys-reshaped  ; values = raw keys before k_norm
        (mx-reshape
         (quantized-linear weights (string-append prefix ".v_proj") x cfg)
         (list B L n-kv-heads head-dim))))

  ;; Norms (q_norm and k_norm use standard RMSNorm with +1)
  (define q-normed (rms-norm-standard weights (string-append prefix ".q_norm") queries eps))
  (define k-normed (rms-norm-standard weights (string-append prefix ".k_norm") keys-reshaped eps))
  (define v-normed (rms-norm-no-scale values-raw eps))

  ;; Transpose to [B, heads, L, head_dim]
  (define q-t (mx-transpose q-normed '(0 2 1 3)))
  (define k-t (mx-transpose k-normed '(0 2 1 3)))
  (define v-t (mx-transpose v-normed '(0 2 1 3)))

  ;; RoPE
  (define q-roped (mx-rope q-t rope-dims #:base rope-theta #:offset offset))
  (define k-roped (mx-rope k-t rope-dims #:base rope-theta #:offset offset))

  ;; Update cache
  (cache-update! cache k-roped v-t)
  (define cached-k (kv-cache-keys cache))
  (define cached-v (kv-cache-values cache))

  ;; Attention: scale=1.0 (Gemma4 uses scale=1.0)
  ;; Trim mask to match key length
  (define attn-mask
    (if mask
        (let* ([k-len (list-ref (mx-shape cached-k) 2)]
               [m-shape (mx-shape mask)]
               [m-len (list-ref m-shape (sub1 (length m-shape)))])
          (if (> m-len k-len)
              ;; Slice mask to [..., -k-len:]
              (mx-slice mask
                        (make-list (length m-shape) 0)
                        (let ([s (map (λ (d) d) m-shape)])
                          s) ; keep full shape, we'll handle in sdpa
                        )
              mask))
        #f))

  (define attn-out (mx-sdpa q-roped cached-k cached-v 1.0
                            #:mask attn-mask
                            #:mask-mode (if mask "fused" "none")))

  ;; Reshape back: [B, heads, L, head_dim] -> [B, L, heads*head_dim]
  (define attn-transposed (mx-transpose attn-out '(0 2 1 3)))
  (define attn-flat (mx-reshape attn-transposed (list B L (* n-heads head-dim))))

  ;; Output projection
  (quantized-linear weights (string-append prefix ".o_proj") attn-flat cfg))

;; ============================================================
;; Decoder layer
;; ============================================================

(define (decoder-layer-forward weights prefix x mask cache cfg layer-idx)
  (define eps (gemma4-config-rms-norm-eps cfg))

  ;; Self-attention with pre/post norm (all use standard RMSNorm with +1)
  (define residual x)
  (define h (rms-norm-standard weights (string-append prefix ".input_layernorm") x eps))
  (define attn-prefix (string-append prefix ".self_attn"))
  (define attn-out (attention-forward weights attn-prefix h mask cache cfg layer-idx))
  (define h2 (rms-norm-standard weights (string-append prefix ".post_attention_layernorm") attn-out eps))
  (define h3 (mx+ residual h2))

  ;; MLP with pre/post norm
  (define residual2 h3)
  (define h4 (rms-norm-standard weights (string-append prefix ".pre_feedforward_layernorm") h3 eps))
  (define mlp-out (mlp-forward weights (string-append prefix ".mlp") h4 cfg))
  (define h5 (rms-norm-standard weights (string-append prefix ".post_feedforward_layernorm") mlp-out eps))
  (define h6 (mx+ residual2 h5))

  ;; Layer scalar
  (define scalar-key (string-append prefix ".layer_scalar"))
  (if (has-weight? weights scalar-key)
      (mx* h6 (get-weight weights scalar-key))
      h6))

;; ============================================================
;; Create attention mask
;; ============================================================

(define (create-causal-mask seq-len cache-offset)
  ;; Create a causal mask: [1, 1, seq_len, seq_len + cache_offset]
  ;; mask[i][j] = 0.0 if j <= i + cache_offset, else -inf
  (define total-len (+ seq-len cache-offset))
  (define data
    (for/list ([i (in-range seq-len)])
      (for/list ([j (in-range total-len)])
        (if (<= j (+ i cache-offset)) 0.0 -1e9))))
  (mx-array (apply append data) (list 1 1 seq-len total-len)))

(define (create-sliding-window-mask seq-len cache-offset window-size)
  ;; Like causal, but also mask out positions beyond window-size
  (define total-len (+ seq-len cache-offset))
  (define data
    (for/list ([i (in-range seq-len)])
      (for/list ([j (in-range total-len)])
        (define pos-i (+ i cache-offset))
        (if (and (<= j pos-i)
                 (> j (- pos-i window-size)))
            0.0
            -1e9))))
  (mx-array (apply append data) (list 1 1 seq-len total-len)))

;; ============================================================
;; Full model forward
;; ============================================================

(define (gemma4-forward weights cfg input-ids kv-caches)
  ;; input-ids: list of token ids (1D)
  (define seq-len (length input-ids))
  (define B 1)

  ;; Embedding lookup
  ;; token-arr needs to be 1D for mx-take along axis 0
  (define token-arr (mx-array input-ids (list seq-len) #:dtype 'int32))
  ;; Embedding table - quantized, needs special handling
  (define embed-prefix "language_model.model.embed_tokens")
  (define embed-w (get-weight weights (string-append embed-prefix ".weight")))
  (define embed-dtype (mx-dtype embed-w))

  (define h
    (cond
      ;; Quantized embedding (stored as uint32): dequantize then take
      [(eq? embed-dtype 'uint32)
       (define embed-s (get-weight weights (string-append embed-prefix ".scales")))
       (define embed-b (get-weight weights (string-append embed-prefix ".biases")))
       (define deq (mx-dequantize embed-w embed-s embed-b
                                  #:group-size (gemma4-config-group-size cfg)
                                  #:bits (gemma4-config-bits cfg)))
       (define rows (mx-take deq token-arr 0))
       ;; Reshape to [B, seq_len, hidden_size]
       (mx-reshape rows (list B seq-len (gemma4-config-hidden-size cfg)))]
      [else
       ;; Regular embedding: take rows from weight matrix
       (define rows (mx-take embed-w token-arr 0))
       (mx-reshape rows (list B seq-len (gemma4-config-hidden-size cfg)))]))

  ;; Scale by sqrt(hidden_size)
  (define h-scaled (mx* h (mx-from-float (gemma4-config-embed-scale cfg))))

  ;; Find first layer indices for mask creation
  (define layer-types (gemma4-config-layer-types cfg))
  (define first-full-idx
    (for/first ([i (in-range (vector-length layer-types))]
                #:when (string=? (vector-ref layer-types i) "full_attention"))
      i))
  (define first-sliding-idx
    (for/first ([i (in-range (vector-length layer-types))]
                #:when (string=? (vector-ref layer-types i) "sliding_attention"))
      i))

  ;; Create masks
  (define global-offset
    (if first-full-idx (kv-cache-offset (vector-ref kv-caches first-full-idx)) 0))
  (define sliding-offset
    (if first-sliding-idx (kv-cache-offset (vector-ref kv-caches first-sliding-idx)) 0))

  (define global-mask (create-causal-mask seq-len global-offset))
  (define sliding-mask
    (create-sliding-window-mask seq-len sliding-offset
                                (gemma4-config-sliding-window cfg)))

  ;; Run through layers
  (define final-h
    (for/fold ([h h-scaled])
              ([i (in-range (gemma4-config-num-hidden-layers cfg))])
      (define layer-type (vector-ref layer-types i))
      (define is-full (string=? layer-type "full_attention"))
      (define mask (if is-full global-mask sliding-mask))
      (define cache-i (vector-ref kv-caches i))
      (define prefix (format "language_model.model.layers.~a" i))
      (when (= (modulo i 10) 0)
        (printf "  layer ~a/~a...\n" i (gemma4-config-num-hidden-layers cfg))
        (flush-output))
      (decoder-layer-forward weights prefix h mask cache-i cfg i)))

  ;; Final norm (standard RMSNorm with +1)
  (define normed (rms-norm-standard weights "language_model.model.norm" final-h
                                    (gemma4-config-rms-norm-eps cfg)))

  ;; LM head: tied embeddings — use embed_tokens as linear layer
  ;; For quantized: use quantized_matmul (x @ W^T)
  (define logits
    (cond
      [(eq? embed-dtype 'uint32)
       (define embed-s (get-weight weights (string-append embed-prefix ".scales")))
       (define embed-b (get-weight weights (string-append embed-prefix ".biases")))
       (mx-quantized-matmul normed embed-w embed-s embed-b
                            #:transpose #t
                            #:group-size (gemma4-config-group-size cfg)
                            #:bits (gemma4-config-bits cfg)
                            #:mode (gemma4-config-quant-mode cfg))]
      [else
       ;; logits = normed @ embed_w^T
       (mx-matmul normed (mx-transpose embed-w))]))

  ;; Logit softcapping
  (define softcap (gemma4-config-final-logit-softcapping cfg))
  (if softcap
      (mx* (mx-tanh (mx/ logits (mx-from-float softcap)))
           (mx-from-float softcap))
      logits))

;; ============================================================
;; Load all weights
;; ============================================================

(define (load-gemma4-model model-dir)
  (printf "Loading config...\n")
  (define cfg (parse-config (build-path model-dir "config.json")))
  (printf "  ~a layers, hidden=~a, heads=~a, vocab=~a\n"
          (gemma4-config-num-hidden-layers cfg)
          (gemma4-config-hidden-size cfg)
          (gemma4-config-num-attention-heads cfg)
          (gemma4-config-vocab-size cfg))
  (printf "  quantization: ~a-bit, group_size=~a\n"
          (gemma4-config-bits cfg)
          (gemma4-config-group-size cfg))

  ;; Load all safetensors shards
  (define weights (make-hash))
  (define index-path (build-path model-dir "model.safetensors.index.json"))

  (cond
    [(file-exists? index-path)
     ;; Multi-shard model
     (define index (call-with-input-file index-path read-json))
     (define weight-map (hash-ref index 'weight_map))
     ;; Get unique shard files
     (define shard-files
       (remove-duplicates (hash-values weight-map)))
     (for ([shard (in-list (sort shard-files string<?))])
       (define path (path->string (build-path model-dir shard)))
       (printf "  Loading ~a...\n" shard)
       (flush-output)
       (define shard-weights (mx-load-safetensors path))
       (for ([(k v) (in-hash shard-weights)])
         (hash-set! weights k v)))]
    [else
     ;; Single file
     (define path (path->string (build-path model-dir "model.safetensors")))
     (printf "  Loading ~a...\n" path)
     (set! weights (mx-load-safetensors path))])

  (printf "  Loaded ~a weight tensors\n" (hash-count weights))
  (mx-memory-info)

  (values cfg weights))

;; ============================================================
;; Generate one token (greedy)
;; ============================================================

(define (gemma4-generate-step weights cfg token-ids kv-caches)
  ;; token-ids: list of ints (can be full prompt or single token)
  (define logits (gemma4-forward weights cfg token-ids kv-caches))
  ;; logits shape: [1, seq_len, vocab_size]
  ;; Take last position
  (define last-logits (mx-slice logits
                                (list 0 (sub1 (length token-ids)) 0)
                                (list 1 (length token-ids)
                                      (gemma4-config-vocab-size cfg))))
  (define squeezed (mx-reshape last-logits
                                (list (gemma4-config-vocab-size cfg))))
  ;; Greedy: argmax
  (define token-id (mx-argmax squeezed #:axis 0))
  (mx-eval! token-id)
  (mx-item-int token-id))

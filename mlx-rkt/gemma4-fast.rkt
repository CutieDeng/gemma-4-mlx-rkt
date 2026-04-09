#lang racket/base

;;; gemma4-fast.rkt — Optimized Gemma 4 forward pass
;;;
;;; Optimizations over gemma4.rkt:
;;;   1. Decode (seq_len=1) uses "causal" mask-mode → no manual mask allocation
;;;      Sliding window layers still get explicit mask during prefill only
;;;   2. GELU fast approximation: sigmoid(1.702*x)*x (3 ops vs 5)
;;;   3. Weight key pre-computation: all layer weight names cached in vectors

(require racket/match
         racket/list
         racket/hash
         racket/string
         racket/vector
         ffi/unsafe
         json
         "mlx.rkt"
         "mlx-c-ffi.rkt")

(provide load-gemma4-model
         gemma4-forward
         gemma4-generate-step
         gemma4-generate-step-compiled
         make-compiled-decode-step
         make-kv-cache
         ;; Config accessors
         gemma4-config-num-hidden-layers
         gemma4-config-hidden-size
         gemma4-config-bits
         gemma4-config-group-size
         gemma4-config-quant-mode
         ;; KV cache accessors
         kv-cache-keys kv-cache-values kv-cache-offset kv-cache-position
         set-kv-cache-keys! set-kv-cache-values! set-kv-cache-offset!
         clone-kv-caches
        free-kv-caches!)

;; ============================================================
;; Config (identical to gemma4.rkt)
;; ============================================================

(struct gemma4-config
  (hidden-size
   num-hidden-layers
   num-attention-heads
   num-kv-heads
   num-global-kv-heads
   head-dim
   global-head-dim
   intermediate-size
   vocab-size
   rms-norm-eps
   sliding-window
   layer-types
   rope-theta-sliding
   rope-theta-full
   partial-rotary-factor
   final-logit-softcapping
   k-eq-v
   num-kv-shared-layers
   embed-scale
   query-pre-attn-scalar  ; 1/sqrt(this) scales Q·K^T before softmax
   group-size
   bits
   quant-mode)
  #:transparent)

(define (parse-config config-path)
  (unless (file-exists? config-path)
    (error 'parse-config
           "config.json not found at ~a — is this a valid model directory?"
           config-path))
  (define js (call-with-input-file config-path read-json))

  ;; Architecture check: this project only supports gemma4
  (define model-type (hash-ref js 'model_type #f))
  (when model-type
    (unless (string-contains? (string-downcase model-type) "gemma")
      (fprintf (current-error-port)
               "[WARN] model_type is \"~a\" — this implementation only supports gemma4.\n"
               model-type)
      (fprintf (current-error-port)
               "  Inference results may be incorrect for non-Gemma architectures.\n"))
  ) ;; when model-type

  (define tc
    (hash-ref js 'text_config
              (λ ()
                (error 'parse-config
                       "config.json has no 'text_config' key — not a Gemma4 model config"))))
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
   (hash-ref tc 'query_pre_attn_scalar (hash-ref tc 'head_dim))
   (hash-ref qc 'group_size)
   (hash-ref qc 'bits)
   (hash-ref qc 'mode "affine")))

;; ============================================================
;; OPT 3: Pre-computed weight key cache
;; ============================================================
;; Avoids ~420 string-append calls per token.
;; Built once after config is known, indexed by layer number.

(struct layer-keys
  (input-layernorm
   post-attention-layernorm
   pre-feedforward-layernorm
   post-feedforward-layernorm
   layer-scalar
   ;; self_attn sub-keys
   attn-q-proj-w attn-q-proj-s attn-q-proj-b
   attn-k-proj-w attn-k-proj-s attn-k-proj-b
   attn-v-proj-w attn-v-proj-s attn-v-proj-b
   attn-o-proj-w attn-o-proj-s attn-o-proj-b
   attn-q-norm attn-k-norm
   ;; mlp sub-keys
   mlp-gate-w mlp-gate-s mlp-gate-b
   mlp-up-w mlp-up-s mlp-up-b
   mlp-down-w mlp-down-s mlp-down-b)
  #:transparent)

(define (build-layer-keys num-layers)
  (for/vector ([i (in-range num-layers)])
    (define p (format "language_model.model.layers.~a" i))
    (define a (string-append p ".self_attn"))
    (define m (string-append p ".mlp"))
    (layer-keys
     (string-append p ".input_layernorm.weight")
     (string-append p ".post_attention_layernorm.weight")
     (string-append p ".pre_feedforward_layernorm.weight")
     (string-append p ".post_feedforward_layernorm.weight")
     (string-append p ".layer_scalar")
     ;; attn projections
     (string-append a ".q_proj.weight") (string-append a ".q_proj.scales") (string-append a ".q_proj.biases")
     (string-append a ".k_proj.weight") (string-append a ".k_proj.scales") (string-append a ".k_proj.biases")
     (string-append a ".v_proj.weight") (string-append a ".v_proj.scales") (string-append a ".v_proj.biases")
     (string-append a ".o_proj.weight") (string-append a ".o_proj.scales") (string-append a ".o_proj.biases")
     (string-append a ".q_norm.weight") (string-append a ".k_norm.weight")
     ;; mlp projections
     (string-append m ".gate_proj.weight") (string-append m ".gate_proj.scales") (string-append m ".gate_proj.biases")
     (string-append m ".up_proj.weight")   (string-append m ".up_proj.scales")   (string-append m ".up_proj.biases")
     (string-append m ".down_proj.weight") (string-append m ".down_proj.scales") (string-append m ".down_proj.biases"))))

;; Global key cache (set after model load)
(define *layer-keys* #f)

;; ============================================================
;; Weight access
;; ============================================================

(define (get-weight weights name)
  (hash-ref weights name
            (λ () (error 'get-weight "weight not found: ~a" name))))

(define (has-weight? weights name)
  (hash-has-key? weights name))

;; Quantized linear with pre-resolved keys
(define (qlinear weights w-key s-key b-key x cfg)
  (mx-quantized-matmul x
                       (hash-ref weights w-key)
                       (hash-ref weights s-key)
                       (hash-ref weights b-key)
                       #:transpose #t
                       #:group-size (gemma4-config-group-size cfg)
                       #:bits (gemma4-config-bits cfg)
                       #:mode (gemma4-config-quant-mode cfg)))

;; RMSNorm with pre-resolved weight key
(define (rms-norm weights key x eps)
  (mx-rms-norm x (hash-ref weights key) eps))

(define (rms-norm-no-scale x eps)
  (mx-rms-norm x #f eps))

;; ============================================================
;; GELU — gelu_pytorch_tanh (matches config hidden_activation)
;; ============================================================
;; 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
;; All constants pre-cast to bf16 to avoid fp32 promotion (OPT 13).

(define gelu-coeff   (mx-astype (mx-from-float 0.044715) 'bfloat16))
(define gelu-sqrt2pi (mx-astype (mx-from-float 0.7978845608028654) 'bfloat16))
(define gelu-half    (mx-astype (mx-from-float 0.5) 'bfloat16))
(define gelu-one     (mx-astype (mx-from-float 1.0) 'bfloat16))

(define (mx-gelu-tanh x)
  (define x3 (mx* x (mx* x x)))
  (define inner (mx* gelu-sqrt2pi (mx+ x (mx* gelu-coeff x3))))
  (mx* gelu-half (mx* x (mx+ gelu-one (mx-tanh inner))))
) ;; mx-gelu-tanh

;; ============================================================
;; MLP (with pre-computed keys)
;; ============================================================

(define (mlp-forward weights lk x cfg)
  (define gate (qlinear weights
                        (layer-keys-mlp-gate-w lk) (layer-keys-mlp-gate-s lk) (layer-keys-mlp-gate-b lk)
                        x cfg))
  (define up (qlinear weights
                      (layer-keys-mlp-up-w lk) (layer-keys-mlp-up-s lk) (layer-keys-mlp-up-b lk)
                      x cfg))
  (define activated (mx* (mx-gelu-tanh gate) up))
  (qlinear weights
           (layer-keys-mlp-down-w lk) (layer-keys-mlp-down-s lk) (layer-keys-mlp-down-b lk)
           activated cfg))

;; ============================================================
;; KV Cache — pre-allocated buffer + slice update
;; ============================================================
;; Grows in chunks of CACHE-CHUNK. Each decode step writes into
;; the next slot via mx-slice-update instead of mx-concatenate.
;; This eliminates O(n) copies per token (the main bottleneck).

(define CACHE-CHUNK 256)  ; pre-allocate in chunks (like mlx-lm)

(struct kv-cache
  ([keys #:mutable]
   [values #:mutable]
   [offset #:mutable]       ; number of valid entries in buffer (write position)
   [capacity #:mutable]     ; allocated buffer length along seq axis
   [max-size #:mutable]     ; sliding window limit (or #f)
   [position #:mutable]     ; total tokens seen (RoPE offset, never resets)
   ;; KV cache quantization (all #f when disabled)
   [keys-scales #:mutable]
   [keys-biases #:mutable]
   [values-scales #:mutable]
   [values-biases #:mutable]
   [quant-bits #:mutable]       ; #f or int (e.g. 8)
   [quant-group-size #:mutable]) ; int (e.g. 64)
  #:transparent)

(define (make-kv-cache cfg #:kv-quant-bits [qbits #f] #:kv-quant-group-size [qgs 64])
  (for/vector ([i (in-range (gemma4-config-num-hidden-layers cfg))])
    (define layer-type (vector-ref (gemma4-config-layer-types cfg) i))
    (kv-cache #f #f 0 0
              (if (string=? layer-type "sliding_attention")
                  (gemma4-config-sliding-window cfg)
                  #f)
              0              ; position (total tokens seen)
              #f #f #f #f    ; no quantization data yet
              qbits qgs)))

;; Clone KV caches — shallow copy of struct fields.
;; Safe because mx-slice-update returns a NEW array; the snapshot's pointers
;; remain valid even after the clone's caches are mutated.
;;
;; All referenced arrays are pinned so arena-sweep! won't free them.  The
;; caller owns the returned vector and is responsible for un-pinning +
;; freeing when it's no longer needed (e.g., via free-kv-caches!).
(define (clone-kv-caches kv-caches)
  (for/vector ([cache (in-vector kv-caches)])
    (define k (kv-cache-keys cache))
    (define v (kv-cache-values cache))
    (define ks (kv-cache-keys-scales cache))
    (define kb (kv-cache-keys-biases cache))
    (define vs (kv-cache-values-scales cache))
    (define vb (kv-cache-values-biases cache))
    (mx-pin! k) (mx-pin! v)
    (when ks (mx-pin! ks)) (when kb (mx-pin! kb))
    (when vs (mx-pin! vs)) (when vb (mx-pin! vb))
    (kv-cache k v
              (kv-cache-offset cache)
              (kv-cache-capacity cache)
              (kv-cache-max-size cache)
              (kv-cache-position cache)
              ks kb vs vb
              (kv-cache-quant-bits cache)
              (kv-cache-quant-group-size cache))))

;; Explicitly unpin and free every MLX array held by a KV cache vector.
;; Call this when a request is finished (or a system-prompt cache entry
;; is evicted) — otherwise the pinned buffers leak indefinitely.
(define (free-kv-caches! kv-caches)
  (for ([cache (in-vector kv-caches)])
    (mx-release! (kv-cache-keys cache))
    (mx-release! (kv-cache-values cache))
    (mx-release! (kv-cache-keys-scales cache))
    (mx-release! (kv-cache-keys-biases cache))
    (mx-release! (kv-cache-values-scales cache))
    (mx-release! (kv-cache-values-biases cache))
    (set-kv-cache-keys! cache #f)
    (set-kv-cache-values! cache #f)
    (set-kv-cache-keys-scales! cache #f)
    (set-kv-cache-keys-biases! cache #f)
    (set-kv-cache-values-scales! cache #f)
    (set-kv-cache-values-biases! cache #f)
    (set-kv-cache-offset! cache 0)
    (set-kv-cache-position! cache 0)
    (set-kv-cache-capacity! cache 0)))

;; Ensure buffer can hold at least `needed` entries on seq axis
(define (cache-ensure-capacity! cache needed B n-heads head-dim dtype)
  (when (> needed (kv-cache-capacity cache))
    ;; Round up to next CACHE-CHUNK boundary
    (define new-cap (* CACHE-CHUNK (quotient (+ needed CACHE-CHUNK -1) CACHE-CHUNK)))
    (define new-buf-k (mx-zeros (list B n-heads new-cap head-dim) #:dtype dtype))
    (define new-buf-v (mx-zeros (list B n-heads new-cap head-dim) #:dtype dtype))
    (define old-off (kv-cache-offset cache))
    ;; Copy existing data if any
    (define old-buf-k (kv-cache-keys cache))
    (define old-buf-v (kv-cache-values cache))
    (when (and old-buf-k (> old-off 0))
      (set! new-buf-k
        (mx-slice-update new-buf-k
                         (mx-slice old-buf-k
                                   (list 0 0 0 0)
                                   (list B n-heads old-off head-dim))
                         (list 0 0 0 0)
                         (list B n-heads old-off head-dim)))
      (set! new-buf-v
        (mx-slice-update new-buf-v
                         (mx-slice old-buf-v
                                   (list 0 0 0 0)
                                   (list B n-heads old-off head-dim))
                         (list 0 0 0 0)
                         (list B n-heads old-off head-dim))))
    ;; Old buffers were pinned (KV cache persists across steps).  Unpin
    ;; so arena-sweep! reclaims them after mx-eval! materializes the
    ;; slice-update copies.  Pin the new buffers to keep them alive.
    (when old-buf-k (mx-unpin! old-buf-k))
    (when old-buf-v (mx-unpin! old-buf-v))
    (mx-pin! new-buf-k)
    (mx-pin! new-buf-v)
    (set-kv-cache-keys! cache new-buf-k)
    (set-kv-cache-values! cache new-buf-v)
    (set-kv-cache-capacity! cache new-cap)))

;; Write new K/V into the next slot(s) of the pre-allocated buffer
(define (cache-update! cache new-keys new-values)
  (define new-seq-len (list-ref (mx-shape new-keys) 2))
  (define offset (kv-cache-offset cache))
  (define needed (+ offset new-seq-len))

  ;; First-time init: get shape info from the incoming tensors
  (define shape-k (mx-shape new-keys))
  (define B (list-ref shape-k 0))
  (define n-heads (list-ref shape-k 1))
  (define head-dim (list-ref shape-k 3))
  (define dtype (mx-dtype new-keys))

  ;; Ensure we have enough capacity
  (cache-ensure-capacity! cache needed B n-heads head-dim dtype)

  ;; Write into buffer at [offset : offset+new-seq-len] along axis 2.
  ;; Arena-managed: unpin the old buffer so it's reclaimed on sweep,
  ;; pin the new buffer produced by slice-update.
  (define old-k (kv-cache-keys cache))
  (define old-v (kv-cache-values cache))
  (define new-k (mx-slice-update old-k new-keys
                                 (list 0 0 offset 0)
                                 (list B n-heads needed head-dim)))
  (define new-v (mx-slice-update old-v new-values
                                 (list 0 0 offset 0)
                                 (list B n-heads needed head-dim)))
  (when old-k (mx-unpin! old-k))
  (when old-v (mx-unpin! old-v))
  (mx-pin! new-k)
  (mx-pin! new-v)
  (set-kv-cache-keys! cache new-k)
  (set-kv-cache-values! cache new-v)
  (set-kv-cache-offset! cache needed)
  (set-kv-cache-position! cache (+ (kv-cache-position cache) new-seq-len))

  ;; Sliding window: rotate if exceeded
  (define max-sz (kv-cache-max-size cache))
  (when (and max-sz (> needed max-sz))
    ;; Keep only the last max-sz entries
    (define start (- needed max-sz))
    (define trimmed-k (mx-slice (kv-cache-keys cache)
                                (list 0 0 start 0)
                                (list B n-heads needed head-dim)))
    (define trimmed-v (mx-slice (kv-cache-values cache)
                                (list 0 0 start 0)
                                (list B n-heads needed head-dim)))
    ;; Write trimmed data back to the beginning of the buffer
    (define pre-rot-k (kv-cache-keys cache))
    (define pre-rot-v (kv-cache-values cache))
    (define rot-k (mx-slice-update pre-rot-k trimmed-k
                                   (list 0 0 0 0)
                                   (list B n-heads max-sz head-dim)))
    (define rot-v (mx-slice-update pre-rot-v trimmed-v
                                   (list 0 0 0 0)
                                   (list B n-heads max-sz head-dim)))
    (mx-unpin! pre-rot-k)
    (mx-unpin! pre-rot-v)
    (mx-pin! rot-k)
    (mx-pin! rot-v)
    (set-kv-cache-keys! cache rot-k)
    (set-kv-cache-values! cache rot-v)
    (set-kv-cache-offset! cache max-sz)))

;; ============================================================
;; KV cache quantization helpers
;; ============================================================

;; Restore bf16 keys/values from quantized state.
;; Must be called BEFORE cache-update! so slice-update operates on bf16.
(define (cache-dequantize! cache)
  (define bits (kv-cache-quant-bits cache))
  (define gs (kv-cache-quant-group-size cache))
  (when (kv-cache-keys-scales cache)  ; only if actually quantized
    (define old-k   (kv-cache-keys cache))
    (define old-v   (kv-cache-values cache))
    (define old-ks  (kv-cache-keys-scales cache))
    (define old-kb  (kv-cache-keys-biases cache))
    (define old-vs  (kv-cache-values-scales cache))
    (define old-vb  (kv-cache-values-biases cache))
    (define deq-k (mx-dequantize old-k old-ks old-kb
                                 #:group-size gs #:bits bits))
    (define deq-v (mx-dequantize old-v old-vs old-vb
                                 #:group-size gs #:bits bits))
    (mx-unpin! old-k)  (mx-unpin! old-v)
    (mx-unpin! old-ks) (mx-unpin! old-kb)
    (mx-unpin! old-vs) (mx-unpin! old-vb)
    (mx-pin! deq-k) (mx-pin! deq-v)
    (set-kv-cache-keys! cache deq-k)
    (set-kv-cache-values! cache deq-v)
    ;; Clear quantization arrays
    (set-kv-cache-keys-scales! cache #f)
    (set-kv-cache-keys-biases! cache #f)
    (set-kv-cache-values-scales! cache #f)
    (set-kv-cache-values-biases! cache #f)))

;; Quantize the bf16 keys/values in-place for memory savings.
;; Called AFTER SDPA has read the bf16 data.
(define (cache-quantize! cache)
  (define bits (kv-cache-quant-bits cache))
  (define gs (kv-cache-quant-group-size cache))
  (define off (kv-cache-offset cache))
  (when (and bits (> off 0) (kv-cache-keys cache))
    ;; Only quantize the valid portion [0:offset]
    (define k-shape (mx-shape (kv-cache-keys cache)))
    (define B (list-ref k-shape 0))
    (define nh (list-ref k-shape 1))
    (define hd (list-ref k-shape 3))
    (define valid-k (mx-slice (kv-cache-keys cache)
                              (list 0 0 0 0) (list B nh off hd)))
    (define valid-v (mx-slice (kv-cache-values cache)
                              (list 0 0 0 0) (list B nh off hd)))
    (define-values (kq ks kb) (mx-quantize valid-k #:group-size gs #:bits bits))
    (define-values (vq vs vb) (mx-quantize valid-v #:group-size gs #:bits bits))
    ;; Replace pinned bf16 buffers with quantized triples
    (mx-unpin! (kv-cache-keys cache))
    (mx-unpin! (kv-cache-values cache))
    (mx-pin! kq) (mx-pin! ks) (mx-pin! kb)
    (mx-pin! vq) (mx-pin! vs) (mx-pin! vb)
    (set-kv-cache-keys! cache kq)
    (set-kv-cache-keys-scales! cache ks)
    (set-kv-cache-keys-biases! cache kb)
    (set-kv-cache-values! cache vq)
    (set-kv-cache-values-scales! cache vs)
    (set-kv-cache-values-biases! cache vb)
    ;; Reset capacity — after dequantize, cache-ensure-capacity! will
    ;; reallocate a fresh bf16 buffer (capacity no longer matches)
    (set-kv-cache-capacity! cache 0)))

;; ============================================================
;; Attention (with OPT 1: causal mask-mode for decode)
;; ============================================================

(define (attention-forward weights lk x mask is-decode cache cfg layer-idx)
  (define layer-type (vector-ref (gemma4-config-layer-types cfg) layer-idx))
  (define is-sliding (string=? layer-type "sliding_attention"))
  (define eps (gemma4-config-rms-norm-eps cfg))

  (define head-dim (if is-sliding
                       (gemma4-config-head-dim cfg)
                       (gemma4-config-global-head-dim cfg)))
  (define n-heads (gemma4-config-num-attention-heads cfg))
  (define n-kv-heads (if (and (not is-sliding) (gemma4-config-k-eq-v cfg))
                         (gemma4-config-num-global-kv-heads cfg)
                         (gemma4-config-num-kv-heads cfg)))

  (define raw-rope-theta (if is-sliding
                              (gemma4-config-rope-theta-sliding cfg)
                              (gemma4-config-rope-theta-full cfg)))
  (define partial-factor (if is-sliding 1.0 (gemma4-config-partial-rotary-factor cfg)))
  (define rope-dims (inexact->exact (floor (* head-dim partial-factor))))
  ;; Proportional RoPE fix: Python computes inv_freq = 1/base^(i/head_dim),
  ;; but MLX fast.rope computes 1/base^(i/dims).  When partial_factor < 1,
  ;; dims < head_dim, so frequencies diverge.  Using base^partial_factor
  ;; as effective base gives: 1/(base^p)^(i/rope_dims) = 1/base^(p*i/rope_dims)
  ;; = 1/base^(i/head_dim) since rope_dims = head_dim * p.
  (define rope-theta (expt raw-rope-theta partial-factor))
  (define use-k-eq-v (and (gemma4-config-k-eq-v cfg) (not is-sliding)))

  (match-define (list B L _) (mx-shape x))
  ;; RoPE uses position (total tokens seen), not offset (buffer write pos).
  ;; These diverge after sliding window trimming.
  (define offset (kv-cache-position cache))

  ;; Q, K projections (using pre-computed keys)
  (define queries-flat (qlinear weights
                                (layer-keys-attn-q-proj-w lk) (layer-keys-attn-q-proj-s lk) (layer-keys-attn-q-proj-b lk)
                                x cfg))
  (define queries (mx-reshape queries-flat (list B L n-heads head-dim)))

  (define keys-raw (qlinear weights
                            (layer-keys-attn-k-proj-w lk) (layer-keys-attn-k-proj-s lk) (layer-keys-attn-k-proj-b lk)
                            x cfg))
  (define keys-reshaped (mx-reshape keys-raw (list B L n-kv-heads head-dim)))

  (define values-raw
    (cond
      [use-k-eq-v keys-reshaped]
      [else
       (define v-proj (qlinear weights
                                (layer-keys-attn-v-proj-w lk) (layer-keys-attn-v-proj-s lk) (layer-keys-attn-v-proj-b lk)
                                x cfg))
       (mx-reshape v-proj (list B L n-kv-heads head-dim))]
    ) ;; values-raw
  )

  ;; Norms — Q and K use learned-weight RMSNorm; V uses scale-free RMSNorm
  ;; (v_norm has with_scale=False in Python, i.e. no weight parameter)
  (define q-normed (rms-norm weights (layer-keys-attn-q-norm lk) queries eps))
  (define k-normed (rms-norm weights (layer-keys-attn-k-norm lk) keys-reshaped eps))
  (define v-normed (rms-norm-no-scale values-raw eps))

  ;; Transpose to [B, heads, L, head_dim]
  (define q-t (mx-transpose q-normed '(0 2 1 3)))
  (define k-t (mx-transpose k-normed '(0 2 1 3)))
  (define v-t (mx-transpose v-normed '(0 2 1 3)))

  ;; RoPE (uses effective base for proportional RoPE correctness)
  (define q-roped (mx-rope q-t rope-dims #:base rope-theta #:offset offset))
  (define k-roped (mx-rope k-t rope-dims #:base rope-theta #:offset offset))

  ;; KV cache quantization: restore bf16 before cache-update!
  (when (kv-cache-quant-bits cache)
    (cache-dequantize! cache))

  ;; Update cache (slice-update into pre-allocated buffer)
  (cache-update! cache k-roped v-t)
  ;; Read only the valid portion [0:offset] from the buffer
  (define new-offset (kv-cache-offset cache))
  (define cached-k (mx-slice (kv-cache-keys cache)
                             (list 0 0 0 0)
                             (list B n-kv-heads new-offset head-dim)))
  (define cached-v (mx-slice (kv-cache-values cache)
                             (list 0 0 0 0)
                             (list B n-kv-heads new-offset head-dim)))

  ;; === OPT 1: Smart mask selection ===
  (define-values (attn-mask mask-mode)
    (cond
      [(and is-decode (not is-sliding))
       (values #f "causal")]
      [mask
       (define k-len new-offset)
       (define m-shape (mx-shape mask))
       (define m-len (list-ref m-shape (sub1 (length m-shape))))
       (cond
         [(> m-len k-len)
          ;; Trim mask's last dim to match actual KV cache length
          ;; (happens when sliding window trimming reduces cache size)
          (define trimmed-shape
            (append (take m-shape (sub1 (length m-shape)))
                    (list k-len)))
          (define trimmed-mask
            (mx-slice mask (make-list (length m-shape) 0) trimmed-shape))
          (values trimmed-mask "array")]
         [else (values mask "array")]
       ) ;; mask trim cond
       ]
      [else (values #f "")])
  ) ;; attn-mask / mask-mode

  (define attn-scale 1.0)  ;; Gemma4 uses scaling=1.0 (no 1/sqrt(d))
  (define attn-out (mx-sdpa q-roped cached-k cached-v attn-scale
                            #:mask attn-mask
                            #:mask-mode mask-mode))

  ;; KV cache quantization: compress after SDPA has read the bf16 data
  (when (kv-cache-quant-bits cache)
    (cache-quantize! cache))

  ;; Reshape back
  (define attn-transposed (mx-transpose attn-out '(0 2 1 3)))
  (define attn-flat (mx-reshape attn-transposed (list B L (* n-heads head-dim))))

  ;; Output projection
  (qlinear weights
           (layer-keys-attn-o-proj-w lk) (layer-keys-attn-o-proj-s lk) (layer-keys-attn-o-proj-b lk)
           attn-flat cfg))

;; ============================================================
;; Decoder layer (with pre-computed keys)
;; ============================================================

(define (decoder-layer-forward weights lk x mask is-decode cache cfg layer-idx)
  (define eps (gemma4-config-rms-norm-eps cfg))

  ;; Self-attention with pre/post norm
  (define residual x)
  (define h (rms-norm weights (layer-keys-input-layernorm lk) x eps))
  (define attn-out (attention-forward weights lk h mask is-decode cache cfg layer-idx))
  (define h2 (rms-norm weights (layer-keys-post-attention-layernorm lk) attn-out eps))
  (define h3 (mx+ residual h2))

  ;; MLP with pre/post norm
  (define residual2 h3)
  (define h4 (rms-norm weights (layer-keys-pre-feedforward-layernorm lk) h3 eps))
  (define mlp-out (mlp-forward weights lk h4 cfg))
  (define h5 (rms-norm weights (layer-keys-post-feedforward-layernorm lk) mlp-out eps))
  (define h6 (mx+ residual2 h5))

  ;; Layer scalar
  (define scalar-key (layer-keys-layer-scalar lk))
  (cond
    [(has-weight? weights scalar-key)
     (mx* h6 (get-weight weights scalar-key))]
    [else h6]
  ) ;; layer output with scalar
) ;; decoder-layer-forward

;; ============================================================
;; Mask creation (only used during prefill)
;; ============================================================

(define (create-causal-mask seq-len cache-offset)
  (define total-len (+ seq-len cache-offset))
  (define data
    (for/list ([i (in-range seq-len)])
      (for/list ([j (in-range total-len)])
        (if (<= j (+ i cache-offset)) 0.0 -1e9))))
  ;; OPT 13: bf16 mask matches bf16 K/V (SDPA requires mask promotes to output dtype)
  (mx-astype (mx-array (apply append data) (list 1 1 seq-len total-len)) 'bfloat16))

(define (create-sliding-window-mask seq-len cache-offset window-size)
  (define total-len (+ seq-len cache-offset))
  (define data
    (for/list ([i (in-range seq-len)])
      (for/list ([j (in-range total-len)])
        (define pos-i (+ i cache-offset))
        (if (and (<= j pos-i) (> j (- pos-i window-size)))
            0.0 -1e9))))
  (mx-astype (mx-array (apply append data) (list 1 1 seq-len total-len)) 'bfloat16))

;; ============================================================
;; Full model forward
;; ============================================================

;; #:vision-embeds — if provided (and not #f), an MLX array [B, N, hidden]
;; of projected vision features to insert at image_token_id positions.
;; #:image-token-id — the token ID marking image placeholder positions.
(define (gemma4-forward weights cfg input-ids kv-caches
                        #:vision-embeds [vision-embeds #f]
                        #:image-token-id [image-token-id 258880])
  (define seq-len (length input-ids))
  (define B 1)

  ;; Embedding lookup
  (define token-arr (mx-array input-ids (list seq-len) #:dtype 'int32))
  (define embed-prefix "language_model.model.embed_tokens")
  (define embed-w (get-weight weights (string-append embed-prefix ".weight")))
  (define embed-dtype (mx-dtype embed-w))

  ;; OPT 12: Gather-then-dequantize.
  (define h
    (cond
      [(eq? embed-dtype 'uint32)
       (define embed-s (get-weight weights (string-append embed-prefix ".scales")))
       (define embed-b (get-weight weights (string-append embed-prefix ".biases")))
       (define rows-w (mx-take embed-w token-arr 0))
       (define rows-s (mx-take embed-s token-arr 0))
       (define rows-b (mx-take embed-b token-arr 0))
       (define deq (mx-dequantize rows-w rows-s rows-b
                                  #:group-size (gemma4-config-group-size cfg)
                                  #:bits (gemma4-config-bits cfg)))
       (mx-reshape deq (list B seq-len (gemma4-config-hidden-size cfg)))]
      [else
       (define rows (mx-take embed-w token-arr 0))
       (mx-reshape rows (list B seq-len (gemma4-config-hidden-size cfg)))]
    ) ;; h embedding
  )

  ;; Multimodal: replace image_token_id positions with vision embeddings
  ;; in the UNSCALED embedding space, then apply embed_scale to everything.
  ;; (HF reference scales after replacement, not before.)
  (define h-replaced
    (cond
      [vision-embeds
       (define hidden (gemma4-config-hidden-size cfg))
       (define num-vision (list-ref (mx-shape vision-embeds) 1))
       ;; Find first image_token_id position (start of contiguous block)
       (define start-pos
         (for/first ([i (in-range seq-len)]
                     #:when (= (list-ref input-ids i) image-token-id))
           i))
       (when (not start-pos)
         (error 'gemma4-forward "vision-embeds given but no image_token_id in input"))
       ;; Single slice-update: replace positions [start .. start+num_vision)
       (mx-slice-update h vision-embeds
                        (list 0 start-pos 0)
                        (list B (+ start-pos num-vision) hidden))]
      [else h]
    ) ;; h-replaced
  )

  ;; OPT 13: bf16 scalar — without astype, fp32 scale would promote h to fp32
  ;; for the entire forward pass (and the KV cache).
  (define h-final (mx* h-replaced (mx-astype (mx-from-float (gemma4-config-embed-scale cfg)) 'bfloat16)))

  (define is-decode (= seq-len 1))

  ;; === OPT 1: Only create masks during prefill ===
  ;; Decode full-attention: use "causal" mask-mode (no array allocation)
  ;; Decode sliding-attention: still needs explicit mask
  (define layer-types-v (gemma4-config-layer-types cfg))
  (define first-sliding-idx
    (for/first ([i (in-range (vector-length layer-types-v))]
                #:when (string=? (vector-ref layer-types-v i) "sliding_attention"))
      i))
  (define sliding-offset
    (if first-sliding-idx
        (kv-cache-offset (vector-ref kv-caches first-sliding-idx))
        0))
  (define sliding-mask
    (create-sliding-window-mask seq-len sliding-offset
                                (gemma4-config-sliding-window cfg)))
  (define global-mask
    (cond
      [is-decode #f]
      [else
       (define first-full-idx
         (for/first ([i (in-range (vector-length layer-types-v))]
                     #:when (string=? (vector-ref layer-types-v i) "full_attention"))
           i))
       (define global-offset
         (if first-full-idx
             (kv-cache-offset (vector-ref kv-caches first-full-idx))
             0))
       (create-causal-mask seq-len global-offset)]
    ) ;; global-mask
  )

  ;; Run through layers (using pre-computed keys)
  (define layer-types (gemma4-config-layer-types cfg))
  (define final-h
    (for/fold ([h h-final])
              ([i (in-range (gemma4-config-num-hidden-layers cfg))])
      (define is-full (string=? (vector-ref layer-types i) "full_attention"))
      (define mask (if is-full global-mask sliding-mask))
      (define cache-i (vector-ref kv-caches i))
      (define lk (vector-ref *layer-keys* i))
      ;; Layer progress logging disabled — too noisy with chunked prefill
      (decoder-layer-forward weights lk h mask is-decode cache-i cfg i)))

  ;; Final norm
  (define normed (rms-norm weights "language_model.model.norm.weight" final-h
                           (gemma4-config-rms-norm-eps cfg)))

  ;; LM head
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
       (mx-matmul normed (mx-transpose embed-w))]
    ) ;; logits
  )

  (define softcap (gemma4-config-final-logit-softcapping cfg))
  (cond
    [softcap
     (define sc (mx-astype (mx-from-float softcap) 'bfloat16))
     (mx* (mx-tanh (mx/ logits sc)) sc)]
    [else logits]
  ) ;; softcapped logits
)

;; ============================================================
;; Load model
;; ============================================================

;; Load model weights with optional prefix filter.
;; #:mode 'text  — load only language_model.* weights (skip vision, save ~1-2 GB)
;; #:mode 'full  — load everything (needed for multimodal inference)
(define (load-gemma4-model model-dir #:mode [mode 'text])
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
  (printf "  load mode: ~a\n" mode)

  ;; Prefix filter for text-only mode
  (define (keep-weight? key)
    (case mode
      [(text) (string-prefix? key "language_model.")]
      [else #t]))

  ;; OPT 3: Build pre-computed weight key cache
  (set! *layer-keys* (build-layer-keys (gemma4-config-num-hidden-layers cfg)))
  (printf "  Pre-computed ~a layer key sets\n" (vector-length *layer-keys*))

  ;; Load safetensors shards (with optional prefix filter)
  (define weights (make-hash))
  (define skipped 0)
  (define index-path (build-path model-dir "model.safetensors.index.json"))

  (cond
    [(file-exists? index-path)
     (define index (call-with-input-file index-path read-json))
     (define weight-map (hash-ref index 'weight_map))
     (define shard-files (remove-duplicates (hash-values weight-map)))
     (for ([shard (in-list (sort shard-files string<?))])
       (define path (path->string (build-path model-dir shard)))
       (printf "  Loading ~a...\n" shard)
       (flush-output)
       (define shard-weights (mx-load-safetensors path))
       (for ([(k v) (in-hash shard-weights)])
         (if (keep-weight? k)
             (hash-set! weights k v)
             (set! skipped (add1 skipped)))))]
    [else
     (define path (path->string (build-path model-dir "model.safetensors")))
     (printf "  Loading ~a...\n" path)
     (define all-weights (mx-load-safetensors path))
     (for ([(k v) (in-hash all-weights)])
       (if (keep-weight? k)
           (hash-set! weights k v)
           (set! skipped (add1 skipped))))])

  (printf "  Loaded ~a weight tensors" (hash-count weights))
  (when (> skipped 0) (printf " (skipped ~a non-~a)" skipped mode))
  (printf "\n")

  ;; Early validation: check for essential weight keys
  (define essential-keys
    '("language_model.model.embed_tokens.weight"
      "language_model.model.norm.weight"))
  (define missing-keys
    (for/list ([k (in-list essential-keys)]
               #:when (not (hash-has-key? weights k)))
      k
    ) ;; for/list
  ) ;; missing-keys
  (unless (null? missing-keys)
    (fprintf (current-error-port)
             "[WARN] Missing essential weight keys: ~a\n"
             (string-join missing-keys ", "))
    (fprintf (current-error-port)
             "  Model may be incomplete or for a different architecture.\n")
  ) ;; unless

  ;; Spot-check: at least layer 0 attention weights should exist
  (define layer0-probe "language_model.model.layers.0.self_attn.q_proj.weight")
  (unless (hash-has-key? weights layer0-probe)
    (fprintf (current-error-port)
             "[WARN] Layer 0 attention weights not found (~a)\n"
             layer0-probe)
    (fprintf (current-error-port)
             "  Expected ~a layer weight sets but none detected.\n"
             (gemma4-config-num-hidden-layers cfg))
  ) ;; unless

  (mx-memory-info)
  (printf "Model loaded.\n")

  (values cfg weights))

;; ============================================================
;; Generate one token (greedy)
;; ============================================================

(define (gemma4-generate-step weights cfg token-ids kv-caches
                              #:vision-embeds [vision-embeds #f]
                              #:image-token-id [image-token-id 258880]
                              #:temperature [temperature 0.0])
  ;; Manual memory management: open an arena around the forward pass.
  ;; All MLX arrays allocated during the forward are recorded in the
  ;; arena; pinned arrays (weights, live KV cache buffers) are exempt.
  ;; After mx-eval! materializes the graph, arena-sweep! frees every
  ;; non-pinned intermediate in one pass — no GC dependency.
  (arena-begin!)
  (define logits (gemma4-forward weights cfg token-ids kv-caches
                                 #:vision-embeds vision-embeds
                                 #:image-token-id image-token-id))
  (define last-logits (mx-slice logits
                                (list 0 (sub1 (length token-ids)) 0)
                                (list 1 (length token-ids)
                                      (gemma4-config-vocab-size cfg))))
  (define squeezed (mx-reshape last-logits
                                (list (gemma4-config-vocab-size cfg))))
  (define token-id
    (cond
      [(> temperature 0.0)
       ;; Temperature sampling: scale logits then sample from categorical
       (define scaled (mx* squeezed (mx-from-float (/ 1.0 temperature))))
       (mx-random-categorical scaled #:axis 0)]
      [else
       ;; Greedy: argmax
       (mx-argmax squeezed #:axis 0)]
    ) ;; token-id
  )
  ;; Eval token-id AND all KV cache arrays.  mx-eval! evaluates the
  ;; entire pending graph, so KV caches *should* already be materialized
  ;; as dependencies of token-id.  But explicitly including them guards
  ;; against corner cases where MLX's lazy evaluator might defer their
  ;; materialization, which would leave them as dangling lazy refs after
  ;; arena-sweep! frees their inputs.
  (define kv-eval-list
    (for*/list ([cache (in-vector kv-caches)]
                #:when (kv-cache-keys cache)
                [arr (in-list (list (kv-cache-keys cache)
                                   (kv-cache-values cache)))])
      arr))
  (apply mx-eval! token-id kv-eval-list)
  ;; Pin the token-id so arena-sweep! doesn't free it before mx-item-int
  (mx-pin! token-id)
  (arena-sweep!)
  (define result (mx-item-int token-id))
  (mx-unpin! token-id)
  (mx-free! token-id)
  result)

;; ============================================================
;; OPT 6: Compiled decode step (mx.compile)
;; ============================================================
;; Fuses ~1900 FFI calls per token into 1 compiled GPU submission.
;; Decode-only (seq_len=1). Prefill uses the existing uncompiled path.
;;
;; Input layout:  [token_id(int32,[1]), offset(int32,[]), k0, v0, ..., k59, v59]
;; Output layout: [next_token(int32,[]), k0', v0', ..., k59', v59']
;;
;; Limitations:
;; - Sliding window mask not enforced inside compiled step (correct for
;;   generations shorter than sliding_window, which is typical)
;; - Uses "causal" mask-mode for all layers during decode

;; Strong references to prevent GC of callback and compiled closure
(define *decode-callback-ref* #f)
(define *compiled-decode* #f)

;; Functional attention for decode (no cache mutation, uses rope-dynamic)
(define (attention-decode-compiled weights lk x cached-k cached-v offset-arr cfg layer-idx)
  (define layer-type (vector-ref (gemma4-config-layer-types cfg) layer-idx))
  (define is-sliding (string=? layer-type "sliding_attention"))
  (define eps (gemma4-config-rms-norm-eps cfg))

  (define head-dim (if is-sliding
                       (gemma4-config-head-dim cfg)
                       (gemma4-config-global-head-dim cfg)))
  (define n-heads (gemma4-config-num-attention-heads cfg))
  (define n-kv-heads (if (and (not is-sliding) (gemma4-config-k-eq-v cfg))
                         (gemma4-config-num-global-kv-heads cfg)
                         (gemma4-config-num-kv-heads cfg)))
  (define raw-rope-theta (if is-sliding
                              (gemma4-config-rope-theta-sliding cfg)
                              (gemma4-config-rope-theta-full cfg)))
  (define partial-factor (if is-sliding 1.0 (gemma4-config-partial-rotary-factor cfg)))
  (define rope-dims (inexact->exact (floor (* head-dim partial-factor))))
  (define rope-theta (expt raw-rope-theta partial-factor))  ;; proportional RoPE fix
  (define use-k-eq-v (and (gemma4-config-k-eq-v cfg) (not is-sliding)))

  ;; Q, K, V projections
  (define queries (mx-reshape
                   (qlinear weights (layer-keys-attn-q-proj-w lk) (layer-keys-attn-q-proj-s lk)
                            (layer-keys-attn-q-proj-b lk) x cfg)
                   (list 1 1 n-heads head-dim)))
  (define keys-reshaped (mx-reshape
                         (qlinear weights (layer-keys-attn-k-proj-w lk) (layer-keys-attn-k-proj-s lk)
                                  (layer-keys-attn-k-proj-b lk) x cfg)
                         (list 1 1 n-kv-heads head-dim)))
  (define values-raw
    (cond
      [use-k-eq-v keys-reshaped]
      [else
       (define v-proj (qlinear weights (layer-keys-attn-v-proj-w lk) (layer-keys-attn-v-proj-s lk)
                                (layer-keys-attn-v-proj-b lk) x cfg))
       (mx-reshape v-proj (list 1 1 n-kv-heads head-dim))]
    ) ;; values-raw
  )

  ;; Norms — Q and K use learned-weight RMSNorm; V uses scale-free RMSNorm
  (define q-normed (rms-norm weights (layer-keys-attn-q-norm lk) queries eps))
  (define k-normed (rms-norm weights (layer-keys-attn-k-norm lk) keys-reshaped eps))
  (define v-normed (rms-norm-no-scale values-raw eps))

  ;; Transpose to [B, heads, L, head_dim]
  (define q-t (mx-transpose q-normed '(0 2 1 3)))
  (define k-t (mx-transpose k-normed '(0 2 1 3)))
  (define v-t (mx-transpose v-normed '(0 2 1 3)))

  ;; RoPE with dynamic offset (array-based, not baked in during trace)
  (define q-roped (mx-rope-dynamic q-t rope-dims #:base rope-theta #:offset offset-arr))
  (define k-roped (mx-rope-dynamic k-t rope-dims #:base rope-theta #:offset offset-arr))

  ;; Concatenate with cached KV
  (define new-k (mx-concatenate (list cached-k k-roped) 2))
  (define new-v (mx-concatenate (list cached-v v-t) 2))

  ;; SDPA — "causal" mode: query at last position attends to all keys
  (define attn-scale 1.0)  ;; Gemma4 uses scaling=1.0 (no 1/sqrt(d))
  (define attn-out (mx-sdpa q-roped new-k new-v attn-scale #:mask-mode "causal"))

  ;; Reshape back and output projection
  (define attn-flat (mx-reshape (mx-transpose attn-out '(0 2 1 3))
                                (list 1 1 (* n-heads head-dim))))
  (define out (qlinear weights (layer-keys-attn-o-proj-w lk) (layer-keys-attn-o-proj-s lk)
                       (layer-keys-attn-o-proj-b lk) attn-flat cfg))
  (values out new-k new-v))

;; Functional decoder layer for compiled decode
(define (decoder-layer-decode-compiled weights lk h cached-k cached-v offset-arr cfg layer-idx)
  (define eps (gemma4-config-rms-norm-eps cfg))
  ;; Attention
  (define residual h)
  (define-values (attn-out new-k new-v)
    (attention-decode-compiled weights lk
                               (rms-norm weights (layer-keys-input-layernorm lk) h eps)
                               cached-k cached-v offset-arr cfg layer-idx))
  (define h3 (mx+ residual (rms-norm weights (layer-keys-post-attention-layernorm lk) attn-out eps)))
  ;; MLP
  (define residual2 h3)
  (define mlp-out (mlp-forward weights lk
                               (rms-norm weights (layer-keys-pre-feedforward-layernorm lk) h3 eps)
                               cfg))
  (define h6 (mx+ residual2 (rms-norm weights (layer-keys-post-feedforward-layernorm lk) mlp-out eps)))
  ;; Layer scalar
  (define scalar-key (layer-keys-layer-scalar lk))
  (define h-final
    (cond
      [(has-weight? weights scalar-key)
       (mx* h6 (get-weight weights scalar-key))]
      [else h6]
    ) ;; h-final
  )
  (values h-final new-k new-v)
) ;; decoder-layer-decode-compiled

;; Create and compile the decode closure
(define (make-compiled-decode-step weights cfg)
  (define num-layers (gemma4-config-num-hidden-layers cfg))
  (define hidden-size (gemma4-config-hidden-size cfg))
  (define vocab-size (gemma4-config-vocab-size cfg))
  (define eps (gemma4-config-rms-norm-eps cfg))
  ;; OPT 13: bf16 scalars — keeps activations in bf16 throughout
  (define embed-scale-arr (mx-astype (mx-from-float (gemma4-config-embed-scale cfg)) 'bfloat16))
  (define softcap (gemma4-config-final-logit-softcapping cfg))
  (define softcap-arr (and softcap (mx-astype (mx-from-float softcap) 'bfloat16)))
  (define lks *layer-keys*)

  ;; Pre-resolve embedding
  (define embed-prefix "language_model.model.embed_tokens")
  (define embed-w (get-weight weights (string-append embed-prefix ".weight")))
  (define embed-dtype (mx-dtype embed-w))
  (define embed-is-quantized (eq? embed-dtype 'uint32))
  (define embed-s (and embed-is-quantized
                       (get-weight weights (string-append embed-prefix ".scales"))))
  (define embed-b (and embed-is-quantized
                       (get-weight weights (string-append embed-prefix ".biases"))))
  ;; OPT 16: Gather-then-dequantize for compiled decode embedding.
  ;; Previously pre-dequantized the full 262k×5376 table (~2.7 GB bf16) and
  ;; captured it as a compiled-graph constant. Now gather 1 row from quantized
  ;; (w, s, b) per token — saves ~2.7 GB since quantized weights are already
  ;; held in the weights hash and the LM head uses them directly.
  (define group-size (gemma4-config-group-size cfg))
  (define quant-bits (gemma4-config-bits cfg))

  ;; The closure callback — runs during trace, recorded by mx.compile
  (define (decode-callback output-ptr input-vec)
    (define token-id-arr (mx-vector-array-get input-vec 0))
    (define offset-arr (mx-vector-array-get input-vec 1))

    ;; Embedding — gather 1 row from quantized table, dequantize
    (define raw-embed
      (cond
        [embed-is-quantized
         (define row-w (mx-take embed-w token-id-arr 0))
         (define row-s (mx-take embed-s token-id-arr 0))
         (define row-b (mx-take embed-b token-id-arr 0))
         (mx-dequantize row-w row-s row-b
                        #:group-size group-size
                        #:bits quant-bits)]
        [else (mx-take embed-w token-id-arr 0)]
      ) ;; raw-embed
    )
    (define h (mx* (mx-reshape raw-embed (list 1 1 hidden-size))
                   embed-scale-arr))

    ;; All layers
    (define-values (final-h all-kvs)
      (for/fold ([h h] [kvs '()])
                ([i (in-range num-layers)])
        (define lk (vector-ref lks i))
        (define ki (mx-vector-array-get input-vec (+ 2 (* 2 i))))
        (define vi (mx-vector-array-get input-vec (+ 3 (* 2 i))))
        (define-values (h-out new-k new-v)
          (decoder-layer-decode-compiled weights lk h ki vi offset-arr cfg i))
        (values h-out (cons (cons new-k new-v) kvs))))

    ;; Final norm + LM head
    (define normed (rms-norm weights "language_model.model.norm.weight" final-h eps))
    (define logits
      (cond
        [embed-is-quantized
         (mx-quantized-matmul normed embed-w embed-s embed-b
                              #:transpose #t
                              #:group-size (gemma4-config-group-size cfg)
                              #:bits (gemma4-config-bits cfg)
                              #:mode (gemma4-config-quant-mode cfg))]
        [else (mx-matmul normed (mx-transpose embed-w))]
      ) ;; logits
    )
    (define capped
      (cond
        [softcap-arr (mx* (mx-tanh (mx/ logits softcap-arr)) softcap-arr)]
        [else logits]
      ) ;; capped
    )

    ;; Argmax
    (define next-token (mx-argmax (mx-reshape capped (list vocab-size)) #:axis 0))

    ;; Pack output: [next_token, k0', v0', ..., k59', v59']
    (define out-vec (mlx_vector_array_new))
    (mlx_vector_array_append_value out-vec next-token)
    (for ([kv (in-list (reverse all-kvs))])
      (mlx_vector_array_append_value out-vec (car kv))
      (mlx_vector_array_append_value out-vec (cdr kv)))
    (ptr-set! output-ptr _pointer out-vec)
    0)

  ;; Keep callback alive (prevent GC of ffi-callback)
  (set! *decode-callback-ref* decode-callback)

  ;; Create closure and compile with shapeless=true
  (define closure (mlx_closure_new_func decode-callback))
  (define compiled (mx-compile closure #:shapeless #t))
  (set! *compiled-decode* compiled)
  (printf "Compiled decode step ready (shapeless=true).\n")
  compiled)

;; Generate one token using compiled decode
(define compiled-gc-counter 0)

;; OPT 9: Pre-computed sliding window info (avoids per-layer string=? during decode)
(define *sliding-layer-indices* #f)  ; vector of layer indices with sliding attention
(define *sliding-window-size* #f)

(define (gemma4-generate-step-compiled weights cfg token-ids kv-caches)
  (unless *compiled-decode*
    (error 'gemma4-generate-step-compiled "call make-compiled-decode-step first"))
  (unless (kv-cache-keys (vector-ref kv-caches 0))
    (error 'gemma4-generate-step-compiled "KV cache empty — run prefill first"))

  ;; OPT 9: Initialize sliding layer info on first call
  (unless *sliding-layer-indices*
    (set! *sliding-window-size* (gemma4-config-sliding-window cfg))
    (set! *sliding-layer-indices*
      (for/list ([i (in-range (gemma4-config-num-hidden-layers cfg))]
                 #:when (string=? (vector-ref (gemma4-config-layer-types cfg) i) "sliding_attention"))
        i)))

  ;; Periodic full GC to free old KV cache arrays + compiled intermediates.
  ;; Each decode step produces ~120 new MLX arrays (60 layers × K+V) that
  ;; replace the previous references. Without full GC these accumulate
  ;; (~300 MB/step) because minor GC doesn't reach promoted objects.
  ;; Full GC costs ~5 ms; at every-20 that's ~0.5% of decode time.
  (set! compiled-gc-counter (add1 compiled-gc-counter))
  (when (= (modulo compiled-gc-counter 20) 0)
    (collect-garbage))

  (define num-layers (gemma4-config-num-hidden-layers cfg))

  ;; Offset for RoPE = total tokens seen (position), not buffer write pos
  (define offset (kv-cache-position (vector-ref kv-caches 0)))
  (define offset-arr (mx-from-int offset))
  (define new-offset-buf (+ (kv-cache-offset (vector-ref kv-caches 0)) 1))

  ;; Pack input: [token_id, offset, k0, v0, ..., k59, v59]
  (define token-arr (mx-array token-ids (list (length token-ids)) #:dtype 'int32))
  (define input-vec (mlx_vector_array_new))
  (mlx_vector_array_append_value input-vec token-arr)
  (mlx_vector_array_append_value input-vec offset-arr)
  (for ([i (in-range num-layers)])
    (define cache (vector-ref kv-caches i))
    ;; KV buffers are exact-sized (trimmed after prefill, exact from compiled decode)
    (mlx_vector_array_append_value input-vec (kv-cache-keys cache))
    (mlx_vector_array_append_value input-vec (kv-cache-values cache)))

  ;; Call compiled closure
  (define result-vec (mx-closure-apply *compiled-decode* input-vec))

  ;; Unpack output — OPT 9: skip mx-shape, use known new-offset
  (define new-position (+ offset 1))
  (define next-token-arr (mx-vector-array-get result-vec 0))
  (for ([i (in-range num-layers)])
    (define cache (vector-ref kv-caches i))
    (set-kv-cache-keys! cache (mx-vector-array-get result-vec (+ 1 (* 2 i))))
    (set-kv-cache-values! cache (mx-vector-array-get result-vec (+ 2 (* 2 i))))
    (set-kv-cache-offset! cache new-offset-buf)
    (set-kv-cache-position! cache new-position))

  ;; Sliding window trimming (only when buffer offset exceeds window size)
  (when (and *sliding-window-size* (> new-offset-buf *sliding-window-size*))
    (define start (- new-offset-buf *sliding-window-size*))
    (for ([i (in-list *sliding-layer-indices*)])
      (define cache (vector-ref kv-caches i))
      (define k (kv-cache-keys cache))
      (define k-shape (mx-shape k))
      (define B (list-ref k-shape 0))
      (define nh (list-ref k-shape 1))
      (define hd (list-ref k-shape 3))
      (set-kv-cache-keys! cache
        (mx-slice k (list 0 0 start 0) (list B nh new-offset-buf hd)))
      (set-kv-cache-values! cache
        (mx-slice (kv-cache-values cache) (list 0 0 start 0) (list B nh new-offset-buf hd)))
      (set-kv-cache-offset! cache *sliding-window-size*)))

  ;; Clean up vectors
  (mlx_vector_array_free input-vec)
  (mlx_vector_array_free result-vec)

  ;; OPT 7: Async eval — submit GPU work, mx-item-int blocks only when needed
  (mx-async-eval! next-token-arr)
  (mx-item-int next-token-arr))

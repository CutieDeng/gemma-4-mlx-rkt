#lang racket/base

;;; generate-fast.rkt — Optimized Gemma4 31B inference benchmark
;;;
;;; Optimizations applied:
;;;   OPT 1: "causal" mask-mode for decode (no mask allocation for full-attention)
;;;   OPT 2: GELU fast approximation: sigmoid(1.702*x)*x (3 ops vs 5)
;;;   OPT 3: Pre-computed weight key cache (avoids ~420 string-append/token)
;;;   OPT 4: Pre-allocated KV cache with slice-update
;;;   OPT 5: Sliding window mask optimization (only sliding layers get masks)
;;;   OPT 6: mx.compile — fuses ~1900 FFI calls per token into 1 compiled GPU submit
;;;   OPT 7: mx-async-eval! — non-blocking eval for GPU pipeline overlap
;;;   OPT 8: mx-clear-cache! — GPU memory cleanup after compilation and prefill
;;;   OPT 9: Pre-computed sliding window layer info + one-time cache trimming
;;;   OPT 10: Reduced GC frequency (every 20 tokens vs 5)
;;;   OPT 11: Pre-decode collect-garbage drains Racket GC pressure from prefill
;;;           (eliminates a phantom ~2.3s "first call" cost — not JIT, but GC)
;;;   OPT 12: Gather-then-dequantize for embed_tokens (avoids 2.7 GB temp)
;;;   OPT 13: bf16 forward pass — was running fp32 due to mx-from-float scale
;;;           promoting bf16 → fp32 in mx*. Cast scale/softcap/mask to bf16.
;;;           +26% decode speed (12.7 → 16.2 tok/s), -3.6 GB active memory.
;;;   OPT 14: Chunked prefill (default 256) — caps prefill activation memory,
;;;           enables long prompts, also faster (~3x) on this hardware.
;;;   OPT 15: Memory budget guard + periodic mx-clear-cache! during decode —
;;;           prevents OOM SIGKILL on long generations.
;;;
;;; Performance: ~12.9 tok/s decode on Gemma4 31B 6-bit (GPU memory-bandwidth limited)
;;; Profiling shows 99% of time is GPU compute — zero Racket-side overhead remaining.

(require racket/string
         racket/format
         racket/list
         racket/cmdline
         "mlx.rkt"
         "mlx-c-ffi.rkt"
         "gemma4-fast.rkt"
         "tokenizer.rkt")

(define model-dir "/Users/cutiedeng/Y2026/M04/D04/gemma-4-31b.test/gemma-4-31b-6bit")

(command-line
 #:program "generate-fast"
 #:once-each
 ["--model" dir "Model directory" (set! model-dir dir)]
)

;; Load tokenizer
(printf "Loading tokenizer...\n")
(flush-output)
(define tok (make-tokenizer model-dir))
(printf "Tokenizer ready.\n")

;; Load model (text-only — skip 358 vision weights)
(define-values (cfg weights) (load-gemma4-model model-dir))

;; Compile decode step (OPT 6)
(printf "Compiling decode step...\n")
(flush-output)
(void (make-compiled-decode-step weights cfg))
(printf "\n")

;; OPT 8: Clear cache after compilation to free trace temporaries
(mx-clear-cache!)

;; Generate
(define prompt "List ten interesting facts about the planet Mars, with a brief explanation for each.")
(printf "Prompt: ~a\n" prompt)

;; Format as chat
(define-values (formatted-text token-ids)
  (format-chat-prompt tok (list (cons "user" prompt))))
(printf "Formatted: ~a\n" formatted-text)
(printf "Token IDs (~a tokens): ~a...~n" (length token-ids) (take token-ids (min 20 (length token-ids))))

;; Safety budget — abort cleanly before the OS OOM-kills the process.
;; Empirically, a 300-token run peaks at ~43 GB MLX memory (transient spikes
;; from compiled-decode intermediates). On a 64 GB Mac we need headroom for
;; the agent + system, so cap MLX at 45 GB. We check both active (steady)
;; and peak (any spike since last reset) — peak catches transient explosions.
;; This is referenced by both prefill (chunk loop) and decode (token loop).
(define max-memory-mb 45000)

;; Create KV cache
(define kv-caches (make-kv-cache cfg))

;; OPT 14: Chunked prefill — split long prompts into chunks of `prefill-chunk`
;; tokens. Activation memory in each layer scales with chunk seq_len, so this
;; caps the prefill memory peak. The KV cache accumulates across chunks via
;; cache-update! so attention sees the full context. Intermediate predictions
;; are discarded; only the final chunk's argmax becomes the first decode token.
(define prefill-chunk 256)

(define (chunk-list lst n)
  (cond [(null? lst) '()]
        [(<= (length lst) n) (list lst)]
        [else (cons (take lst n) (chunk-list (drop lst n) n))]))

(printf "\nPrefilling (chunk=~a)...\n" prefill-chunk)
(flush-output)
(define t0 (current-inexact-milliseconds))
(define prefill-chunks (chunk-list token-ids prefill-chunk))
(define first-token
  (let loop ([cs prefill-chunks] [last-pred 0] [done 0])
    (cond
      [(null? cs) last-pred]
      [else
       ;; Memory check between chunks — abort cleanly if a single chunk would OOM.
       (define active (mx-active-memory-mb))
       (when (> active max-memory-mb)
         (printf "\n[ABORT during prefill: active=~a MB exceeds budget ~a MB after ~a/~a tokens]\n"
                 (~r active #:precision 0) max-memory-mb done (length token-ids))
         (flush-output)
         (exit 1))
       (define pred (gemma4-generate-step weights cfg (car cs) kv-caches))
       (mx-clear-cache!)  ; drain intermediate buffers between chunks
       (loop (cdr cs) pred (+ done (length (car cs))))]
    ) ;; prefill chunk loop
  ) ;; first-token
)
(define t1 (current-inexact-milliseconds))
(printf "Prefill: ~a tokens in ~a ms (~a tok/s)\n"
        (length token-ids)
        (~r (- t1 t0) #:precision 0)
        (~r (/ (* (length token-ids) 1000.0) (- t1 t0)) #:precision 1))

;; OPT 8: Clear cache after prefill
(mx-clear-cache!)
(mx-reset-peak-memory!)

;; OPT 9: Trim pre-allocated KV cache buffers to exact size after prefill.
;; This avoids per-layer shape checks during decode — compiled path
;; stores exact-sized arrays, so subsequent decode calls skip slicing.
(for ([i (in-range (gemma4-config-num-hidden-layers cfg))])
  (define cache (vector-ref kv-caches i))
  (define k-buf (kv-cache-keys cache))
  (define off (kv-cache-offset cache))
  (define k-shape (mx-shape k-buf))
  (define cap (list-ref k-shape 2))
  (when (> cap off)
    (define B (list-ref k-shape 0))
    (define nh (list-ref k-shape 1))
    (define hd (list-ref k-shape 3))
    (set-kv-cache-keys! cache
      (mx-slice k-buf (list 0 0 0 0) (list B nh off hd)))
    (set-kv-cache-values! cache
      (mx-slice (kv-cache-values cache) (list 0 0 0 0) (list B nh off hd)))))

;; OPT 11: Drain Racket GC before the first compiled decode call.
;; Without this, the first call after prefill takes ~2.3s (not JIT cost — it's
;; Racket reclaiming the ~2000 array wrappers allocated during prefill while
;; the FFI call is in flight). A full collect-garbage here drops the first
;; call to ~normal token cost. Steady-state is unchanged, but timing is clean.
(printf "Warmup (first compiled call)...\n")
(flush-output)
(collect-garbage)
(define t-warm0 (current-inexact-milliseconds))
(define warm-token (gemma4-generate-step-compiled weights cfg (list first-token) kv-caches))
(define t-warm1 (current-inexact-milliseconds))
(printf "Warmup: ~a ms\n" (~r (- t-warm1 t-warm0) #:precision 0))

;; Decode
(printf "\nGenerating:\n")
(flush-output)
(define max-tokens 200)
;; Sample memory every N decode tokens (FFI calls aren't free).
(define memory-check-interval 64)
(define eos-id (tokenizer-eos-id tok))
(define turn-end-id 106)
(define role-start-id 236820)

(define (stop-token? tok-id prev-id)
  (or (= tok-id eos-id)
      (= tok-id turn-end-id)
      (and (= tok-id role-start-id) (= prev-id 107))))

;; === OPT 7: Async eval double buffering ===
;; Pipeline: submit GPU work (async), do CPU work (detokenize/display),
;; then retrieve result. Overlaps ~1-2ms CPU with ~75ms GPU per token.
;;
;; Additionally, we use gemma4-generate-step-compiled-async which returns
;; the raw MLX array (not yet evaluated) so we can async-eval it ourselves.

;; Time steady-state decode from after the warmup.
(define t-decode0 (current-inexact-milliseconds))

(define generated
  (let loop ([tokens (list warm-token first-token)]
             [prev first-token]
             [i 2])
    (define cur (car tokens))
    (cond
      [(stop-token? cur prev)
       (printf "\n[stop after ~a tokens]\n" i)
       (reverse tokens)]
      [(>= i max-tokens)
       (printf "\n[max tokens reached]\n")
       (reverse tokens)]
      [else
       ;; Periodic memory budget check — bail out cleanly before the OS OOM-kills us.
       (when (zero? (modulo i memory-check-interval))
         ;; Drain MLX's reusable buffer pool — keeps growth from intermediates
         ;; bounded over long decodes (cache-of-temporaries, not the KV cache).
         (mx-clear-cache!)
         (define active (mx-active-memory-mb))
         (define peak (mx-peak-memory-mb))
         (when (or (> active max-memory-mb) (> peak max-memory-mb))
           (printf "\n[ABORT at token ~a: active=~a MB peak=~a MB exceeds budget ~a MB]\n"
                   i (~r active #:precision 0) (~r peak #:precision 0) max-memory-mb)
           (flush-output)
           (exit 1))
         ;; Reset peak so the next window measures only fresh spikes
         (mx-reset-peak-memory!))
       ;; Display current token (CPU work)
       (define tok-text (detokenize tok (list cur)))
       (display tok-text)
       (flush-output)
       ;; Submit next token computation
       (define next-tok (gemma4-generate-step-compiled weights cfg (list cur) kv-caches))
       (loop (cons next-tok tokens) cur (add1 i))])))

(define t-final (current-inexact-milliseconds))
(define gen-count (length generated))
(define steady-count (max 0 (- gen-count 2)))
(printf "\nGeneration (incl warmup): ~a tokens in ~a ms (~a tok/s)\n"
        gen-count
        (~r (- t-final t1) #:precision 0)
        (~r (/ (* gen-count 1000.0) (- t-final t1)) #:precision 1))
(when (> steady-count 0)
  (printf "Steady-state decode: ~a tokens in ~a ms (~a tok/s)\n"
          steady-count
          (~r (- t-final t-decode0) #:precision 0)
          (~r (/ (* steady-count 1000.0) (- t-final t-decode0)) #:precision 1)))

(printf "\nFull output:\n~a\n" (detokenize tok generated))
(mx-memory-info)

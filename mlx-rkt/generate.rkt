#lang racket/base

;;; generate.rkt — Interactive text generation with Gemma 4

(require racket/string
         racket/format
         racket/list
         "mlx.rkt"
         "mlx-c-ffi.rkt"
         "gemma4.rkt"
         "tokenizer.rkt")

(define model-dir "/Users/cutiedeng/Y2026/M04/D04/gemma-4-31b.test/gemma-4-31b-6bit")

;; Load tokenizer
(printf "Loading tokenizer...\n")
(flush-output)
(define tok (make-tokenizer model-dir))
(printf "Tokenizer ready.\n")

;; Load model
(define-values (cfg weights) (load-gemma4-model model-dir))
(printf "Model loaded.\n\n")

;; Generate
(define prompt "Hello, who are you?")
(printf "Prompt: ~a\n" prompt)

;; Format as chat
(define-values (formatted-text token-ids)
  (format-chat-prompt tok (list (cons "user" prompt))))
(printf "Formatted: ~a\n" formatted-text)
(printf "Token IDs (~a tokens): ~a...\n" (length token-ids) (take token-ids (min 20 (length token-ids))))

;; Create KV cache
(define kv-caches (make-kv-cache cfg))

;; Prefill
(printf "\nPrefilling...\n")
(flush-output)
(define t0 (current-inexact-milliseconds))
(define first-token (gemma4-generate-step weights cfg token-ids kv-caches))
(define t1 (current-inexact-milliseconds))
(printf "Prefill: ~a tokens in ~a ms (~a tok/s)\n"
        (length token-ids)
        (~r (- t1 t0) #:precision 0)
        (~r (/ (* (length token-ids) 1000.0) (- t1 t0)) #:precision 1))

;; Decode
(printf "\nGenerating:\n")
(flush-output)
(define max-tokens 200)
(define eos-id (tokenizer-eos-id tok))
(define turn-end-id 106)    ; <turn|>
(define role-start-id 236820)  ; '<' — first token of <|role>

(define (stop-token? tok-id prev-id)
  (or (= tok-id eos-id)
      (= tok-id turn-end-id)
      (and (= tok-id role-start-id) (= prev-id 107))))

(define generated
  (let loop ([tokens (list first-token)]
             [prev 0]
             [i 1])
    (define cur (car tokens))
    (cond
      [(stop-token? cur prev)
       (printf "\n[stop after ~a tokens]\n" i)
       (reverse tokens)]
      [(>= i max-tokens)
       (printf "\n[max tokens reached]\n")
       (reverse tokens)]
      [else
       (define tok-text (detokenize tok (list cur)))
       (display tok-text)
       (flush-output)
       (define next-tok (gemma4-generate-step weights cfg (list cur) kv-caches))
       (loop (cons next-tok tokens) cur (add1 i))])))

(define t-final (current-inexact-milliseconds))
(define gen-count (length generated))
(printf "\nGeneration: ~a tokens in ~a ms (~a tok/s)\n"
        gen-count
        (~r (- t-final t1) #:precision 0)
        (~r (/ (* gen-count 1000.0) (- t-final t1)) #:precision 1))

(printf "\nFull output:\n~a\n" (detokenize tok generated))
(mx-memory-info)

#lang racket/base

;;; generate-vision.rkt — End-to-end multimodal (vision+text) inference test
;;;
;;; Pipeline: load image → preprocess → vision encoder → project → embed into
;;;           text sequence → prefill → decode

(require racket/string
         racket/format
         racket/list
         racket/class
         racket/draw
         racket/cmdline
         "mlx.rkt"
         "mlx-c-ffi.rkt"
         "gemma4-fast.rkt"
         "gemma4-vision.rkt"
         "tokenizer.rkt")

(define model-dir "/Users/cutiedeng/Y2026/M04/D04/gemma-4-31b.test/gemma-4-31b-6bit")

;; Parse command line
(define image-path
  (command-line
   #:program "generate-vision"
   #:once-each
   ["--model" dir "Model directory" (set! model-dir dir)]
   #:args ([path #f])
   path))

;; If no image provided, create a simple test image with racket/draw
(define actual-image-path
  (or image-path
      (let ()
        (printf "No image provided — generating test image...\n")
        (define bmp (make-bitmap 256 256))
        (define dc (send bmp make-dc))
        ;; Draw a red circle on blue background
        (send dc set-brush "blue" 'solid)
        (send dc draw-rectangle 0 0 256 256)
        (send dc set-brush "red" 'solid)
        (send dc draw-ellipse 48 48 160 160)
        ;; Add text
        (send dc set-font (make-font #:size 20 #:weight 'bold))
        (send dc set-text-foreground "white")
        (send dc draw-text "TEST" 100 115)
        (define path "/tmp/gemma4-test-image.png")
        (send bmp save-file path 'png)
        (printf "  Created test image: ~a\n" path)
        path)))

;; ============================================================
;; Load tokenizer
;; ============================================================
(printf "Loading tokenizer...\n")
(flush-output)
(define tok (make-tokenizer model-dir))
(printf "Tokenizer ready.\n")

;; ============================================================
;; Load model (full mode — includes vision weights)
;; ============================================================
(define-values (cfg weights) (load-gemma4-model model-dir #:mode 'full))

;; Parse vision config
(define vcfg
  (let ()
    (define js (call-with-input-file (build-path model-dir "config.json")
                 (dynamic-require 'json 'read-json)))
    (parse-vision-config js)))

(printf "Vision config: ~a layers, hidden=~a, patch=~a, pool=~a\n"
        (vision-config-num-hidden-layers vcfg)
        (vision-config-hidden-size vcfg)
        (vision-config-patch-size vcfg)
        (vision-config-pooling-kernel-size vcfg))

;; ============================================================
;; Vision: preprocess image → encode → project
;; ============================================================
(printf "\nProcessing image: ~a\n" actual-image-path)
(flush-output)

(define t-vis0 (current-inexact-milliseconds))

;; Preprocess image → [1, 3, H, W] bf16
(define pixels (load-and-preprocess-image actual-image-path vcfg))
(printf "  Pixel tensor shape: ~a\n" (mx-shape pixels))

;; Vision encoder forward
(printf "  Running vision encoder (27 layers)...\n")
(flush-output)
(define vision-out (vision-forward weights pixels vcfg))
(mx-eval! vision-out)
(printf "  Vision output shape: ~a\n" (mx-shape vision-out))

;; Project vision features to text space
(printf "  Projecting to text space...\n")
(define vision-projected
  (embed-vision-project weights vision-out
                        #:group-size (gemma4-config-group-size cfg)
                        #:bits (gemma4-config-bits cfg)
                        #:mode (let ([m (gemma4-config-quant-mode cfg)])
                                (if (symbol? m) (symbol->string m) m))))
(mx-eval! vision-projected)
(printf "  Projected shape: ~a → ~a vision tokens\n"
        (mx-shape vision-projected)
        (list-ref (mx-shape vision-projected) 1))

(define t-vis1 (current-inexact-milliseconds))
(printf "  Vision pipeline: ~a ms\n" (~r (- t-vis1 t-vis0) #:precision 0))

;; ============================================================
;; Format multimodal prompt
;; ============================================================
;; Gemma 4 multimodal format: text with <boi><img>×N<eoi> tokens
;; The number of <img> tokens must match the vision output token count.
(define boi-id 255999)
(define image-token-id 258880)
(define eoi-id 258882)
(define num-vision-tokens (list-ref (mx-shape vision-projected) 1))
(printf "\nVision tokens: ~a\n" num-vision-tokens)

;; Build the prompt: "<|role>user\n<boi><img>×N<eoi>\nDescribe this image.<turn|>\n<|role>model\n"
(define user-text "Describe this image in detail.")

;; First tokenize the text parts
(define-values (formatted-text text-token-ids)
  (format-chat-prompt tok (list (cons "user" user-text))))

;; Now we need to insert <boi> + N×<img> + <eoi> before the user text content.
;; The format-chat-prompt gives us: <bos> <|role>user\n CONTENT <turn|>\n <|role>model\n
;; We need to insert image tokens after the "user\n" part.
;;
;; Strategy: tokenize pieces separately, then assemble.
(define role-user-ids (tokenize tok "<|role>user\n" #:add-special #f))
(define content-ids (tokenize tok (string-append user-text "<turn|>\n") #:add-special #f))
(define model-start-ids (tokenize tok "<|role>model\n" #:add-special #f))

(define image-tokens (make-list num-vision-tokens image-token-id))

(define full-token-ids
  (append (list (tokenizer-bos-id tok))
          role-user-ids
          (list boi-id)
          image-tokens
          (list eoi-id)
          content-ids
          model-start-ids))

(printf "Total prompt tokens: ~a (~a text + ~a vision placeholders)\n"
        (length full-token-ids)
        (- (length full-token-ids) num-vision-tokens)
        num-vision-tokens)

;; ============================================================
;; Prefill with vision embeddings
;; ============================================================
(printf "\nPrefilling...\n")
(flush-output)

(define kv-caches (make-kv-cache cfg))

(define t-pf0 (current-inexact-milliseconds))
(define first-token
  (gemma4-generate-step weights cfg full-token-ids kv-caches
                        #:vision-embeds vision-projected
                        #:image-token-id image-token-id))
(define t-pf1 (current-inexact-milliseconds))
(printf "Prefill: ~a tokens in ~a ms (~a tok/s)\n"
        (length full-token-ids)
        (~r (- t-pf1 t-pf0) #:precision 0)
        (~r (/ (* (length full-token-ids) 1000.0) (- t-pf1 t-pf0)) #:precision 1))

;; Clear caches after prefill
(mx-clear-cache!)
(collect-garbage)

;; ============================================================
;; Decode
;; ============================================================
(printf "\nGenerating:\n")
(flush-output)

(define max-tokens 200)
(define eos-id (tokenizer-eos-id tok))
(define turn-end-id 106)
(define role-start-id 236820)

(define (stop-token? tok-id prev-id)
  (or (= tok-id eos-id)
      (= tok-id turn-end-id)
      (and (= tok-id role-start-id) (= prev-id 107))))

(define t-dec0 (current-inexact-milliseconds))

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
       ;; Display current token
       (define tok-text (detokenize tok (list cur)))
       (display tok-text)
       (flush-output)
       ;; Generate next
       (define next-tok (gemma4-generate-step weights cfg (list cur) kv-caches))
       (loop (cons next-tok tokens) cur (add1 i))])))

(define t-dec1 (current-inexact-milliseconds))
(define gen-count (length generated))
(printf "\nDecode: ~a tokens in ~a ms (~a tok/s)\n"
        gen-count
        (~r (- t-dec1 t-dec0) #:precision 0)
        (~r (/ (* gen-count 1000.0) (- t-dec1 t-dec0)) #:precision 1))

(printf "\nFull output:\n~a\n" (detokenize tok generated))
(mx-memory-info)

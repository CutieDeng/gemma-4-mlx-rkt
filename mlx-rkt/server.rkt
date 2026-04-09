#!/usr/bin/env racket
#lang racket/base

;;; server.rkt — OpenAI-compatible API server for Gemma 4
;;;
;;; Endpoints:
;;;   GET  /v1/models
;;;   POST /v1/chat/completions
;;;   POST /v1/completions
;;;   GET  /health
;;;
;;; Supports streaming (SSE) and non-streaming responses.
;;;
;;; Coding convention:
;;;   - Closing ) on its own line with comment for non-trivial forms
;;;   - Avoid deep nesting: extract helpers, use guard clauses

(require racket/string
         racket/list
         racket/format
         racket/match
         racket/cmdline
         json
         net/url
         web-server/http
         web-server/http/response-structs
         web-server/servlet-dispatch
         web-server/web-server
         "mlx.rkt"
         "mlx-c-ffi.rkt"
         "gemma4-fast.rkt"
         "tokenizer.rkt"
) ;; require

;; ============================================================
;; Debug logging
;; ============================================================
;; Writes to /tmp/mlx-rkt-debug.log (overwritten on each server start).
;; Enable with --debug flag.

(define *debug?* #f)
(define *debug-port* #f)

(define (dbg fmt . args)
  (when *debug?*
    (define msg (apply format fmt args))
    (fprintf *debug-port* "[~a] ~a\n"
             (~r (current-inexact-milliseconds) #:precision 0) msg)
    (flush-output *debug-port*)
  ) ;; when
) ;; dbg

;; Always-on warning log to stderr (no --debug needed)
(define (log-warning fmt . args)
  (define msg (apply format fmt args))
  (fprintf (current-error-port) "[WARN ~a] ~a\n"
           (~r (current-inexact-milliseconds) #:precision 0) msg)
  (flush-output (current-error-port))
) ;; log-warning

(define (init-debug!)
  (define path "/tmp/mlx-rkt-debug.log")
  (set! *debug-port* (open-output-file path #:exists 'replace))
  (set! *debug?* #t)
  (printf "Debug logging → ~a\n" path)
) ;; init-debug!

;; ============================================================
;; Global state
;; ============================================================

(define model-id #f) ;; set from model-dir at startup
(define *cfg* #f)
(define *weights* #f)
(define *tok* #f)
(define *model-loaded?* #f)

;; Mutex for sequential inference (single model, no batching)
(define inference-lock (make-semaphore 1))

;; System prompt KV cache — skip redundant prefill for repeated system prompts.
;; Key: system prompt text (string), Value: cloned kv-caches vector + token count.
(define *system-prompt-cache* (make-hash))  ; string -> (cons kv-caches system-token-count)
(define *max-system-caches* 3)

;; KV cache quantization config (set via --kv-quant-bits CLI flag)
(define *kv-quant-bits* #f)   ; #f = disabled, 8 = int8
(define *kv-quant-gs* 64)     ; group size for quantization

;; Memory budget (MB) — abort cleanly before the OS OOM-kills us.
;; Set to 80% of system RAM by default; override with --max-memory.
(define *max-memory-mb* 50000)

;; Request-based cancellation: when a new streaming request arrives,
;; we set the previous cancel-box to #t.  The gen thread checks this
;; each iteration and stops if cancelled.
;; Cherry Studio "cancels" by sending a new request, NOT by closing
;; the TCP connection, so we can't rely on I/O errors.
(define *current-cancel* (box #f))

;; ============================================================
;; JSON / SSE helpers
;; ============================================================

(define (json-response status-code body)
  (define status-msg (if (= status-code 200) #"OK" #"Error"))
  (define cors-headers
    (list (header #"Access-Control-Allow-Origin" #"*")
          (header #"Access-Control-Allow-Methods" #"GET, POST, OPTIONS")
          (header #"Access-Control-Allow-Headers" #"*")))
  (response/full
   status-code status-msg
   (current-seconds)
   #"application/json; charset=utf-8"
   cors-headers
   (list (string->bytes/utf-8 (jsexpr->string body)))
  ) ;; response/full
) ;; json-response

(define (error-response code msg)
  (json-response code
    (hasheq 'error
            (hasheq 'message msg
                    'type "invalid_request_error")))
) ;; error-response

(define (sse-response output-proc)
  (response
   200 #"OK"
   (current-seconds)
   #"text/event-stream; charset=utf-8"
   (list (header #"Cache-Control" #"no-cache")
         (header #"Connection" #"keep-alive")
         (header #"Access-Control-Allow-Origin" #"*")
         (header #"Access-Control-Allow-Headers" #"*"))
   output-proc
  ) ;; response
) ;; sse-response

(define (sse-write out data)
  (define payload
    (string->bytes/utf-8
     (format "data: ~a\n\n" (jsexpr->string data))))
  (write-bytes payload out)
  (flush-output out)
) ;; sse-write

(define (sse-done out)
  (dbg "sse-done: port-closed?=~a" (port-closed? out))
  (write-bytes #"data: [DONE]\n\n" out)
  (flush-output out)
) ;; sse-done

;; SSE comment — ignored by clients but keeps the connection alive
;; and resets the watchdog timer (triggers a write-bytes in the forwarder).
(define (sse-keepalive out)
  (when (and out (not (port-closed? out)))
    (write-bytes #": keepalive\n\n" out)
    (flush-output out))
) ;; sse-keepalive

;; ============================================================
;; Unique ID generation
;; ============================================================

(define id-counter 0)
(define (next-id prefix)
  (set! id-counter (add1 id-counter))
  (format "~a-~a" prefix id-counter)
) ;; next-id

;; ============================================================
;; Response body builders
;; ============================================================

(define (make-chat-response req-id created text finish prompt-tok gen-tok)
  (hasheq
   'id req-id
   'object "chat.completion"
   'created created
   'model model-id
   'choices
   (list (hasheq 'index 0
                  'message (hasheq 'role "assistant" 'content text)
                  'finish_reason finish))
   'usage
   (hasheq 'prompt_tokens prompt-tok
           'completion_tokens gen-tok
           'total_tokens (+ prompt-tok gen-tok))
  ) ;; hasheq — chat response
) ;; make-chat-response

(define (make-completion-response req-id created text finish prompt-tok gen-tok)
  (hasheq
   'id req-id
   'object "text_completion"
   'created created
   'model model-id
   'choices
   (list (hasheq 'index 0
                  'text text
                  'finish_reason finish))
   'usage
   (hasheq 'prompt_tokens prompt-tok
           'completion_tokens gen-tok
           'total_tokens (+ prompt-tok gen-tok))
  ) ;; hasheq — completion response
) ;; make-completion-response

;; ============================================================
;; Chunked prefill — caps activation memory for long prompts
;; ============================================================

(define PREFILL-CHUNK 256)

(define (chunk-list lst n)
  (cond [(null? lst) '()]
        [(<= (length lst) n) (list lst)]
        [else (cons (take lst n) (chunk-list (drop lst n) n))]))

;; Prefill token-ids in chunks of PREFILL-CHUNK tokens.
;; Returns the predicted first token.  KV cache accumulates across chunks.
;; stream-out: if provided, send keepalives between chunks.
(define (chunked-prefill token-ids kv-caches temp
                         #:stream-out [stream-out #f]
                         #:label [label "prefill"])
  (define chunks (chunk-list token-ids PREFILL-CHUNK))
  (define total (length token-ids))
  (let loop ([cs chunks] [last-pred 0] [done 0])
    (cond
      [(null? cs) last-pred]
      [else
       ;; Memory check between chunks
       (when (> done 0)
         (define active (mx-active-memory-mb))
         (when (> active *max-memory-mb*)
           (fprintf (current-error-port)
                    "[ABORT ~a] mem=~a MB > budget ~a MB after ~a/~a tokens\n"
                    label (~r active #:precision 0) *max-memory-mb* done total)
           (error 'chunked-prefill "memory budget exceeded")))
       ;; Send keepalive between chunks to prevent watchdog timeout
       (when (and stream-out (> done 0) (zero? (modulo done (* PREFILL-CHUNK 4))))
         (sse-keepalive stream-out))
       (define pred
         (gemma4-generate-step *weights* *cfg* (car cs) kv-caches
                               #:temperature temp))
       ;; Forward-pass intermediates are freed by arena-sweep! inside
       ;; gemma4-generate-step, but MLX retains the released buffers
       ;; in its internal allocator pool.  Drain the pool between
       ;; chunks so process RSS tracks actual live memory instead of
       ;; the prefill peak.
       (mx-clear-cache!)
       (loop (cdr cs) pred (+ done (length (car cs))))])))

;; ============================================================
;; Generate text (core logic)
;; ============================================================

(define (generate-completion messages max-tokens temperature stream-out
                             #:cancel-box [cancel-box #f]
                             #:prefill-done-box [prefill-done-box #f])
  ;; Ensure temperature is a float (JSON may send integer 1 instead of 1.0)
  (define temp (exact->inexact temperature))
  (dbg "=== generate-completion start === stream-out=~a max-tokens=~a temperature=~a"
       (if stream-out
           (format "port(closed?=~a)" (port-closed? stream-out))
           "#f")
       max-tokens
       temp)

  ;; Split messages into system + non-system
  (define system-msg
    (findf (λ (m) (equal? (hash-ref m 'role "") "system")) messages))
  (define system-text
    (and system-msg (hash-ref system-msg 'content "")))
  (define non-system-msgs
    (filter (λ (m) (not (equal? (hash-ref m 'role "") "system"))) messages))

  ;; Build user-suffix pairs (everything except system prompt)
  (define suffix-pairs
    (for/list ([m (in-list non-system-msgs)])
      (cons (hash-ref m 'role "user")
            (hash-ref m 'content ""))))

  ;; Tokenize user suffix: <|role>user\nCONTENT<turn|>\n...<|role>model\n
  (define suffix-parts
    (for/list ([p (in-list suffix-pairs)])
      (format "<|role>~a\n~a<turn|>\n" (car p) (cdr p))))
  (define suffix-text (string-append (apply string-append suffix-parts) "<|role>model\n"))
  (define suffix-ids (tokenize *tok* suffix-text #:add-special #f))

  ;; Send SSE keepalive before prefill — prevents watchdog from
  ;; killing the connection during long prefills (8K+ tokens).
  (sse-keepalive stream-out)

  (define t0 (current-inexact-milliseconds))
  ;; KV cache is allocated inside the cond below; keep a mutable handle
  ;; so an exception during prefill can still free its pinned buffers.
  (define kv-box (box #f))
  (define-values (kv-caches first-token token-ids sys-cache-hit?)
    (with-handlers ([exn:fail?
                     (λ (e)
                       (when (unbox kv-box)
                         (free-kv-caches! (unbox kv-box))
                         (set-box! kv-box #f))
                       (raise e))])
      (cond
        ;; Case 1: system prompt exists and is cached
        [(and system-text (hash-has-key? *system-prompt-cache* system-text))
         (define cached (hash-ref *system-prompt-cache* system-text))
         (define cached-kv (car cached))
         (define sys-tok-count (cdr cached))
         (define kv (clone-kv-caches cached-kv))
         (set-box! kv-box kv)
         (dbg "system prompt cache HIT (~a cached tokens), prefilling ~a suffix tokens"
              sys-tok-count (length suffix-ids))
         ;; Prefill only user suffix
         (define ft
           (chunked-prefill suffix-ids kv temp
                            #:stream-out stream-out #:label "suffix(cached)"))
         (define all-ids (append (make-list sys-tok-count 0) suffix-ids))
         (values kv ft all-ids #t)]

        ;; Case 2: system prompt exists but not cached — two-phase prefill
        [system-text
         (define sys-fmt (format "<|role>system\n~a<turn|>\n" system-text))
         (define sys-ids
           (cons (tokenizer-bos-id *tok*)
                 (tokenize *tok* sys-fmt #:add-special #f)))
         (dbg "system prompt cache MISS — prefilling ~a sys + ~a suffix tokens"
              (length sys-ids) (length suffix-ids))
         ;; Phase 1: prefill system prompt
         (define kv (make-kv-cache *cfg* #:kv-quant-bits *kv-quant-bits*
                                         #:kv-quant-group-size *kv-quant-gs*))
         (set-box! kv-box kv)
         (chunked-prefill sys-ids kv temp
                          #:stream-out stream-out #:label "sys-prompt")
         ;; Snapshot for future reuse.  Evict old entries first.
         (when (>= (hash-count *system-prompt-cache*) *max-system-caches*)
           (for ([(k v) (in-hash *system-prompt-cache*)])
             (free-kv-caches! (car v)))
           (hash-clear! *system-prompt-cache*))
         (hash-set! *system-prompt-cache* system-text
                    (cons (clone-kv-caches kv) (length sys-ids)))
         (dbg "system prompt cached (~a tokens, mem=~aMB)"
              (length sys-ids) (~r (mx-active-memory-mb) #:precision 0))
         ;; Phase 2: prefill user suffix
         (define ft
           (chunked-prefill suffix-ids kv temp
                            #:stream-out stream-out #:label "suffix(new)"))
         (define all-ids (append sys-ids suffix-ids))
         (values kv ft all-ids #f)]

        ;; Case 3: no system prompt — full prefill as before
        [else
         (define chat-pairs
           (for/list ([m (in-list messages)])
             (cons (hash-ref m 'role "user")
                   (hash-ref m 'content ""))))
         (define-values (prompt-text all-ids)
           (format-chat-prompt *tok* chat-pairs))
         (dbg "no system prompt — full prefill ~a tokens" (length all-ids))
         (sse-keepalive stream-out)
         (define kv (make-kv-cache *cfg* #:kv-quant-bits *kv-quant-bits*
                                         #:kv-quant-group-size *kv-quant-gs*))
         (set-box! kv-box kv)
         (define ft
           (chunked-prefill all-ids kv temp
                            #:stream-out stream-out #:label "full-prefill"))
         (values kv ft all-ids #f)])))

  (define t1 (current-inexact-milliseconds))
  (define prompt-tps
    (/ (* (length token-ids) 1000.0) (max 1.0 (- t1 t0))))
  (dbg "arena after prefill: ~a" (arena-stats))
  (fprintf (current-error-port) "prefill: ~a tok in ~a ms (~a tok/s) mem=~aMB~a\n"
           (length token-ids)
           (~r (- t1 t0) #:precision 0)
           (~r prompt-tps #:precision 1)
           (~r (mx-active-memory-mb) #:precision 0)
           (if sys-cache-hit? " [sys-cache]" ""))
  (dbg "prefill done: first-token=~a (~a ms) cache-hit=~a"
       first-token (~r (- t1 t0) #:precision 0) sys-cache-hit?)

  ;; Signal watchdog: prefill complete → switch to tight decode timeout
  (when prefill-done-box
    (set-box! prefill-done-box #t))

  ;; Stop-token IDs
  (define eos-id (tokenizer-eos-id *tok*))
  (define turn-end-id 106)
  (define role-start-id 236820)

  ;; Request metadata
  (define req-id (next-id "chatcmpl"))
  (define created (quotient (current-milliseconds) 1000))

  ;; Mutable state for decode loop
  (define generated-tokens '())
  (define generated-text "")
  (define client-disconnected? #f)

  ;; ── Helper: stop-token detection ──
  (define (stop-token? tok prev)
    (or (= tok eos-id)
        (= tok turn-end-id)
        (and (= tok role-start-id) (= prev 107)))
  ) ;; stop-token?

  ;; ── Helper: send final SSE chunk ──
  (define (finish-stream! reason)
    (dbg "finish-stream! reason=~a disconnected?=~a"
         reason client-disconnected?)
    (when (and stream-out (not client-disconnected?))
      (with-handlers
        ([exn:fail?
          (λ (e)
            (dbg "finish-stream! EXCEPTION: ~a" (exn-message e))
            (set! client-disconnected? #t))])
        (sse-write stream-out
          (hasheq 'id req-id
                  'object "chat.completion.chunk"
                  'created created
                  'model model-id
                  'choices (list (hasheq 'index 0
                                        'delta (hasheq)
                                        'finish_reason reason))))
        (sse-done stream-out)
      ) ;; with-handlers
    ) ;; when
  ) ;; finish-stream!

  ;; ── Helper: emit one token ──
  (define (emit-token! tok-text)
    (cond
      [(and stream-out (not client-disconnected?))
       (define tok-count (length generated-tokens))
       (when (zero? (modulo tok-count 50))
         (dbg "emit #~a port-closed?=~a" tok-count (port-closed? stream-out)))
       (with-handlers
         ([exn:fail?
           (λ (e)
             (dbg "emit EXCEPTION: ~a" (exn-message e))
             (set! client-disconnected? #t))])
         (sse-write stream-out
           (hasheq 'id req-id
                   'object "chat.completion.chunk"
                   'created created
                   'model model-id
                   'choices (list (hasheq 'index 0
                                         'delta (hasheq 'content tok-text)
                                         'finish_reason 'null))))
       ) ;; with-handlers
      ] ;; streaming case
      [(not stream-out)
       (set! generated-text (string-append generated-text tok-text))]
    ) ;; cond
  ) ;; emit-token!

  ;; ── Decode loop ──
  (define (do-generate)
    (dbg "do-generate: entering loop")
    (let loop ([prev-token first-token]
               [prev-prev 0]
               [count 1])
      ;; Check external cancel signal (new request arrived)
      (when (and cancel-box (unbox cancel-box) (not client-disconnected?))
        (dbg "loop: CANCELLED by new request at count=~a" count)
        (set! client-disconnected? #t)
      ) ;; when — cancel check

      ;; Memory budget check + periodic pool drain.  Forward-pass
      ;; intermediates and replaced KV cache arrays are freed by
      ;; arena-sweep! each step, but MLX caches the released buffers;
      ;; a periodic mx-clear-cache! keeps RSS bounded.
      (when (and (not client-disconnected?)
                 (zero? (modulo count 64)))
        (mx-clear-cache!)
        (define active (mx-active-memory-mb))
        (when (> active *max-memory-mb*)
          (fprintf (current-error-port)
                   "[ABORT] memory ~a MB exceeds budget ~a MB at token ~a\n"
                   (~r active #:precision 0) *max-memory-mb* count)
          (set! client-disconnected? #t))
      ) ;; when — memory check

      (cond
        [client-disconnected?
         (dbg "loop: client-disconnected at count=~a" count)
         (set! generated-tokens (cons prev-token generated-tokens))]

        [(and (= count 1) (= prev-token eos-id))
         ;; First-token-no-eos: temperature sampling can produce EOS by
         ;; chance before the model has said anything.  Feed EOS into the
         ;; model (KV cache gets its entry) but discard it and continue
         ;; with the next prediction.
         (dbg "loop: suppressing first-token EOS, continuing decode")
         (define next-tok
           (gemma4-generate-step *weights* *cfg*
                                 (list prev-token) kv-caches
                                 #:temperature temp))
         (loop next-tok prev-token 2)]

        [(stop-token? prev-token prev-prev)
         (dbg "loop: stop-token at count=~a tok=~a prev=~a"
              count prev-token prev-prev)
         (set! generated-tokens (cons prev-token generated-tokens))
         (finish-stream! "stop")]

        [(>= count max-tokens)
         (dbg "loop: max-tokens at count=~a" count)
         (emit-token! (detokenize *tok* (list prev-token)))
         (set! generated-tokens (cons prev-token generated-tokens))
         (finish-stream! "length")]

        [else
         (emit-token! (detokenize *tok* (list prev-token)))
         (set! generated-tokens (cons prev-token generated-tokens))
         ;; Check disconnection right after emit — skip GPU work if cancelled
         (cond
           [client-disconnected?
            (dbg "loop: cancelled after emit at count=~a, skipping decode"
                 count)]
           [else
            (define next-tok
              (gemma4-generate-step *weights* *cfg*
                                    (list prev-token) kv-caches
                                    #:temperature temp))
            (loop next-tok prev-token (add1 count))]
         ) ;; cond — post-emit check
        ] ;; else — normal decode
      ) ;; cond — main dispatch
    ) ;; let loop
  ) ;; do-generate

  ;; Run decode — on any exception, still release this request's KV
  ;; cache before propagating so pinned buffers don't leak.
  (with-handlers ([exn:fail?
                   (λ (e)
                     (free-kv-caches! kv-caches)
                     (raise e))])
    (do-generate))

  ;; Release this request's KV cache buffers.  Under refcounted
  ;; pinning, shared pointers (e.g., with a cached system-prompt
  ;; snapshot) survive because their other owners still hold pins.
  (free-kv-caches! kv-caches)
  (mx-clear-cache!)

  ;; Stats
  (dbg "=== generate-completion done === disconnected?=~a tokens=~a"
       client-disconnected? (length generated-tokens))
  (dbg "arena after request: ~a" (arena-stats))
  (define t-end (current-inexact-milliseconds))
  (define gen-count (length generated-tokens))
  (define gen-tps (/ (* gen-count 1000.0) (max 1.0 (- t-end t1))))
  (define mem-active (mx-active-memory-mb))
  (define mem-peak (mx-peak-memory-mb))
  (fprintf (current-error-port)
           "[~a] prompt=~a tok (~a tok/s) gen=~a tok (~a tok/s) temp=~a mem=~a/~aMB~a~a\n"
           req-id
           (length token-ids) (~r prompt-tps #:precision 1)
           gen-count (~r gen-tps #:precision 1)
           temp
           (~r mem-active #:precision 0) (~r mem-peak #:precision 0)
           (if sys-cache-hit? " [sys-cache]" "")
           (if client-disconnected? " [cancelled]" ""))
  (mx-reset-peak-memory!)

  ;; Clean up generated text — strip trailing turn markers
  (define clean-text
    (if (and (string-suffix? generated-text "\n")
             (memv role-start-id generated-tokens))
        (substring generated-text 0 (sub1 (string-length generated-text)))
        generated-text))

  ;; Return values for non-stream callers
  (define finish-reason
    (if (or (memv eos-id generated-tokens)
            (memv turn-end-id generated-tokens)
            (memv role-start-id generated-tokens))
        "stop"
        "length"))

  (values req-id created clean-text
          (length token-ids) gen-count finish-reason)
) ;; generate-completion

;; ============================================================
;; Streaming: pipe-bridge + request-based cancellation
;; ============================================================
;;
;; Two problems solved:
;;
;; 1) Thread safety: generation runs in our OWN thread (not the
;;    web-server's output-proc thread).  A pipe bridges gen→output.
;;    This prevents mid-C-FFI thread kills that corrupt MLX state.
;;
;; 2) Client cancellation: Cherry Studio "cancels" by sending a NEW
;;    request, NOT by closing the TCP connection.  TCP write buffers
;;    absorb data silently, so I/O errors never trigger.
;;    Fix: each streaming request gets a cancel-box.  When a new
;;    request arrives, we set the previous cancel-box to #t.
;;    The gen thread checks it each decode iteration and stops.

(define (start-gen-thread messages max-tokens temperature pipe-out cancel-box
                         prefill-done-box)
  "Spawn generation thread.  Writes SSE data to pipe-out, closes it when done.
   Checks cancel-box each iteration; stops if (unbox cancel-box) is #t.
   Sets prefill-done-box to #t after prefill completes (used by watchdog)."
  (thread
   (λ ()
     (call-with-semaphore inference-lock
       (λ ()
         (dbg "gen-thread: acquired inference-lock, cancelled?=~a"
              (unbox cancel-box))
         ;; If already cancelled while waiting for semaphore, skip
         (unless (unbox cancel-box)
           (with-handlers
             ([exn:fail?
               (λ (e)
                 (log-warning "gen-thread exception: ~a" (exn-message e))
                 (dbg "gen-thread exception: ~a" (exn-message e)))])
             (generate-completion messages max-tokens temperature pipe-out
                                  #:cancel-box cancel-box
                                  #:prefill-done-box prefill-done-box)
           ) ;; with-handlers
         ) ;; unless
         ;; KV cache for this request was released explicitly inside
         ;; generate-completion (or its exception handler).  Drain the
         ;; MLX buffer pool so the freed GPU memory is returned to the
         ;; OS before the next request starts.
         (mx-clear-cache!)
         (dbg "gen-thread: post-request cleanup done, mem=~aMB"
              (~r (mx-active-memory-mb) #:precision 0))
       ) ;; λ — semaphore body
     ) ;; call-with-semaphore
     (dbg "gen-thread: done, closing pipe-out")
     (unless (port-closed? pipe-out)
       (close-output-port pipe-out))
   ) ;; λ — thread body
  ) ;; thread
) ;; start-gen-thread

(define (make-pipe-forwarder pipe-in cancel-box prefill-done-box)
  "Return an output-proc that forwards pipe-in → client port.
   Closes pipe-in on exit (normal or thread-kill) via dynamic-wind.
   Monitors write progress — if writing to client stalls (TCP buffer
   full because client stopped reading), sets cancel-box to signal
   gen-thread to stop."
  (λ (out)
    (dbg "output-proc: started, out=~a type=~a" out (object-name out))
    ;; Track last successful write time for watchdog
    (define last-write-ms (box (current-inexact-milliseconds)))
    (define done? (box #f))

    ;; Watchdog thread: detects client disconnect by monitoring write
    ;; progress.  Two phases controlled by prefill-done-box (shared
    ;; with gen-thread):
    ;;   1. Prefill phase (prefill-done? = #f): generous 300s timeout
    ;;      because prefilling 8K+ tokens can take 30+ seconds.
    ;;   2. Decode phase (prefill-done? = #t): tight 10s timeout
    ;;      since tokens should arrive every ~60-80ms.
    (define watchdog
      (thread
       (λ ()
         (let loop ()
           (sleep 2.0)
           (cond
             [(unbox done?)
              (dbg "watchdog: done, exiting")]
             [else
              (define elapsed
                (- (current-inexact-milliseconds) (unbox last-write-ms)))
              (define in-prefill? (not (unbox prefill-done-box)))
              (define timeout (if in-prefill? 300000 10000))
              (dbg "watchdog: elapsed=~a ms timeout=~a ms phase=~a"
                   (~r elapsed #:precision 0) timeout
                   (if in-prefill? "prefill" "decode"))
              (cond
                [(> elapsed timeout)
                 (dbg "watchdog: STALL DETECTED (~a ms > ~a ms) — cancelling"
                      (~r elapsed #:precision 0) timeout)
                 ;; Signal gen-thread to stop via cancel-box
                 (set-box! cancel-box #t)
                 ;; Also close pipe-in for cleanup
                 (unless (port-closed? pipe-in)
                   (close-input-port pipe-in))]
                [else (loop)]
              ) ;; cond — stall check
             ] ;; else — not done
           ) ;; cond — done check
         ) ;; let loop
       ) ;; λ — watchdog body
      ) ;; thread
    ) ;; watchdog

    (dynamic-wind
      void
      ;; body: read from pipe, write to client
      (λ ()
        (define buf (make-bytes 4096))
        (define write-failed? (box #f))
        (let loop ()
          (define n
            (with-handlers
              ([exn:fail?
                (λ (e)
                  (log-warning "output-proc: READ EXCEPTION: ~a" (exn-message e))
                  (dbg "output-proc: READ EXCEPTION: ~a" (exn-message e))
                  eof)])
              (read-bytes-avail! buf pipe-in)))
          (cond
            [(eof-object? n)
             (dbg "output-proc: pipe EOF (gen finished or read error)")]
            [(unbox write-failed?)
             (dbg "output-proc: skipping, write already failed")]
            [else
             (dbg "output-proc: forwarding ~a bytes to client" n)
             (with-handlers
               ([exn:fail?
                 (λ (e)
                   (log-warning "output-proc: WRITE EXCEPTION: ~a" (exn-message e))
                   (dbg "output-proc: WRITE EXCEPTION: ~a" (exn-message e))
                   (set-box! write-failed? #t)
                   ;; Signal gen-thread to stop producing
                   (set-box! cancel-box #t))])
               (write-bytes buf out 0 n)
               (flush-output out)
               (set-box! last-write-ms (current-inexact-milliseconds))
             ) ;; with-handlers
             (loop)]
          ) ;; cond
        ) ;; let loop
      ) ;; λ — body
      ;; cleanup
      (λ ()
        (dbg "output-proc: cleanup, closing pipe-in, stopping watchdog")
        (set-box! done? #t)
        (unless (port-closed? pipe-in)
          (close-input-port pipe-in))
        (kill-thread watchdog)
      ) ;; λ — cleanup
    ) ;; dynamic-wind
  ) ;; λ — output-proc
) ;; make-pipe-forwarder

;; ============================================================
;; Request handlers
;; ============================================================

(define (handle-models _req)
  (json-response 200
    (hasheq 'object "list"
            'data (list (hasheq 'id model-id
                                'object "model"
                                'owned_by "local"
                                'created 0))))
) ;; handle-models

(define (handle-health _req)
  (json-response 200
    (hasheq 'status (if *model-loaded?* "ok" "loading")
            'model model-id))
) ;; handle-health

(define (parse-json-body req)
  (define body (request-post-data/raw req))
  (if body
      (read-json (open-input-bytes body))
      (hasheq))
) ;; parse-json-body

;; ── /v1/chat/completions ──

(define (handle-chat-completions req)
  (unless *model-loaded?*
    (error-response 503 "Model not loaded yet"))

  (define body (parse-json-body req))
  (define messages (hash-ref body 'messages '()))
  (define max-tokens
    (hash-ref body 'max_tokens
              (hash-ref body 'max_completion_tokens 131072)))
  (define temperature (hash-ref body 'temperature 1.0))
  (define stream? (hash-ref body 'stream #f))

  (dbg "=== chat-completions === stream?=~a max-tokens=~a msgs=~a"
       stream? max-tokens (length messages))

  (cond
    [(not *model-loaded?*)
     (error-response 503 "Model not loaded yet")]

    [(null? messages)
     (error-response 400 "messages is required")]

    [stream?
     (handle-chat-streaming messages max-tokens temperature)]

    [else
     (handle-chat-non-streaming messages max-tokens temperature)]
  ) ;; cond
) ;; handle-chat-completions

(define (handle-chat-streaming messages max-tokens temperature)
  ;; Cancel any in-progress generation
  (dbg "cancelling previous generation (if any)")
  (set-box! *current-cancel* #t)

  ;; Fresh cancel box for this request
  (define cancel (box #f))
  (set! *current-cancel* cancel)

  ;; Shared prefill state — gen-thread sets to #t after prefill,
  ;; watchdog uses it to choose timeout (300s prefill vs 10s decode).
  (define prefill-done? (box #f))

  (define-values (pipe-in pipe-out) (make-pipe))
  (start-gen-thread messages max-tokens temperature pipe-out cancel
                     prefill-done?)
  (dbg "returning sse-response with pipe bridge")
  (sse-response (make-pipe-forwarder pipe-in cancel prefill-done?))
) ;; handle-chat-streaming

(define (handle-chat-non-streaming messages max-tokens temperature)
  (call-with-semaphore inference-lock
    (λ ()
      (dbg "acquired inference-lock (non-stream)")
      (define-values (req-id created text prompt-tok gen-tok finish)
        (generate-completion messages max-tokens temperature #f))
      (json-response 200
        (make-chat-response req-id created text finish prompt-tok gen-tok))
    ) ;; λ — semaphore body
  ) ;; call-with-semaphore
) ;; handle-chat-non-streaming

;; ── /v1/completions ──

(define (handle-completions req)
  (cond
    [(not *model-loaded?*)
     (error-response 503 "Model not loaded yet")]

    [else
     (define body (parse-json-body req))
     (define prompt-text (hash-ref body 'prompt ""))
     (define max-tokens (hash-ref body 'max_tokens 131072))
     (define messages (list (hasheq 'role "user" 'content prompt-text)))

     (call-with-semaphore inference-lock
       (λ ()
         (define-values (req-id created text prompt-tok gen-tok finish)
           (generate-completion messages max-tokens 1.0 #f))
         (json-response 200
           (make-completion-response
            req-id created text finish prompt-tok gen-tok))
       ) ;; λ — semaphore body
     ) ;; call-with-semaphore
    ] ;; else
  ) ;; cond
) ;; handle-completions

;; ============================================================
;; Router
;; ============================================================

(define (dispatch req)
  (define method (request-method req))
  (define path (url->string (request-uri req)))
  (dbg "dispatch: ~a ~a" method path)

  (cond
    [(bytes=? method #"OPTIONS")
     (json-response 200 (hasheq))]

    [else
     (match path
       [(or "/v1/models" "/models")
        (handle-models req)]
       [(or "/v1/chat/completions" "/chat/completions")
        (handle-chat-completions req)]
       [(or "/v1/completions" "/completions")
        (handle-completions req)]
       [(or "/health" "/v1/health")
        (handle-health req)]
       [_
        (error-response 404 (format "Not found: ~a" path))]
     ) ;; match
    ] ;; else
  ) ;; cond
) ;; dispatch

;; ============================================================
;; Main
;; ============================================================

(define (start-server model-dir host port
                     #:kv-quant-bits [kv-qbits #f]
                     #:max-memory-mb [max-mem 50000])
  (set! *kv-quant-bits* kv-qbits)
  (set! *max-memory-mb* max-mem)

  ;; ── Pre-flight checks ──

  ;; 1. Verify libmlxc interface
  (check-mlx-interface!)

  ;; 2. GPU availability (warning only — CPU fallback is handled by mlx)
  (define gpu-ok?
    (with-handlers ([exn:fail? (λ (e) #f)])
      (mlx_metal_is_available)
    ) ;; with-handlers
  ) ;; gpu-ok?
  (cond
    [gpu-ok?
     (printf "Metal GPU: available\n")]
    [else
     (fprintf (current-error-port)
              "[WARN] Metal GPU not available — inference will run on CPU (very slow).\n")]
  ) ;; cond gpu
  (flush-output)

  ;; 3. Validate model directory exists
  (unless (directory-exists? model-dir)
    (error 'start-server
           "Model directory not found: ~a" model-dir)
  ) ;; unless

  ;; Derive model-id from directory name
  (define-values (_base model-name _must-be-dir?)
    (split-path (string->path model-dir)))
  (set! model-id (path->string model-name))
  (printf "Model ID: ~a\n" model-id)

  ;; Load tokenizer
  (printf "Loading tokenizer from ~a ...\n" model-dir)
  (flush-output)
  (set! *tok* (make-tokenizer model-dir))
  (printf "Tokenizer ready.\n")
  (flush-output)

  ;; Load model
  (printf "Loading model...\n")
  (flush-output)
  (define-values (cfg weights) (load-gemma4-model model-dir))
  (set! *cfg* cfg)
  (set! *weights* weights)
  (set! *model-loaded?* #t)
  (mx-clear-cache!)
  (collect-garbage)
  (printf "Model loaded. Weights: ~a MB (active=~a MB peak=~a MB)\n"
          (~r (mx-active-memory-mb) #:precision 0)
          (~r (mx-active-memory-mb) #:precision 0)
          (~r (mx-peak-memory-mb) #:precision 0))
  (mx-reset-peak-memory!)
  (flush-output)

  ;; Start HTTP server
  (printf "Memory budget: ~a MB\n" *max-memory-mb*)
  (when *kv-quant-bits*
    (printf "KV cache quantization: ~a-bit (group_size=~a)\n"
            *kv-quant-bits* *kv-quant-gs*))
  (printf "\n  mlx-rkt server ready\n")
  (printf "  http://~a:~a/v1/chat/completions\n" host port)
  (printf "  http://~a:~a/v1/models\n" host port)
  (printf "  http://~a:~a/health\n\n" host port)
  (flush-output)

  (serve
   #:dispatch (dispatch/servlet dispatch #:stateless? #t)
   #:port port
   #:listen-ip (if (string=? host "0.0.0.0") #f host))

  (sync never-evt)
) ;; start-server

;; ── CLI entry point ──
(module+ main
  (define host "127.0.0.1")
  (define port 8080)
  (define model-dir #f)
  (define kv-qbits #f)
  (define max-mem 50000)

  (command-line
   #:program "mlx-rkt-server"
   #:once-each
   ["--model" dir "Model directory" (set! model-dir dir)]
   ["--host" h "Host to bind (default 127.0.0.1)" (set! host h)]
   ["--port" p "Port (default 8080)" (set! port (string->number p))]
   ["--debug" "Enable debug logging to /tmp/mlx-rkt-debug.log" (init-debug!)]
   ["--kv-quant-bits" bits "KV cache quantization bits (e.g. 8). Default: disabled"
    (set! kv-qbits (string->number bits))]
   ["--max-memory" mb "Max MLX memory in MB (default 50000)"
    (set! max-mem (string->number mb))]
   ["--libmlxc-path" _path "Path to libmlxc shared library (handled in pre-scan)"
    (void)]
  ) ;; command-line

  ;; --model is required: no hardcoded default
  (unless model-dir
    (fprintf (current-error-port)
             "[ERROR] --model <dir> is required.\n")
    (fprintf (current-error-port)
             "  Usage: mlx-rkt-server --model <path-to-gemma4-model-dir> [options]\n")
    (fprintf (current-error-port)
             "  Run with --help to see all options.\n")
    (exit 1)
  ) ;; unless

  (start-server model-dir host port
                #:kv-quant-bits kv-qbits
                #:max-memory-mb max-mem)
) ;; module+ main

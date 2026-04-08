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
;; Generate text (core logic)
;; ============================================================

(define (generate-completion messages max-tokens temperature stream-out
                             #:cancel-box [cancel-box #f])
  ;; Ensure temperature is a float (JSON may send integer 1 instead of 1.0)
  (define temp (exact->inexact temperature))
  (dbg "=== generate-completion start === stream-out=~a max-tokens=~a temperature=~a"
       (if stream-out
           (format "port(closed?=~a)" (port-closed? stream-out))
           "#f")
       max-tokens
       temp)

  ;; Build prompt from messages
  (define chat-pairs
    (for/list ([m (in-list messages)])
      (cons (hash-ref m 'role "user")
            (hash-ref m 'content ""))))
  (define-values (prompt-text token-ids)
    (format-chat-prompt *tok* chat-pairs))
  (dbg "prompt tokens=~a" (length token-ids))

  ;; Create fresh KV cache per request
  (define kv-caches (make-kv-cache *cfg*))

  ;; Prefill
  (define t0 (current-inexact-milliseconds))
  (define first-token
    (gemma4-generate-step *weights* *cfg* token-ids kv-caches
                          #:temperature temp))
  (define t1 (current-inexact-milliseconds))
  (define prompt-tps
    (/ (* (length token-ids) 1000.0) (max 1.0 (- t1 t0))))
  (dbg "prefill done: first-token=~a (~a ms)"
       first-token (~r (- t1 t0) #:precision 0))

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

      (cond
        [client-disconnected?
         (dbg "loop: client-disconnected at count=~a" count)
         (set! generated-tokens (cons prev-token generated-tokens))]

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

  ;; Run decode
  (do-generate)

  ;; Stats
  (dbg "=== generate-completion done === disconnected?=~a tokens=~a"
       client-disconnected? (length generated-tokens))
  (define t-end (current-inexact-milliseconds))
  (define gen-count (length generated-tokens))
  (define gen-tps (/ (* gen-count 1000.0) (max 1.0 (- t-end t1))))
  (fprintf (current-error-port)
           "[~a] prompt=~a tok (~a tok/s) gen=~a tok (~a tok/s) temp=~a~a\n"
           req-id
           (length token-ids) (~r prompt-tps #:precision 1)
           gen-count (~r gen-tps #:precision 1)
           temp
           (if client-disconnected? " [cancelled]" ""))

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

(define (start-gen-thread messages max-tokens temperature pipe-out cancel-box)
  "Spawn generation thread.  Writes SSE data to pipe-out, closes it when done.
   Checks cancel-box each iteration; stops if (unbox cancel-box) is #t."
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
                 (dbg "gen-thread exception: ~a" (exn-message e)))])
             (generate-completion messages max-tokens temperature pipe-out
                                  #:cancel-box cancel-box)
           ) ;; with-handlers
         ) ;; unless
       ) ;; λ — semaphore body
     ) ;; call-with-semaphore
     (dbg "gen-thread: done, closing pipe-out")
     (unless (port-closed? pipe-out)
       (close-output-port pipe-out))
   ) ;; λ — thread body
  ) ;; thread
) ;; start-gen-thread

(define (make-pipe-forwarder pipe-in cancel-box)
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

    ;; Watchdog thread: if forwarding stalls for >3 seconds,
    ;; the client likely disconnected.  Set cancel-box to signal
    ;; gen-thread directly (pipe close alone doesn't work because
    ;; unlimited pipe buffer absorbs writes silently).
    (define watchdog
      (thread
       (λ ()
         (let loop ()
           (sleep 1.0)
           (cond
             [(unbox done?)
              (dbg "watchdog: done, exiting")]
             [else
              (define elapsed
                (- (current-inexact-milliseconds) (unbox last-write-ms)))
              (dbg "watchdog: elapsed since last write = ~a ms"
                   (~r elapsed #:precision 0))
              (cond
                [(> elapsed 3000)
                 (dbg "watchdog: STALL DETECTED (~a ms) — cancelling gen-thread"
                      (~r elapsed #:precision 0))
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
        (let loop ()
          (define n (read-bytes-avail! buf pipe-in))
          (cond
            [(eof-object? n)
             (dbg "output-proc: pipe EOF (gen finished)")]
            [else
             (dbg "output-proc: forwarding ~a bytes to client" n)
             (with-handlers
               ([exn:fail?
                 (λ (e)
                   (dbg "output-proc: WRITE EXCEPTION: ~a" (exn-message e)))])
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

  (define-values (pipe-in pipe-out) (make-pipe))
  (start-gen-thread messages max-tokens temperature pipe-out cancel)
  (dbg "returning sse-response with pipe bridge")
  (sse-response (make-pipe-forwarder pipe-in cancel))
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

(define (start-server model-dir host port)
  ;; Derive model-id from directory name
  (set! model-id
    (let-values ([(_base name _must-be-dir?)
                  (split-path (string->path model-dir))])
      (path->string name)))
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
  (printf "Model loaded. Peak memory: ")
  (mx-memory-info)
  (flush-output)

  ;; Start HTTP server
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
  (define model-dir
    "/Users/cutiedeng/Y2026/M04/D04/gemma-4-31b.test/gemma-4-31b-6bit")

  (command-line
   #:program "mlx-rkt-server"
   #:once-each
   ["--model" dir "Model directory" (set! model-dir dir)]
   ["--host" h "Host to bind (default 127.0.0.1)" (set! host h)]
   ["--port" p "Port (default 8080)" (set! port (string->number p))]
   ["--debug" "Enable debug logging to /tmp/mlx-rkt-debug.log" (init-debug!)]
  ) ;; command-line

  (start-server model-dir host port)
) ;; module+ main

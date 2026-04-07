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
         "tokenizer.rkt")

;; ============================================================
;; Global state
;; ============================================================

(define model-id "gemma-4-31b-6bit")
(define *cfg* #f)
(define *weights* #f)
(define *tok* #f)
(define *model-loaded?* #f)

;; Mutex for sequential inference (single model, no batching)
(define inference-lock (make-semaphore 1))

;; ============================================================
;; JSON helpers
;; ============================================================

(define (json-response status-code body)
  (response/full
   status-code
   (if (= status-code 200) #"OK" #"Error")
   (current-seconds)
   #"application/json; charset=utf-8"
   (list (header #"Access-Control-Allow-Origin" #"*")
         (header #"Access-Control-Allow-Methods" #"GET, POST, OPTIONS")
         (header #"Access-Control-Allow-Headers" #"*"))
   (list (string->bytes/utf-8 (jsexpr->string body)))))

(define (error-response code msg)
  (json-response code
    (hasheq 'error (hasheq 'message msg 'type "invalid_request_error"))))

;; ============================================================
;; SSE streaming response
;; ============================================================

(define (sse-response output-proc)
  (response
   200 #"OK"
   (current-seconds)
   #"text/event-stream; charset=utf-8"
   (list (header #"Cache-Control" #"no-cache")
         (header #"Connection" #"keep-alive")
         (header #"Access-Control-Allow-Origin" #"*")
         (header #"Access-Control-Allow-Headers" #"*"))
   output-proc))

(define (sse-write out data)
  (write-bytes (string->bytes/utf-8 (format "data: ~a\n\n" (jsexpr->string data))) out)
  (flush-output out))

(define (sse-done out)
  (write-bytes #"data: [DONE]\n\n" out)
  (flush-output out))

;; ============================================================
;; Unique ID generation
;; ============================================================

(define id-counter 0)
(define (next-id prefix)
  (set! id-counter (add1 id-counter))
  (format "~a-~a" prefix id-counter))

;; ============================================================
;; Generate text (core logic)
;; ============================================================

(define (generate-completion messages max-tokens temperature stream-out)
  ;; Build prompt from messages
  (define chat-pairs
    (for/list ([m (in-list messages)])
      (cons (hash-ref m 'role "user")
            (hash-ref m 'content ""))))
  (define-values (prompt-text token-ids)
    (format-chat-prompt *tok* chat-pairs))

  ;; Create fresh KV cache per request
  (define kv-caches (make-kv-cache *cfg*))

  ;; Prefill
  (define t0 (current-inexact-milliseconds))
  (define first-token (gemma4-generate-step *weights* *cfg* token-ids kv-caches))
  (define t1 (current-inexact-milliseconds))
  (define prompt-tps (/ (* (length token-ids) 1000.0) (max 1.0 (- t1 t0))))

  ;; Decode loop — stop on EOS (1), <turn|> (106), or start of <|role> (236820 after \n)
  (define eos-id (tokenizer-eos-id *tok*))
  (define turn-end-id 106)
  (define role-start-id 236820)  ; '<' — first token of <|role>
  (define req-id (next-id "chatcmpl"))
  (define created (quotient (current-milliseconds) 1000))

  (define generated-tokens '())
  (define generated-text "")

  (define (stop-token? tok prev)
    (or (= tok eos-id)
        (= tok turn-end-id)
        ;; Detect <|role> start: '<' (236820) after '\n' (107)
        (and (= tok role-start-id) (= prev 107))))

  (define (finish-stream! reason)
    (when stream-out
      (sse-write stream-out
        (hasheq 'id req-id
                'object "chat.completion.chunk"
                'created created
                'model model-id
                'choices (list
                          (hasheq 'index 0
                                  'delta (hasheq)
                                  'finish_reason reason))))
      (sse-done stream-out)))

  (define (emit-token! tok-text)
    (cond
      [stream-out
       (sse-write stream-out
         (hasheq 'id req-id
                 'object "chat.completion.chunk"
                 'created created
                 'model model-id
                 'choices (list
                           (hasheq 'index 0
                                   'delta (hasheq 'content tok-text)
                                   'finish_reason 'null))))]
      [else
       (set! generated-text (string-append generated-text tok-text))]))

  (define (do-generate)
    (let loop ([prev-token first-token]
               [prev-prev 0]
               [count 1])
      (cond
        [(stop-token? prev-token prev-prev)
         ;; Don't emit stop tokens; finish
         (set! generated-tokens (cons prev-token generated-tokens))
         (finish-stream! "stop")]
        [(>= count max-tokens)
         (define tok-text (detokenize *tok* (list prev-token)))
         (emit-token! tok-text)
         (set! generated-tokens (cons prev-token generated-tokens))
         (finish-stream! "length")]
        [else
         (define tok-text (detokenize *tok* (list prev-token)))
         (emit-token! tok-text)
         (set! generated-tokens (cons prev-token generated-tokens))
         (define next-tok
           (gemma4-generate-step *weights* *cfg* (list prev-token) kv-caches))
         (loop next-tok prev-token (add1 count))])))

  (do-generate)
  (define t-end (current-inexact-milliseconds))
  (define gen-count (length generated-tokens))
  (define gen-tps (/ (* gen-count 1000.0) (max 1.0 (- t-end t1))))

  (fprintf (current-error-port)
           "[~a] prompt=~a tok (~a tok/s) gen=~a tok (~a tok/s)\n"
           req-id (length token-ids) (~r prompt-tps #:precision 1)
           gen-count (~r gen-tps #:precision 1))

  ;; Clean up generated text — strip trailing turn markers
  (define clean-text
    (let ([t generated-text])
      ;; Strip trailing \n if we stopped due to <|role>
      (if (and (string-suffix? t "\n")
               (memv role-start-id generated-tokens))
          (substring t 0 (sub1 (string-length t)))
          t)))

  ;; Return non-stream response data
  (values req-id created clean-text
          (length token-ids) gen-count
          (if (or (memv eos-id generated-tokens)
                  (memv turn-end-id generated-tokens)
                  (memv role-start-id generated-tokens))
              "stop" "length")))

;; ============================================================
;; Request handlers
;; ============================================================

(define (handle-models req)
  (json-response 200
    (hasheq 'object "list"
            'data (list (hasheq 'id model-id
                                'object "model"
                                'owned_by "local"
                                'created 0)))))

(define (handle-health req)
  (json-response 200
    (hasheq 'status (if *model-loaded?* "ok" "loading")
            'model model-id)))

(define (parse-json-body req)
  (define body (request-post-data/raw req))
  (if body
      (read-json (open-input-bytes body))
      (hasheq)))

(define (handle-chat-completions req)
  (if (not *model-loaded?*)
      (error-response 503 "Model not loaded yet")
      (let ()
        (define body (parse-json-body req))
        (define messages (hash-ref body 'messages '()))
        (define max-tokens (hash-ref body 'max_tokens
                            (hash-ref body 'max_completion_tokens 131072)))
        (define temperature (hash-ref body 'temperature 1.0))
        (define stream? (hash-ref body 'stream #f))
        (if (null? messages)
            (error-response 400 "messages is required")
            (call-with-semaphore inference-lock
              (λ ()
                (if stream?
                    ;; Streaming
                    (sse-response
                     (λ (out)
                       (generate-completion messages max-tokens temperature out)))
                    ;; Non-streaming
                    (let-values ([(req-id created text prompt-tok gen-tok finish)
                                  (generate-completion messages max-tokens temperature #f)])
                      (json-response 200
                        (hasheq 'id req-id
                                'object "chat.completion"
                                'created created
                                'model model-id
                                'choices (list
                                          (hasheq 'index 0
                                                  'message (hasheq 'role "assistant"
                                                                   'content text)
                                                  'finish_reason finish))
                                'usage (hasheq 'prompt_tokens prompt-tok
                                               'completion_tokens gen-tok
                                               'total_tokens (+ prompt-tok gen-tok))))))))))))

(define (handle-completions req)
  ;; Simple text completions (non-chat)
  (if (not *model-loaded?*)
      (error-response 503 "Model not loaded yet")
      (let ()
        (define body (parse-json-body req))
        (define prompt-text (hash-ref body 'prompt ""))
        (define max-tokens (hash-ref body 'max_tokens 131072))
        (define messages (list (hasheq 'role "user" 'content prompt-text)))
        (call-with-semaphore inference-lock
          (λ ()
            (let-values ([(req-id created text prompt-tok gen-tok finish)
                          (generate-completion messages max-tokens 1.0 #f)])
              (json-response 200
                (hasheq 'id req-id
                        'object "text_completion"
                        'created created
                        'model model-id
                        'choices (list
                                  (hasheq 'index 0
                                          'text text
                                          'finish_reason finish))
                        'usage (hasheq 'prompt_tokens prompt-tok
                                       'completion_tokens gen-tok
                                       'total_tokens (+ prompt-tok gen-tok))))))))))

;; ============================================================
;; Router
;; ============================================================

(define (dispatch req)
  (define method (request-method req))
  (define path (url->string (request-uri req)))

  (if (bytes=? method #"OPTIONS")
      ;; Handle CORS preflight
      (json-response 200 (hasheq))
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
         (error-response 404 (format "Not found: ~a" path))])))

;; ============================================================
;; Main
;; ============================================================

(define (start-server model-dir host port)
  ;; Load tokenizer (fast)
  (printf "Loading tokenizer from ~a ...\n" model-dir)
  (flush-output)
  (set! *tok* (make-tokenizer model-dir))
  (printf "Tokenizer ready.\n")
  (flush-output)

  ;; Load model (slow)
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

  ;; Keep alive
  (sync never-evt))

;; CLI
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
   ["--port" p "Port (default 8080)" (set! port (string->number p))])

  (start-server model-dir host port))

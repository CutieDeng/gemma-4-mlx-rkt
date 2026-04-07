#lang racket/base

;;; tokenizer.rkt — Tokenizer for Gemma 4
;;;
;;; Uses Python subprocess for BPE tokenization (262K vocab BPE is
;;; impractical to reimplement). Caches the tokenizer process.

(require racket/port
         racket/path
         racket/string
         racket/system
         json)

(provide make-tokenizer
         tokenize
         detokenize
         format-chat-prompt
         tokenizer-eos-id
         tokenizer-bos-id)

(struct tokenizer
  (model-dir
   [proc #:mutable]    ; Python subprocess
   [in #:mutable]      ; to Python stdin
   [out #:mutable]     ; from Python stdout
   eos-id
   bos-id)
  #:transparent)

(define (make-tokenizer model-dir)
  (define tok (tokenizer model-dir #f #f #f 1 2))  ; eos=1, bos=2
  (start-tokenizer-process! tok)
  tok)

(define tokenizer-helper-script
  #<<PYTHON
import sys, json
from transformers import AutoTokenizer
model_dir = sys.argv[1]
tok = AutoTokenizer.from_pretrained(model_dir)
sys.stdout.write("READY\n")
sys.stdout.flush()
for line in sys.stdin:
    req = json.loads(line.strip())
    cmd = req["cmd"]
    if cmd == "encode":
        ids = tok.encode(req["text"], add_special_tokens=req.get("add_special", False))
        sys.stdout.write(json.dumps({"ids": ids}) + "\n")
    elif cmd == "decode":
        text = tok.decode(req["ids"], skip_special_tokens=False)
        sys.stdout.write(json.dumps({"text": text}) + "\n")
    elif cmd == "chat":
        messages = req["messages"]
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = tok.encode(text, add_special_tokens=False)
        sys.stdout.write(json.dumps({"text": text, "ids": ids}) + "\n")
    sys.stdout.flush()
PYTHON
  )

(define (start-tokenizer-process! tok)
  (define script-path
    (build-path (current-directory) "_tokenizer_helper.py"))
  ;; Write helper script
  (call-with-output-file script-path
    (λ (out) (write-string tokenizer-helper-script out))
    #:exists 'replace)
  ;; Start Python with the venv
  (define model-str (let ([d (tokenizer-model-dir tok)])
                      (if (path? d) (path->string d) d)))
  ;; Look for venv: try parent of CWD, then parent of model-dir
  (define (find-venv-python)
    (for/or ([base (list (path->string (build-path (current-directory) ".."))
                         (path->string (build-path model-str "..")))])
      (define p (build-path base "venv" "bin" "python"))
      (and (file-exists? p) (path->string p))))
  (define python-path (or (find-venv-python) "python3"))
  (define-values (proc stdout stdin stderr)
    (subprocess #f #f (current-error-port)
                python-path
                (path->string script-path)
                model-str))
  (set-tokenizer-proc! tok proc)
  (set-tokenizer-in! tok stdin)
  (set-tokenizer-out! tok stdout)
  ;; Wait for READY
  (define ready-line (read-line stdout))
  (when (eof-object? ready-line)
    (error 'tokenizer "Python helper crashed immediately (check stderr)"))
  (unless (string=? (string-trim ready-line) "READY")
    (error 'tokenizer "Python helper failed to start: ~a" ready-line)))

(define (tok-request! tok req)
  (write-string (string-append (jsexpr->string req) "\n") (tokenizer-in tok))
  (flush-output (tokenizer-in tok))
  (define line (read-line (tokenizer-out tok)))
  (read-json (open-input-string line)))

(define (tokenize tok text #:add-special [add-special #f])
  (define resp (tok-request! tok (hasheq 'cmd "encode"
                                         'text text
                                         'add_special add-special)))
  (hash-ref resp 'ids))

(define (detokenize tok ids)
  (define resp (tok-request! tok (hasheq 'cmd "decode" 'ids ids)))
  (hash-ref resp 'text))

(define (format-chat-prompt tok messages)
  ;; messages: list of (role . content) pairs
  ;; Gemma 4 chat format: <bos><|role>ROLE\nCONTENT<turn|>\n...<|role>model\n
  (define parts
    (for/list ([m (in-list messages)])
      (format "<|role>~a\n~a<turn|>\n" (car m) (cdr m))))
  (define text (string-append (apply string-append parts) "<|role>model\n"))
  (define ids (tokenize tok text #:add-special #f))
  ;; Prepend BOS token
  (values text (cons (tokenizer-bos-id tok) ids)))

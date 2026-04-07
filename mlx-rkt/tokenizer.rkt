#lang racket/base

;;; tokenizer.rkt — Pure Racket BPE tokenizer for Gemma 4
;;;
;;; Loads HuggingFace tokenizer.json and implements BPE encoding/decoding
;;; natively, with no Python dependency.
;;;
;;; Vocab: 262,144 tokens, 514,906 merge rules, byte_fallback enabled.

(require racket/string
         racket/path
         racket/port
         json)

(provide make-tokenizer
         tokenize
         detokenize
         format-chat-prompt
         tokenizer-eos-id
         tokenizer-bos-id)

;; ============================================================
;; Data structures
;; ============================================================

(struct tokenizer
  (vocab           ; hash: string → id
   id->token       ; vector: id → string (or #f)
   merges          ; hash: "left\0right" → rank (lower = higher priority)
   special-tokens  ; (listof (cons string id)), sorted longest-first
   byte-tokens     ; vector[256]: byte-value → token-id
   eos-id
   bos-id
   unk-id)
  #:transparent)

;; ============================================================
;; Loading
;; ============================================================

(define (make-tokenizer model-dir)
  (define json-path
    (build-path (if (path? model-dir) model-dir (string->path model-dir))
                "tokenizer.json"))
  (unless (file-exists? json-path)
    (error 'make-tokenizer "tokenizer.json not found in ~a" model-dir))

  (define data
    (call-with-input-file json-path
      (λ (in) (read-json in))))

  (define model (hash-ref data 'model))
  (define raw-vocab (hash-ref model 'vocab))
  (define raw-merges (hash-ref model 'merges))
  (define raw-added (hash-ref data 'added_tokens '()))

  ;; Build vocab hash and reverse vector
  (define-values (vocab id->tok-vec)
    (build-vocab raw-vocab))

  ;; Build merges hash
  (define merge-hash (build-merges raw-merges))

  ;; Build special tokens list (sorted longest first)
  (define specials (build-special-tokens raw-added))

  ;; Build byte fallback table
  (define byte-tok-vec (build-byte-tokens vocab))

  (tokenizer vocab id->tok-vec merge-hash specials byte-tok-vec
             1    ; eos-id
             2    ; bos-id
             3))  ; unk-id

(define (build-vocab raw-vocab)
  ;; raw-vocab is a hasheq: symbol -> integer (Racket's read-json uses symbols for keys)
  ;; Find max id for vector sizing
  (define max-id
    (for/fold ([mx 0]) ([(k v) (in-hash raw-vocab)])
      (max mx v)))
  (define vec (make-vector (add1 max-id) #f))
  (define vocab (make-hash))
  (for ([(sym tok-id) (in-hash raw-vocab)])
    (define tok-str (symbol->string sym))
    (hash-set! vocab tok-str tok-id)
    (vector-set! vec tok-id tok-str))
  (values vocab vec))

(define (build-merges raw-merges)
  ;; raw-merges is a list of 2-element lists: (list left right)
  ;; Build hash: "left\0right" → rank
  (define h (make-hash))
  (for ([pair (in-list raw-merges)]
        [rank (in-naturals)])
    (define left (car pair))
    (define right (cadr pair))
    (hash-set! h (string-append left "\0" right) rank))
  h)

(define (build-special-tokens raw-added)
  ;; raw-added is a list of hashes with 'id, 'content, 'special fields
  ;; Return (listof (cons content-string id)), sorted by descending length
  (define pairs
    (for/list ([t (in-list raw-added)]
               #:when (hash-ref t 'special #f))
      (cons (hash-ref t 'content) (hash-ref t 'id))))
  (sort pairs > #:key (λ (p) (string-length (car p)))))

(define (build-byte-tokens vocab)
  ;; Build vector[256] mapping byte value → token id for <0xHH>
  (define vec (make-vector 256 #f))
  (for ([b (in-range 256)])
    (define tok-str (format "<0x~a>" (byte->hex b)))
    (define id (hash-ref vocab tok-str #f))
    (when id (vector-set! vec b id)))
  vec)

(define (byte->hex b)
  (define s (number->string b 16))
  (if (< b 16)
      (string-append "0" (string-upcase s))
      (string-upcase s)))

;; ============================================================
;; Encoding
;; ============================================================

(define (tokenize tok text #:add-special [add-special #f])
  (if (string=? text "")
      (if add-special (list (tokenizer-bos-id tok)) '())
      (let ()
        (define segments (split-special-tokens text (tokenizer-special-tokens tok)))
        (define ids
          (apply append
            (for/list ([seg (in-list segments)])
              (if (eq? (car seg) 'special)
                  (list (cdr seg))
                  (bpe-encode-chunk (normalize-text (cdr seg))
                                    (tokenizer-vocab tok)
                                    (tokenizer-merges tok)
                                    (tokenizer-byte-tokens tok))))))
        (if add-special
            (cons (tokenizer-bos-id tok) ids)
            ids))))

;; Split text into segments: ('special . id) or ('text . string)
(define (split-special-tokens text specials)
  (if (null? specials)
      (list (cons 'text text))
      (let loop ([pos 0] [text-start 0] [segments '()])
        (cond
          [(>= pos (string-length text))
           ;; Emit trailing text if any
           (define final
             (if (< text-start pos)
                 (cons (cons 'text (substring text text-start pos)) segments)
                 segments))
           (reverse final)]
          [(find-special-at text pos specials)
           => (λ (match)
                (define tok-str (car match))
                (define tok-id (cdr match))
                ;; Emit text before this special token
                (define with-text
                  (if (< text-start pos)
                      (cons (cons 'text (substring text text-start pos)) segments)
                      segments))
                (define with-special
                  (cons (cons 'special tok-id) with-text))
                (loop (+ pos (string-length tok-str))
                      (+ pos (string-length tok-str))
                      with-special))]
          [else
           (loop (add1 pos) text-start segments)]))))

(define (find-special-at text pos specials)
  ;; Find first (longest) special token starting at pos
  (for/or ([sp (in-list specials)])
    (define s (car sp))
    (define len (string-length s))
    (and (<= (+ pos len) (string-length text))
         (string=? (substring text pos (+ pos len)) s)
         sp)))

(define (normalize-text text)
  (string-replace text " " "▁"))

;; Core BPE encoding for a normalized text chunk
(define (bpe-encode-chunk text vocab merges byte-tokens)
  (if (string=? text "")
      '()
      (let ()
        ;; Initialize: split into characters, handle byte fallback
        (define initial (char-to-initial-tokens text vocab byte-tokens))
        (if (null? initial)
            '()
            (let ()
              ;; Run BPE merge loop
              (define merged (bpe-merge-loop initial merges vocab))
              ;; Map to IDs
              (for/list ([tok-str (in-list merged)])
                (hash-ref vocab tok-str
                          (λ () (error 'bpe-encode "token not in vocab: ~a" tok-str)))))))))

;; Split text into initial BPE tokens (single chars or byte fallback)
(define (char-to-initial-tokens text vocab byte-tokens)
  (apply append
    (for/list ([ch (in-string text)])
      (define s (string ch))
      (if (hash-has-key? vocab s)
          (list s)
          ;; Byte fallback: encode char as UTF-8, map each byte
          (let ([bs (string->bytes/utf-8 s)])
            (for/list ([b (in-bytes bs)])
              (define tok-id (vector-ref byte-tokens b))
              (if tok-id
                  (format "<0x~a>" (byte->hex b))
                  (error 'char-to-initial-tokens
                         "byte fallback token missing for byte ~a" b))))))))

;; BPE merge loop using linked-list overlay on a vector
(define (bpe-merge-loop initial-tokens merges vocab)
  (define n (length initial-tokens))
  (if (<= n 1)
      initial-tokens
      (let ()
        ;; Mutable vectors for tokens, prev, next links
        (define tokens (list->vector initial-tokens))
        (define prev-link (make-vector n #f))
        (define next-link (make-vector n #f))
        ;; Initialize linked list
        (for ([i (in-range n)])
          (when (> i 0) (vector-set! prev-link i (sub1 i)))
          (when (< i (sub1 n)) (vector-set! next-link i (add1 i))))

        ;; Iterative merge
        (let merge-iter ()
          ;; Find the pair with lowest rank
          (define-values (best-rank best-i)
            (let scan ([i 0] [br +inf.0] [bi #f])
              (define ti (vector-ref tokens i))
              (define ni (vector-ref next-link i))
              (if (not ni)
                  (values br bi)
                  (let ()
                    (define tj (vector-ref tokens ni))
                    (define key (string-append ti "\0" tj))
                    (define rank (hash-ref merges key #f))
                    (if (and rank (< rank br))
                        (scan ni rank i)
                        (scan ni br bi))))))
          (if (not best-i)
              ;; No more merges — collect results
              (collect-tokens tokens next-link)
              (let ()
                ;; Merge all occurrences of the best pair
                (merge-all-pairs! tokens prev-link next-link merges best-rank)
                (merge-iter)))))))

;; Merge all adjacent pairs that have the given rank
(define (merge-all-pairs! tokens prev-link next-link merges target-rank)
  ;; Find the first active node
  (define start
    (let find-start ([i 0])
      (if (vector-ref tokens i) i
          (find-start (add1 i)))))
  (let loop ([i start])
    (define ni (vector-ref next-link i))
    (when ni
      (define ti (vector-ref tokens i))
      (define tj (vector-ref tokens ni))
      (define key (string-append ti "\0" tj))
      (define rank (hash-ref merges key #f))
      (if (and rank (= rank target-rank))
          ;; Merge: concat into i, remove ni
          (let ()
            (vector-set! tokens i (string-append ti tj))
            (vector-set! tokens ni #f)
            (define nni (vector-ref next-link ni))
            (vector-set! next-link i nni)
            (when nni (vector-set! prev-link nni i))
            ;; Don't advance i — the new merged token might form a new pair
            ;; with the same rank (unlikely but possible), but we only merge
            ;; the target rank, so re-check from i
            (loop i))
          ;; No merge at this position, advance
          (loop ni)))))

;; Collect active tokens from linked list
(define (collect-tokens tokens next-link)
  ;; Find first active node
  (define start
    (for/or ([i (in-range (vector-length tokens))])
      (and (vector-ref tokens i) i)))
  (if (not start)
      '()
      (let loop ([i start] [acc '()])
        (define tok (vector-ref tokens i))
        (define ni (vector-ref next-link i))
        (if ni
            (loop ni (cons tok acc))
            (reverse (cons tok acc))))))

;; ============================================================
;; Decoding
;; ============================================================

(define (detokenize tok ids)
  (define id->tok (tokenizer-id->token tok))
  (define max-id (sub1 (vector-length id->tok)))
  ;; Map ids to token strings
  (define raw-strings
    (for/list ([id (in-list ids)])
      (if (and (>= id 0) (<= id max-id))
          (or (vector-ref id->tok id) "")
          "")))
  ;; Decode: Replace ▁→space, ByteFallback, Fuse
  (decode-token-strings raw-strings))

(define (decode-token-strings strs)
  ;; 1. Replace ▁ → space in each string
  ;; 2. Collect byte fallback runs, decode as UTF-8
  ;; 3. Fuse everything
  (define out (open-output-string))
  (define byte-buf '()) ; accumulated byte values (reversed)

  (define (flush-bytes!)
    (when (pair? byte-buf)
      (define bs (list->bytes (reverse byte-buf)))
      (write-string (bytes->string/utf-8 bs #\?) out)
      (set! byte-buf '())))

  (for ([s (in-list strs)])
    (define byte-val (parse-byte-token s))
    (if byte-val
        (set! byte-buf (cons byte-val byte-buf))
        (let ()
          (flush-bytes!)
          (write-string (string-replace s "▁" " ") out))))

  (flush-bytes!)
  (get-output-string out))

(define (parse-byte-token s)
  ;; Parse "<0xHH>" → byte value, or #f
  (and (= (string-length s) 6)
       (char=? (string-ref s 0) #\<)
       (char=? (string-ref s 1) #\0)
       (char=? (string-ref s 2) #\x)
       (char=? (string-ref s 5) #\>)
       (let ([hex (substring s 3 5)])
         (define v (string->number hex 16))
         (and v (>= v 0) (<= v 255) v))))

;; ============================================================
;; Chat template
;; ============================================================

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

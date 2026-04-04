#lang racket/base

(require racket/list
         "mlx.rkt"
         "mlx-c-ffi.rkt"
         ffi/unsafe)

(displayln "=== Safetensors loading test ===")

(define safetensors-path
  "/Users/cutiedeng/Y2026/M04/D04/gemma-4-31b.test/gemma-4-31b-6bit/model-00001-of-00005.safetensors")

(printf "Loading: ~a\n" safetensors-path)

(define weights (mx-load-safetensors safetensors-path))

(define keys (sort (hash-keys weights) string<?))
(printf "Number of keys: ~a\n" (length keys))

(displayln "\nFirst 10 weight names, shapes, and dtypes:")
(for ([k (in-list keys)]
      [i (in-range 10)])
  (define arr (hash-ref weights k))
  (printf "  ~a: shape=~a dtype=~a\n" k (mx-shape arr) (mx-dtype arr)))

(when (> (length keys) 10)
  (displayln "\nLast 5 weight names:")
  (for ([k (in-list (take-right keys 5))])
    (define arr (hash-ref weights k))
    (printf "  ~a: shape=~a dtype=~a\n" k (mx-shape arr) (mx-dtype arr))))

(mx-memory-info)

(displayln "=== Safetensors test passed ===")

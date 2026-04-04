#lang racket/base

(require "mlx.rkt"
         "mlx-c-ffi.rkt")

(displayln "=== MLX-Racket smoke test ===")

;; Check Metal
(printf "Metal available: ~a\n" (mlx_metal_is_available))

;; Scalar
(define a (mx-from-float 3.0))
(define b (mx-from-float 4.0))
(define c (mx+ a b))
(printf "3 + 4 = ~a\n" (mx-item-float c))

;; Matmul
(define x (mx-array '(1.0 2.0 3.0 4.0) '(2 2)))
(define y (mx-array '(5.0 6.0 7.0 8.0) '(2 2)))
(define z (mx-matmul x y))
(printf "matmul shape: ~a\n" (mx-shape z))
(printf "matmul result: ~a\n" (mx-print z))

;; RMS norm
(define v (mx-array '(1.0 2.0 3.0 4.0) '(1 4)))
(define normed (mx-rms-norm v #f 1e-6))
(printf "rms_norm([1,2,3,4]): ~a\n" (mx-print normed))

;; Reshape + transpose
(define m (mx-array '(1.0 2.0 3.0 4.0 5.0 6.0) '(2 3)))
(define mt (mx-transpose m '(1 0)))
(printf "transpose shape: ~a\n" (mx-shape mt))

;; tanh
(define t (mx-tanh (mx-from-float 1.0)))
(printf "tanh(1.0) = ~a\n" (mx-item-float t))

;; Memory
(mx-memory-info)

(displayln "=== All basic tests passed ===")

#lang racket/base
(require ffi/unsafe ffi/unsafe/define)

(define libmlxc (ffi-lib "/opt/homebrew/lib/libmlxc"))
(define-ffi-definer define-mlx libmlxc)

;; mlx_metal_is_available: int mlx_metal_is_available(bool* res)
(define-mlx mlx_metal_is_available (_fun _pointer -> _int))

(define metal-buf (malloc _stdbool))
(mlx_metal_is_available metal-buf)
(printf "Metal: ~a\n" (ptr-ref metal-buf _stdbool))

;; Create a scalar float: mlx_array mlx_array_new_float(float val) -> returns struct {void*}
(define-mlx mlx_array_new_float (_fun _float -> _pointer))
;; int mlx_array_eval(mlx_array arr)
(define-mlx mlx_array_eval (_fun _pointer -> _int))
;; int mlx_array_item_float32(float* res, const mlx_array arr)
(define-mlx mlx_array_item_float32 (_fun _pointer _pointer -> _int))
;; int mlx_array_free(mlx_array arr)
(define-mlx mlx_array_free (_fun _pointer -> _int))

(define a (mlx_array_new_float 42.0))
(printf "array handle: ~a\n" a)
(mlx_array_eval a)
(define buf (malloc _float))
(mlx_array_item_float32 buf a)
(printf "scalar: ~a\n" (ptr-ref buf _float))
(mlx_array_free a)

(displayln "done")

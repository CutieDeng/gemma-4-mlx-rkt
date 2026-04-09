#lang racket/base

(require ffi/unsafe
         ffi/unsafe/define
         racket/string)

(provide (all-defined-out))

;; ============================================================
;; Load libmlxc — path is configurable via *libmlxc-path* parameter
;; ============================================================
;;
;; Path resolution order:
;;   1. --libmlxc-path CLI flag (scanned from argv below)
;;   2. MLX_LIBMLXC_PATH environment variable
;;   3. default: /opt/homebrew/lib/libmlxc
;;
;; The argv pre-scan happens HERE (in the FFI module body) rather than
;; in server.rkt because in Racket, required modules run their bodies
;; before the requiring module's top-level expressions execute. So any
;; putenv in server.rkt would run too late.

(define (pre-scan-libmlxc-argv!)
  (define argv (current-command-line-arguments))
  (define n (vector-length argv))
  (let loop ([i 0])
    (cond
      [(>= i n) (void)]
      [(and (string=? (vector-ref argv i) "--libmlxc-path")
            (< (add1 i) n))
       (putenv "MLX_LIBMLXC_PATH" (vector-ref argv (add1 i)))]
      [else (loop (add1 i))])
  ) ;; let loop
) ;; pre-scan-libmlxc-argv!

(pre-scan-libmlxc-argv!)

(define *libmlxc-path*
  (make-parameter
   (or (getenv "MLX_LIBMLXC_PATH")
       "/opt/homebrew/lib/libmlxc")
  ) ;; make-parameter
) ;; *libmlxc-path*

(define libmlxc
  (with-handlers
    ([exn:fail?
      (λ (e)
        (define path (*libmlxc-path*))
        (fprintf (current-error-port)
                 "\n[FATAL] Cannot load libmlxc from ~a\n" path)
        (fprintf (current-error-port)
                 "  Error: ~a\n" (exn-message e))
        (fprintf (current-error-port)
                 "  Possible fixes:\n")
        (fprintf (current-error-port)
                 "    1. Install mlx-c:  pip install mlx  (includes libmlxc)\n")
        (fprintf (current-error-port)
                 "    2. Build from source:  https://github.com/ml-explore/mlx-c\n")
        (fprintf (current-error-port)
                 "    3. Set path:  MLX_LIBMLXC_PATH=/path/to/libmlxc racket ...\n")
        (fprintf (current-error-port)
                 "    4. Pass to server:  --libmlxc-path /path/to/libmlxc\n\n")
        (raise e)
      )])
    (ffi-lib (*libmlxc-path*))
  ) ;; with-handlers
) ;; libmlxc

(define-ffi-definer define-mlx libmlxc)

;; ============================================================
;; Interface probe — verify critical symbols exist at load time
;; ============================================================
;; Rather than crashing deep in inference with an opaque FFI error,
;; check a few sentinel symbols up front.

(define (check-mlx-interface!)
  (define sentinels
    '("mlx_metal_is_available"
      "mlx_array_new"
      "mlx_stream_free"
      "mlx_load_safetensors"))
  (define missing
    (for/list ([sym (in-list sentinels)]
               #:when (not (ffi-obj-ref sym libmlxc (λ () #f))))
      sym
    ) ;; for/list
  ) ;; missing
  (cond
    [(null? missing)
     (fprintf (current-error-port)
              "[INFO] libmlxc loaded from ~a — interface OK\n"
              (*libmlxc-path*))]
    [else
     (fprintf (current-error-port)
              "[WARN] libmlxc missing symbols: ~a\n"
              (string-join missing ", "))
     (fprintf (current-error-port)
              "  Your libmlxc may be outdated or incompatible.\n")
     (fprintf (current-error-port)
              "  Expected: mlx-c compatible with mlx >= 0.20\n")]
  ) ;; cond
) ;; check-mlx-interface!

;; ============================================================
;; Handle types — all mlx-c handles are struct { void* ctx; }
;;
;; On ARM64 macOS, a single-field struct containing one pointer
;; is passed/returned in a register, identical to a bare pointer.
;; So we can use _pointer for these types.
;; ============================================================

(define _mlx-handle _pointer)

;; ============================================================
;; Iterator type — struct { void* ctx; void* map_ctx; }
;; This is 16 bytes (two pointers) and needs a real cstruct.
;; ============================================================

(define-cstruct _mlx-map-iter
  ([ctx _pointer]
   [map-ctx _pointer]))

;; ============================================================
;; Dtype enum — must match MLX_BOOL=0 ... MLX_COMPLEX64=13
;; ============================================================

(define _mlx-dtype
  (_enum '(bool
           uint8 uint16 uint32 uint64
           int8 int16 int32 int64
           float16 float32 float64
           bfloat16 complex64)))

;; ============================================================
;; Optional types — C uses _Bool (1 byte), not int
;; ============================================================

(define-cstruct _mlx-optional-float
  ([value _float]
   [has-value _stdbool]))

(define-cstruct _mlx-optional-int
  ([value _int]
   [has-value _stdbool]))

(define-cstruct _mlx-optional-dtype
  ([value _int]   ; mlx_dtype is an enum (int-sized)
   [has-value _stdbool]))

(define (make-optional-float v)
  (if v
      (make-mlx-optional-float (exact->inexact v) #t)
      (make-mlx-optional-float 0.0 #f)))

(define (make-optional-int v)
  (if v
      (make-mlx-optional-int v #t)
      (make-mlx-optional-int 0 #f)))

(define (make-optional-dtype v)
  (if v
      (make-mlx-optional-dtype v #t)
      (make-mlx-optional-dtype 0 #f)))

;; ============================================================
;; Metal
;; ============================================================

;; int mlx_metal_is_available(bool* res)
(define-mlx mlx_metal_is_available_raw
  (_fun _pointer -> _int)
  #:c-id mlx_metal_is_available)

(define (mlx_metal_is_available)
  (define buf (malloc _stdbool))
  (mlx_metal_is_available_raw buf)
  (ptr-ref buf _stdbool))

;; ============================================================
;; String
;; ============================================================

;; mlx_string mlx_string_new(void)
(define-mlx mlx_string_new
  (_fun -> _mlx-handle))

;; int mlx_string_free(mlx_string str)
(define-mlx mlx_string_free
  (_fun _mlx-handle -> _int))

;; const char* mlx_string_data(mlx_string str)
(define-mlx mlx_string_data
  (_fun _mlx-handle -> _string))

;; ============================================================
;; Stream & Device
;; ============================================================

;; mlx_stream mlx_default_cpu_stream_new(void)
(define-mlx mlx_default_cpu_stream_new
  (_fun -> _mlx-handle))

;; mlx_stream mlx_default_gpu_stream_new(void)
(define-mlx mlx_default_gpu_stream_new
  (_fun -> _mlx-handle))

;; int mlx_stream_free(mlx_stream stream)
(define-mlx mlx_stream_free
  (_fun _mlx-handle -> _int))

;; mlx_device mlx_device_new_type(mlx_device_type type, int index)
;; mlx_device_type is an enum {MLX_CPU=0, MLX_GPU=1}
(define-mlx mlx_device_new_type
  (_fun _int _int -> _mlx-handle))

;; int mlx_device_free(mlx_device dev)
(define-mlx mlx_device_free
  (_fun _mlx-handle -> _int))

;; int mlx_set_default_device(mlx_device dev)
(define-mlx mlx_set_default_device
  (_fun _mlx-handle -> _int))

(define MLX_CPU 0)
(define MLX_GPU 1)

;; ============================================================
;; Array — core type
;; ============================================================

;; mlx_array mlx_array_new(void)
(define-mlx mlx_array_new
  (_fun -> _mlx-handle))

;; int mlx_array_free(mlx_array arr)
(define-mlx mlx_array_free
  (_fun _mlx-handle -> _int))

;; mlx_array mlx_array_new_int(int val)
(define-mlx mlx_array_new_int
  (_fun _int -> _mlx-handle))

;; mlx_array mlx_array_new_float(float val)
(define-mlx mlx_array_new_float
  (_fun _float -> _mlx-handle))

;; mlx_array mlx_array_new_bool(bool val)
(define-mlx mlx_array_new_bool
  (_fun _stdbool -> _mlx-handle))

;; mlx_array mlx_array_new_data(const void* data, const int* shape, int dim, mlx_dtype dtype)
(define-mlx mlx_array_new_data
  (_fun _pointer        ; data buffer
        _pointer        ; shape (int*)
        _int            ; ndim
        _mlx-dtype      ; dtype
        -> _mlx-handle))

;; int mlx_array_eval(mlx_array arr)
(define-mlx mlx_array_eval
  (_fun _mlx-handle -> _int))

;; const int* mlx_array_shape(const mlx_array arr)
(define-mlx mlx_array_shape
  (_fun _mlx-handle -> _pointer))

;; size_t mlx_array_ndim(const mlx_array arr)
(define-mlx mlx_array_ndim
  (_fun _mlx-handle -> _size))

;; size_t mlx_array_size(const mlx_array arr)
(define-mlx mlx_array_size
  (_fun _mlx-handle -> _size))

;; size_t mlx_array_nbytes(const mlx_array arr)
(define-mlx mlx_array_nbytes
  (_fun _mlx-handle -> _size))

;; mlx_dtype mlx_array_dtype(const mlx_array arr)
(define-mlx mlx_array_dtype
  (_fun _mlx-handle -> _mlx-dtype))

;; int mlx_array_dim(const mlx_array arr, int dim)
(define-mlx mlx_array_dim
  (_fun _mlx-handle _int -> _int))

;; size_t mlx_array_itemsize(const mlx_array arr)
(define-mlx mlx_array_itemsize
  (_fun _mlx-handle -> _size))

;; Scalar access: int mlx_array_item_float32(float* res, const mlx_array arr)
(define-mlx mlx_array_item_float32
  (_fun _pointer _mlx-handle -> _int))

;; int mlx_array_item_int32(int32_t* res, const mlx_array arr)
(define-mlx mlx_array_item_int32
  (_fun _pointer _mlx-handle -> _int))

;; int mlx_array_item_bool(bool* res, const mlx_array arr)
(define-mlx mlx_array_item_bool
  (_fun _pointer _mlx-handle -> _int))

;; Data pointer access
(define-mlx mlx_array_data_float32
  (_fun _mlx-handle -> _pointer))

(define-mlx mlx_array_data_int32
  (_fun _mlx-handle -> _pointer))

(define-mlx mlx_array_data_uint32
  (_fun _mlx-handle -> _pointer))

;; int mlx_array_tostring(mlx_string* str, const mlx_array arr)
;; mlx_string* is a pointer to the struct {void*}, i.e. a void**
(define-mlx mlx_array_tostring
  (_fun _pointer _mlx-handle -> _int))

;; ============================================================
;; Vector<array>
;; ============================================================

(define-mlx mlx_vector_array_new
  (_fun -> _mlx-handle))

(define-mlx mlx_vector_array_free
  (_fun _mlx-handle -> _int))

(define-mlx mlx_vector_array_size
  (_fun _mlx-handle -> _size))

;; int mlx_vector_array_get(mlx_array* res, const mlx_vector_array vec, size_t idx)
(define-mlx mlx_vector_array_get
  (_fun _pointer _mlx-handle _size -> _int))

;; int mlx_vector_array_append_value(mlx_vector_array vec, const mlx_array val)
(define-mlx mlx_vector_array_append_value
  (_fun _mlx-handle _mlx-handle -> _int))

;; ============================================================
;; Map<string, array>
;; ============================================================

(define-mlx mlx_map_string_to_array_new
  (_fun -> _mlx-handle))

(define-mlx mlx_map_string_to_array_free
  (_fun _mlx-handle -> _int))

;; mlx_map_string_to_array_iterator is struct { void* ctx; void* map_ctx; }
;; Returns by value — 16 bytes in x0+x1 on ARM64
(define-mlx mlx_map_string_to_array_iterator_new
  (_fun _mlx-handle -> _mlx-map-iter))

;; int mlx_map_string_to_array_iterator_next(const char** key, mlx_array* value, iterator it)
(define-mlx mlx_map_string_to_array_iterator_next
  (_fun _pointer        ; const char** key_out
        _pointer        ; mlx_array* val_out (pointer to void* ctx)
        _mlx-map-iter   ; iterator passed by value (16 bytes)
        -> _int))

(define-mlx mlx_map_string_to_array_iterator_free
  (_fun _mlx-map-iter -> _int))

;; int mlx_map_string_to_array_get(mlx_array* value, const mlx_map_string_to_array map, const char* key)
(define-mlx mlx_map_string_to_array_get
  (_fun _pointer _mlx-handle _string -> _int))

;; ============================================================
;; Map<string, string>
;; ============================================================

(define-mlx mlx_map_string_to_string_new
  (_fun -> _mlx-handle))

(define-mlx mlx_map_string_to_string_free
  (_fun _mlx-handle -> _int))

;; ============================================================
;; I/O — load safetensors
;; ============================================================

;; int mlx_load_safetensors(mlx_map_string_to_array* res_0,
;;                          mlx_map_string_to_string* res_1,
;;                          const char* file,
;;                          const mlx_stream s)
(define-mlx mlx_load_safetensors
  (_fun _pointer        ; mlx_map_string_to_array* res_0
        _pointer        ; mlx_map_string_to_string* res_1
        _string         ; filename
        _mlx-handle     ; stream
        -> _int))

;; ============================================================
;; Eval
;; ============================================================

;; int mlx_eval(const mlx_vector_array outputs)
(define-mlx mlx_eval
  (_fun _mlx-handle -> _int))

;; ============================================================
;; Core ops
;; ============================================================

;; Binary ops: int mlx_op(mlx_array* res, mlx_array a, mlx_array b, mlx_stream s)
(define-syntax-rule (define-binary-op name cname)
  (define-mlx name
    (_fun _pointer _mlx-handle _mlx-handle _mlx-handle -> _int)
    #:c-id cname))

(define-binary-op mlx_add* mlx_add)
(define-binary-op mlx_subtract* mlx_subtract)
(define-binary-op mlx_multiply* mlx_multiply)
(define-binary-op mlx_divide* mlx_divide)
(define-binary-op mlx_matmul* mlx_matmul)
(define-binary-op mlx_maximum* mlx_maximum)
(define-binary-op mlx_minimum* mlx_minimum)
(define-binary-op mlx_equal* mlx_equal)

;; where: int mlx_where(mlx_array* res, mlx_array cond, mlx_array x, mlx_array y, mlx_stream s)
(define-mlx mlx_where*
  (_fun _pointer _mlx-handle _mlx-handle _mlx-handle _mlx-handle -> _int)
  #:c-id mlx_where)

;; Unary ops: int mlx_op(mlx_array* res, mlx_array a, mlx_stream s)
(define-syntax-rule (define-unary-op name cname)
  (define-mlx name
    (_fun _pointer _mlx-handle _mlx-handle -> _int)
    #:c-id cname))

(define-unary-op mlx_exp* mlx_exp)
(define-unary-op mlx_log* mlx_log)
(define-unary-op mlx_sqrt* mlx_sqrt)
(define-unary-op mlx_rsqrt* mlx_rsqrt)
(define-unary-op mlx_abs* mlx_abs)
(define-unary-op mlx_negative* mlx_negative)
(define-unary-op mlx_sigmoid* mlx_sigmoid)
(define-unary-op mlx_tanh* mlx_tanh)
(define-unary-op mlx_sin* mlx_sin)
(define-unary-op mlx_cos* mlx_cos)
(define-unary-op mlx_square* mlx_square)
(define-unary-op mlx_reciprocal* mlx_reciprocal)
(define-unary-op mlx_logical_not* mlx_logical_not)

;; reshape: int mlx_reshape(mlx_array* res, mlx_array a, const int* shape, size_t shape_num, mlx_stream s)
(define-mlx mlx_reshape*
  (_fun _pointer _mlx-handle _pointer _size _mlx-handle -> _int)
  #:c-id mlx_reshape)

;; transpose with axes: int mlx_transpose_axes(mlx_array* res, mlx_array a, const int* axes, size_t axes_num, mlx_stream s)
(define-mlx mlx_transpose_axes*
  (_fun _pointer _mlx-handle _pointer _size _mlx-handle -> _int)
  #:c-id mlx_transpose_axes)

;; transpose (all dims reversed): int mlx_transpose(mlx_array* res, mlx_array a, mlx_stream s)
(define-mlx mlx_transpose*
  (_fun _pointer _mlx-handle _mlx-handle -> _int)
  #:c-id mlx_transpose)

;; astype: int mlx_astype(mlx_array* res, mlx_array a, mlx_dtype dtype, mlx_stream s)
(define-mlx mlx_astype*
  (_fun _pointer _mlx-handle _mlx-dtype _mlx-handle -> _int)
  #:c-id mlx_astype)

;; expand_dims: int mlx_expand_dims(mlx_array* res, mlx_array a, int axis, mlx_stream s)
(define-mlx mlx_expand_dims*
  (_fun _pointer _mlx-handle _int _mlx-handle -> _int)
  #:c-id mlx_expand_dims)

;; squeeze: int mlx_squeeze_axis(mlx_array* res, mlx_array a, int axis, mlx_stream s)
(define-mlx mlx_squeeze_axis*
  (_fun _pointer _mlx-handle _int _mlx-handle -> _int)
  #:c-id mlx_squeeze_axis)

;; broadcast_to: int mlx_broadcast_to(mlx_array* res, mlx_array a, const int* shape, size_t shape_num, mlx_stream s)
(define-mlx mlx_broadcast_to*
  (_fun _pointer _mlx-handle _pointer _size _mlx-handle -> _int)
  #:c-id mlx_broadcast_to)

;; concatenate: int mlx_concatenate_axis(mlx_array* res, mlx_vector_array arrays, int axis, mlx_stream s)
(define-mlx mlx_concatenate_axis*
  (_fun _pointer _mlx-handle _int _mlx-handle -> _int)
  #:c-id mlx_concatenate_axis)

;; softmax: int mlx_softmax_axis(mlx_array* res, mlx_array a, int axis, bool precise, mlx_stream s)
(define-mlx mlx_softmax_axis*
  (_fun _pointer _mlx-handle _int _stdbool _mlx-handle -> _int)
  #:c-id mlx_softmax_axis)

;; int mlx_softmax(mlx_array* res, mlx_array a, bool precise, mlx_stream s)
(define-mlx mlx_softmax*
  (_fun _pointer _mlx-handle _stdbool _mlx-handle -> _int)
  #:c-id mlx_softmax)

;; take: int mlx_take_axis(mlx_array* res, mlx_array a, mlx_array indices, int axis, mlx_stream s)
(define-mlx mlx_take*
  (_fun _pointer _mlx-handle _mlx-handle _int _mlx-handle -> _int)
  #:c-id mlx_take_axis)

;; int mlx_take_along_axis(mlx_array* res, mlx_array a, mlx_array indices, int axis, mlx_stream s)
(define-mlx mlx_take_along_axis*
  (_fun _pointer _mlx-handle _mlx-handle _int _mlx-handle -> _int)
  #:c-id mlx_take_along_axis)

;; gather_single: int mlx_gather_single(mlx_array* res, mlx_array a, mlx_array indices,
;;                                       int axis, const int* slice_sizes, size_t slice_sizes_num, mlx_stream s)
(define-mlx mlx_gather_single*
  (_fun _pointer _mlx-handle _mlx-handle _int _pointer _size _mlx-handle -> _int)
  #:c-id mlx_gather_single)

;; slice: int mlx_slice(mlx_array* res, mlx_array a,
;;                       const int* start, size_t start_num,
;;                       const int* stop, size_t stop_num,
;;                       const int* strides, size_t strides_num,
;;                       mlx_stream s)
(define-mlx mlx_slice*
  (_fun _pointer _mlx-handle
        _pointer _size  ; start
        _pointer _size  ; stop
        _pointer _size  ; strides
        _mlx-handle -> _int)
  #:c-id mlx_slice)

;; arange: int mlx_arange(mlx_array* res, double start, double stop, double step, mlx_dtype dtype, mlx_stream s)
(define-mlx mlx_arange*
  (_fun _pointer _double _double _double _mlx-dtype _mlx-handle -> _int)
  #:c-id mlx_arange)

;; full: int mlx_full(mlx_array* res, const int* shape, size_t shape_num, mlx_array vals, mlx_dtype dtype, mlx_stream s)
(define-mlx mlx_full*
  (_fun _pointer _pointer _size _mlx-handle _mlx-dtype _mlx-handle -> _int)
  #:c-id mlx_full)

;; zeros: int mlx_zeros(mlx_array* res, const int* shape, size_t shape_num, mlx_dtype dtype, mlx_stream s)
(define-mlx mlx_zeros*
  (_fun _pointer _pointer _size _mlx-dtype _mlx-handle -> _int)
  #:c-id mlx_zeros)

;; ones: int mlx_ones(mlx_array* res, const int* shape, size_t shape_num, mlx_dtype dtype, mlx_stream s)
(define-mlx mlx_ones*
  (_fun _pointer _pointer _size _mlx-dtype _mlx-handle -> _int)
  #:c-id mlx_ones)

;; sum: int mlx_sum_axis(mlx_array* res, mlx_array a, int axis, bool keepdims, mlx_stream s)
(define-mlx mlx_sum_axis*
  (_fun _pointer _mlx-handle _int _stdbool _mlx-handle -> _int)
  #:c-id mlx_sum_axis)

;; int mlx_sum(mlx_array* res, mlx_array a, bool keepdims, mlx_stream s)
(define-mlx mlx_sum*
  (_fun _pointer _mlx-handle _stdbool _mlx-handle -> _int)
  #:c-id mlx_sum)

;; argmax: int mlx_argmax_axis(mlx_array* res, mlx_array a, int axis, bool keepdims, mlx_stream s)
(define-mlx mlx_argmax_axis*
  (_fun _pointer _mlx-handle _int _stdbool _mlx-handle -> _int)
  #:c-id mlx_argmax_axis)

;; argpartition: int mlx_argpartition_axis(mlx_array* res, mlx_array a, int kth, int axis, mlx_stream s)
(define-mlx mlx_argpartition_axis*
  (_fun _pointer _mlx-handle _int _int _mlx-handle -> _int)
  #:c-id mlx_argpartition_axis)

;; cumsum: int mlx_cumsum(mlx_array* res, mlx_array a, int axis, bool reverse, bool inclusive, mlx_stream s)
(define-mlx mlx_cumsum*
  (_fun _pointer _mlx-handle _int _stdbool _stdbool _mlx-handle -> _int)
  #:c-id mlx_cumsum)

;; ============================================================
;; Quantized ops
;; ============================================================

;; int mlx_quantized_matmul(mlx_array* res, mlx_array x, mlx_array w,
;;     mlx_array scales, mlx_array biases, bool transpose,
;;     mlx_optional_int group_size, mlx_optional_int bits,
;;     const char* mode, mlx_stream s)
(define-mlx mlx_quantized_matmul*
  (_fun _pointer        ; res
        _mlx-handle     ; x
        _mlx-handle     ; w (quantized weights)
        _mlx-handle     ; scales
        _mlx-handle     ; biases
        _stdbool        ; transpose
        _mlx-optional-int ; group_size
        _mlx-optional-int ; bits
        _string         ; mode
        _mlx-handle     ; stream
        -> _int)
  #:c-id mlx_quantized_matmul)

;; int mlx_dequantize(mlx_array* res, mlx_array w, mlx_array scales, mlx_array biases,
;;     mlx_optional_int group_size, mlx_optional_int bits, const char* mode,
;;     mlx_array global_scale, mlx_optional_dtype dtype, mlx_stream s)
(define-mlx mlx_dequantize*
  (_fun _pointer _mlx-handle _mlx-handle _mlx-handle
        _mlx-optional-int _mlx-optional-int
        _string          ; mode
        _mlx-handle      ; global_scale (may be null)
        _mlx-optional-dtype  ; dtype
        _mlx-handle -> _int)
  #:c-id mlx_dequantize)

;; int mlx_quantize(mlx_vector_array* res, mlx_array w,
;;     mlx_optional_int group_size, mlx_optional_int bits, const char* mode,
;;     mlx_array global_scale, mlx_stream s)
(define-mlx mlx_quantize*
  (_fun _pointer             ; res (mlx_vector_array handle — written by callee)
        _mlx-handle          ; w
        _mlx-optional-int    ; group_size
        _mlx-optional-int    ; bits
        _string              ; mode
        _mlx-handle          ; global_scale (may be null)
        _mlx-handle          ; stream
        -> _int)
  #:c-id mlx_quantize)

;; ============================================================
;; Fast ops
;; ============================================================

;; int mlx_fast_rms_norm(mlx_array* res, mlx_array x, mlx_array weight, float eps, mlx_stream s)
(define-mlx mlx_fast_rms_norm*
  (_fun _pointer        ; res
        _mlx-handle     ; x
        _mlx-handle     ; weight (may be null/empty)
        _float          ; eps
        _mlx-handle     ; stream
        -> _int)
  #:c-id mlx_fast_rms_norm)

;; int mlx_fast_rope(mlx_array* res, mlx_array x, int dims, bool traditional,
;;     mlx_optional_float base, float scale, int offset,
;;     mlx_array freqs, mlx_stream s)
(define-mlx mlx_fast_rope*
  (_fun _pointer        ; res
        _mlx-handle     ; x
        _int            ; dims
        _stdbool        ; traditional
        _mlx-optional-float ; base
        _float          ; scale
        _int            ; offset
        _mlx-handle     ; freqs (may be null)
        _mlx-handle     ; stream
        -> _int)
  #:c-id mlx_fast_rope)

;; int mlx_fast_scaled_dot_product_attention(mlx_array* res,
;;     mlx_array queries, mlx_array keys, mlx_array values,
;;     float scale, const char* mask_mode, mlx_array mask_arr,
;;     mlx_array sinks, mlx_stream s)
(define-mlx mlx_fast_scaled_dot_product_attention*
  (_fun _pointer        ; res
        _mlx-handle     ; queries
        _mlx-handle     ; keys
        _mlx-handle     ; values
        _float          ; scale
        _string         ; mask_mode
        _mlx-handle     ; mask_arr (may be null)
        _mlx-handle     ; sinks (may be null)
        _mlx-handle     ; stream
        -> _int)
  #:c-id mlx_fast_scaled_dot_product_attention)

;; ============================================================
;; Memory management
;; ============================================================

;; int mlx_get_active_memory(size_t* res)
(define-mlx mlx_get_active_memory_raw
  (_fun _pointer -> _int)
  #:c-id mlx_get_active_memory)

(define (mlx_get_active_memory)
  (define buf (malloc _size))
  (mlx_get_active_memory_raw buf)
  (ptr-ref buf _size))

;; int mlx_get_peak_memory(size_t* res)
(define-mlx mlx_get_peak_memory_raw
  (_fun _pointer -> _int)
  #:c-id mlx_get_peak_memory)

(define (mlx_get_peak_memory)
  (define buf (malloc _size))
  (mlx_get_peak_memory_raw buf)
  (ptr-ref buf _size))

;; int mlx_clear_cache(void)
(define-mlx mlx_clear_cache
  (_fun -> _int))

;; int mlx_reset_peak_memory(void)
(define-mlx mlx_reset_peak_memory
  (_fun -> _int))

;; ============================================================
;; Closure
;; ============================================================

;; mlx_closure mlx_closure_new_func(int (*fun)(mlx_vector_array*, const mlx_vector_array))
(define-mlx mlx_closure_new_func
  (_fun (_fun _pointer _mlx-handle -> _int)
        -> _mlx-handle))

;; int mlx_closure_apply(mlx_vector_array* res, mlx_closure cls, const mlx_vector_array input)
(define-mlx mlx_closure_apply
  (_fun _pointer _mlx-handle _mlx-handle -> _int))

;; int mlx_closure_free(mlx_closure cls)
(define-mlx mlx_closure_free
  (_fun _mlx-handle -> _int))

;; ============================================================
;; Compile
;; ============================================================

;; int mlx_compile(mlx_closure* res, const mlx_closure fun, bool shapeless)
(define-mlx mlx_compile*
  (_fun _pointer _mlx-handle _stdbool -> _int)
  #:c-id mlx_compile)

;; ============================================================
;; RoPE with dynamic (array) offset
;; ============================================================

;; int mlx_fast_rope_dynamic(mlx_array* res, mlx_array x, int dims, bool traditional,
;;     mlx_optional_float base, float scale, mlx_array offset, mlx_array freqs, mlx_stream s)
(define-mlx mlx_fast_rope_dynamic*
  (_fun _pointer        ; res
        _mlx-handle     ; x
        _int            ; dims
        _stdbool        ; traditional
        _mlx-optional-float ; base
        _float          ; scale
        _mlx-handle     ; offset (mlx_array)
        _mlx-handle     ; freqs (may be null)
        _mlx-handle     ; stream
        -> _int)
  #:c-id mlx_fast_rope_dynamic)

;; ============================================================
;; Slice update (in-place write into pre-allocated buffer)
;; ============================================================

;; int mlx_slice_update(mlx_array* res, mlx_array src, mlx_array update,
;;     const int* start, size_t start_num,
;;     const int* stop, size_t stop_num,
;;     const int* strides, size_t strides_num, mlx_stream s)
(define-mlx mlx_slice_update*
  (_fun _pointer _mlx-handle _mlx-handle
        _pointer _size  ; start
        _pointer _size  ; stop
        _pointer _size  ; strides
        _mlx-handle -> _int)
  #:c-id mlx_slice_update)

;; ============================================================
;; Random
;; ============================================================

;; int mlx_random_key(mlx_array* res, uint64_t seed)
(define-mlx mlx_random_key*
  (_fun _pointer _uint64 -> _int)
  #:c-id mlx_random_key)

;; int mlx_random_categorical(mlx_array* res, mlx_array logits, int axis,
;;     mlx_array key /* may be null */, mlx_stream s)
(define-mlx mlx_random_categorical*
  (_fun _pointer _mlx-handle _int _mlx-handle _mlx-handle -> _int)
  #:c-id mlx_random_categorical)

;; int mlx_random_seed(uint64_t seed)
(define-mlx mlx_random_seed
  (_fun _uint64 -> _int))

;; ============================================================
;; Async eval
;; ============================================================

;; int mlx_async_eval(const mlx_vector_array outputs)
(define-mlx mlx_async_eval
  (_fun _mlx-handle -> _int))

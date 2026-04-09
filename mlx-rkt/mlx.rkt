#lang racket/base

;;; mlx.rkt — Ergonomic Racket interface to MLX
;;;
;;; Wraps the raw C FFI into idiomatic Racket.
;;; All arrays are automatically freed via will executors.

(require racket/match
         racket/list
         ffi/unsafe
         "mlx-c-ffi.rkt")

(provide (all-defined-out))

;; ============================================================
;; Automatic resource management
;; ============================================================

;; Lifetime ownership is fully manual via arena/pin (see below).  There
;; is NO background will-executor thread freeing MLX arrays:
;;
;; 1. MLX's allocator is not thread-safe, so any concurrent
;;    mlx_array_free with the inference thread corrupts its pool.
;; 2. MLX's pool recycles addresses — tracking "already freed" by
;;    integer address caused double-frees when a recycled address
;;    triggered a stale will callback.
;;
;; Every transient array created during a forward pass is registered
;; in *arena* and freed on arena-sweep!.  Long-lived arrays (KV cache
;; buffers, system-prompt snapshots) are pinned and freed explicitly
;; via free-kv-caches!.  Model weights are allocated once at load
;; time and never freed.

;; ============================================================
;; Arena + pin — manual memory management for the forward pass
;; ============================================================
;;
;; Problem: MLX operations create new array handles; each forward pass
;; produces hundreds of intermediates.  Relying on Racket GC to free
;; them via will-executor is too slow — they accumulate across chunks.
;;
;; Solution: scoped "arena" collects all arrays created during a
;; forward pass.  After mx-eval! materializes the computation, sweep
;; the arena and free everything except arrays that have been pinned
;; (KV cache buffers, system prompt snapshots, etc.).
;;
;; Inference is serialized via the server's inference-lock, so these
;; module-level variables don't need mutexes.

(define *arena* (make-hasheq))      ; arrays created since arena-begin!
(define *arena-active* #f)
;; Debug counters — zero overhead, inspect via (arena-stats).
(define *arena-total-allocs* 0)      ; cumulative allocs since startup
(define *arena-total-frees*  0)      ; cumulative frees via arena-sweep!
(define *arena-last-sweep-freed* 0)  ; # freed in most recent sweep
(define *arena-last-sweep-kept*  0)  ; # pinned (kept) in most recent sweep
(define *orphan-allocs* 0)           ; arrays created with arena inactive

(define (arena-stats)
  (hash 'active?          *arena-active*
        'arena-size       (hash-count *arena*)
        'pinned-size      (hash-count *pinned*)
        'total-allocs     *arena-total-allocs*
        'total-frees      *arena-total-frees*
        'last-sweep-freed *arena-last-sweep-freed*
        'last-sweep-kept  *arena-last-sweep-kept*
        'orphan-allocs    *orphan-allocs*))
;; Pinned map: pointer -> refcount.  Some callers (e.g., clone-kv-caches
;; for the system-prompt snapshot) share the same mlx_array handle
;; between multiple logical owners; each owner adds one pin, each
;; owner removes one pin.  Only when the count drops to zero is the
;; array eligible for sweeping / freeing.
(define *pinned* (make-hasheq))

(define (arena-begin!)
  (when *arena-active*
    (error 'arena-begin! "nested arena scope — previous scope not swept"))
  (hash-clear! *arena*)
  (set! *arena-active* #t))

(define (arena-sweep!)
  "Free all non-pinned arrays in the arena, then deactivate.
   Single-threaded — runs on the inference thread, which is the only
   thread that ever frees MLX arrays."
  (define freed 0)
  (define kept 0)
  (for ([arr (in-hash-keys *arena*)])
    (cond
      [(hash-has-key? *pinned* arr)
       (set! kept (+ kept 1))]
      [else
       (mlx_array_free arr)
       (set! freed (+ freed 1))]))
  (hash-clear! *arena*)
  (set! *arena-active* #f)
  (set! *arena-last-sweep-freed* freed)
  (set! *arena-last-sweep-kept* kept)
  (set! *arena-total-frees* (+ *arena-total-frees* freed)))

(define (mx-pin! arr)
  "Pin an array so it survives arena-sweep!.  Refcounted: multiple
   owners can pin the same pointer; it stays pinned until every owner
   calls mx-unpin!."
  (when arr
    (hash-update! *pinned* arr add1 0)))

(define (mx-unpin! arr)
  "Decrement the pin refcount.  When it reaches zero and an arena is
   active, the array is added to the arena so it gets reclaimed on
   the next sweep (even if it was allocated in a prior arena scope)."
  (when arr
    (define n (hash-ref *pinned* arr 0))
    (cond
      [(<= n 1)
       (hash-remove! *pinned* arr)
       (when *arena-active*
         (hash-set! *arena* arr #t))]
      [else
       (hash-set! *pinned* arr (sub1 n))])))

(define (mx-pinned? arr)
  (and arr (hash-has-key? *pinned* arr)))

;; Release an array owned by a long-lived struct (e.g., KV cache at
;; request end).  Decrements the pin refcount; only frees the
;; underlying mlx_array when no other owner still pins it.
(define (mx-release! arr)
  (when arr
    (mx-unpin! arr)
    (unless (mx-pinned? arr)
      (mx-free! arr))))

(define (register-array! p)
  (set! *arena-total-allocs* (+ *arena-total-allocs* 1))
  (cond
    [*arena-active*
     (hash-set! *arena* p #t)]
    [else
     ;; Array was created while no arena was active — it has no
     ;; owner and will leak unless the caller explicitly frees it.
     ;; Track a counter so we can diagnose unexpected leaks.
     (set! *orphan-allocs* (+ *orphan-allocs* 1))])
  p)

;; Explicit free — used by arena-sweep! and by free-kv-caches! /
;; mx-release! for long-lived arrays.  Only the inference thread
;; ever calls this; the background will-executor finalizer was
;; removed to avoid thread-unsafe mlx_array_free races.
(define (mx-free! arr)
  (when arr
    (mlx_array_free arr)))

;; ============================================================
;; Default stream (GPU)
;; ============================================================

(define gpu-stream (mlx_default_gpu_stream_new))
(define cpu-stream (mlx_default_cpu_stream_new))
(define default-stream gpu-stream)

;; ============================================================
;; Helper: int* buffer from list
;; ============================================================

(define (list->int-ptr lst)
  (define n (length lst))
  (define buf (malloc _int n))
  (for ([v (in-list lst)]
        [i (in-naturals)])
    (ptr-set! buf _int i v))
  buf)

(define (list->size-ptr lst)
  (define n (length lst))
  (define buf (malloc _size n))
  (for ([v (in-list lst)]
        [i (in-naturals)])
    (ptr-set! buf _size i v))
  buf)

;; Read shape from array
(define (mx-shape arr)
  (define nd (mlx_array_ndim arr))
  (define sp (mlx_array_shape arr))
  (for/list ([i (in-range nd)])
    (ptr-ref sp _int i)))

(define (mx-ndim arr) (mlx_array_ndim arr))
(define (mx-size arr) (mlx_array_size arr))
(define (mx-dtype arr) (mlx_array_dtype arr))

;; ============================================================
;; Array creation
;; ============================================================

(define (mx-from-float v)
  (register-array! (mlx_array_new_float (exact->inexact v))))

(define (mx-from-int v)
  (register-array! (mlx_array_new_int v)))

(define (mx-from-bool v)
  (register-array! (mlx_array_new_bool v)))

;; Create array from a flat list of floats + shape
(define (mx-array data shape #:dtype [dtype 'float32])
  (define n (length data))
  (define element-size
    (case dtype
      [(float32) 4] [(float16) 2] [(bfloat16) 2]
      [(int32) 4] [(int64) 8] [(uint32) 4]
      [(bool) 1] [(int8) 1] [(uint8) 1]
      [else 4]))
  (define ctype
    (case dtype
      [(float32) _float] [(float16) _uint16] [(bfloat16) _uint16]
      [(int32) _int32] [(int64) _int64] [(uint32) _uint32]
      [(bool) _stdbool] [(int8) _int8] [(uint8) _uint8]
      [else _float]))
  (define buf (malloc ctype n))
  (for ([v (in-list data)]
        [i (in-naturals)])
    (ptr-set! buf ctype i v))
  (define shape-buf (list->int-ptr shape))
  (register-array!
   (mlx_array_new_data buf shape-buf (length shape) dtype)))

;; ============================================================
;; Eval & inspect
;; ============================================================

(define (mx-eval! . arrs)
  (define vec (mlx_vector_array_new))
  (for ([a (in-list arrs)])
    (mlx_vector_array_append_value vec a))
  (mlx_eval vec)
  (mlx_vector_array_free vec)
  (void))

(define (mx-item-float arr)
  (mx-eval! arr)
  (define buf (malloc _float))
  (mlx_array_item_float32 buf arr)
  (ptr-ref buf _float))

(define (mx-item-int arr)
  (mx-eval! arr)
  (define buf (malloc _int32))
  (mlx_array_item_int32 buf arr)
  (ptr-ref buf _int32))

;; Print array description
(define (mx-print arr)
  (mx-eval! arr)
  ;; mlx_array_tostring takes mlx_string* (pointer to struct {void*})
  ;; We allocate space for the struct and pass its address
  (define str-buf (malloc _pointer))  ; space for mlx_string.ctx
  (ptr-set! str-buf _pointer #f)     ; initialize to null
  (mlx_array_tostring str-buf arr)
  ;; str-buf now contains the mlx_string struct (its ctx field)
  (define str-handle (ptr-ref str-buf _pointer))
  (define result (mlx_string_data str-handle))
  (mlx_string_free str-handle)
  result)

;; ============================================================
;; Helper: call an FFI op and extract the result array
;; ============================================================

;; All mlx ops write into an mlx_array* (pointer to struct {void*}).
;; We allocate space for the ctx pointer, pass it, then read back.
(define (make-result-buf)
  (define buf (malloc _pointer))
  (ptr-set! buf _pointer #f)
  buf)

(define (read-result buf)
  (register-array! (ptr-ref buf _pointer)))

;; ============================================================
;; Unary ops
;; ============================================================

(define-syntax-rule (define-mx-unary name ffi-fn)
  (define (name a)
    (define res (make-result-buf))
    (ffi-fn res a default-stream)
    (read-result res)))

(define-mx-unary mx-exp mlx_exp*)
(define-mx-unary mx-log mlx_log*)
(define-mx-unary mx-sqrt mlx_sqrt*)
(define-mx-unary mx-rsqrt mlx_rsqrt*)
(define-mx-unary mx-abs mlx_abs*)
(define-mx-unary mx-neg mlx_negative*)
(define-mx-unary mx-sigmoid mlx_sigmoid*)
(define-mx-unary mx-tanh mlx_tanh*)
(define-mx-unary mx-sin mlx_sin*)
(define-mx-unary mx-cos mlx_cos*)
(define-mx-unary mx-square mlx_square*)
(define-mx-unary mx-recip mlx_reciprocal*)
(define-mx-unary mx-not mlx_logical_not*)

;; ============================================================
;; Binary ops
;; ============================================================

(define-syntax-rule (define-mx-binary name ffi-fn)
  (define (name a b)
    (define res (make-result-buf))
    (ffi-fn res a b default-stream)
    (read-result res)))

(define-mx-binary mx+ mlx_add*)
(define-mx-binary mx- mlx_subtract*)
(define-mx-binary mx* mlx_multiply*)
(define-mx-binary mx/ mlx_divide*)
(define-mx-binary mx-matmul mlx_matmul*)
(define-mx-binary mx-max2 mlx_maximum*)
(define-mx-binary mx-min2 mlx_minimum*)
(define-mx-binary mx-eq mlx_equal*)

;; where (3 inputs)
(define (mx-where cond a b)
  (define res (make-result-buf))
  (mlx_where* res cond a b default-stream)
  (read-result res))

;; ============================================================
;; Shape ops
;; ============================================================

(define (mx-reshape arr shape)
  (define res (make-result-buf))
  (define sp (list->int-ptr shape))
  (mlx_reshape* res arr sp (length shape) default-stream)
  (read-result res))

(define (mx-transpose arr [axes #f])
  (define res (make-result-buf))
  (if axes
      (let ([ap (list->int-ptr axes)])
        (mlx_transpose_axes* res arr ap (length axes) default-stream))
      (mlx_transpose* res arr default-stream))
  (read-result res))

(define (mx-expand-dims arr axis)
  (define res (make-result-buf))
  (mlx_expand_dims* res arr axis default-stream)
  (read-result res))

(define (mx-squeeze arr axis)
  (define res (make-result-buf))
  (mlx_squeeze_axis* res arr axis default-stream)
  (read-result res))

(define (mx-broadcast-to arr shape)
  (define res (make-result-buf))
  (define sp (list->int-ptr shape))
  (mlx_broadcast_to* res arr sp (length shape) default-stream)
  (read-result res))

(define (mx-astype arr dtype)
  (define res (make-result-buf))
  (mlx_astype* res arr dtype default-stream)
  (read-result res))

;; ============================================================
;; Reduction ops
;; ============================================================

(define (mx-sum arr #:axis [axis #f] #:keepdims [keepdims #f])
  (define res (make-result-buf))
  (if axis
      (mlx_sum_axis* res arr axis keepdims default-stream)
      (mlx_sum* res arr keepdims default-stream))
  (read-result res))

(define (mx-argmax arr #:axis [axis -1] #:keepdims [keepdims #f])
  (define res (make-result-buf))
  (mlx_argmax_axis* res arr axis keepdims default-stream)
  (read-result res))

;; ============================================================
;; Random / sampling
;; ============================================================

;; Sample from categorical distribution over logits (unnormalized log-probs).
;; axis: the axis along which to sample (default -1 = last).
;; Returns an array of sampled indices.
(define (mx-random-categorical logits #:axis [axis -1])
  (define res (make-result-buf))
  ;; Pass null key (0) to use MLX's default global RNG state
  (mlx_random_categorical* res logits axis #f default-stream)
  (read-result res))

;; Seed the MLX global random number generator.
(define (mx-random-seed! seed)
  (mlx_random_seed seed))

;; ============================================================
;; Indexing ops
;; ============================================================

(define (mx-take arr indices axis)
  (define res (make-result-buf))
  (mlx_take* res arr indices axis default-stream)
  (read-result res))

(define (mx-take-along-axis arr indices axis)
  (define res (make-result-buf))
  (mlx_take_along_axis* res arr indices axis default-stream)
  (read-result res))

(define (mx-slice arr starts stops [strides #f])
  (define n (length starts))
  (define sp (list->int-ptr starts))
  (define ep (list->int-ptr stops))
  (define tp (if strides
                 (list->int-ptr strides)
                 (list->int-ptr (make-list n 1))))
  (define res (make-result-buf))
  (mlx_slice* res arr sp n ep n tp n default-stream)
  (read-result res))

;; ============================================================
;; Creation ops
;; ============================================================

(define (mx-zeros shape #:dtype [dtype 'float32])
  (define res (make-result-buf))
  (define sp (list->int-ptr shape))
  (mlx_zeros* res sp (length shape) dtype default-stream)
  (read-result res))

(define (mx-ones shape #:dtype [dtype 'float32])
  (define res (make-result-buf))
  (define sp (list->int-ptr shape))
  (mlx_ones* res sp (length shape) dtype default-stream)
  (read-result res))

(define (mx-arange start stop [step 1.0] #:dtype [dtype 'float32])
  (define res (make-result-buf))
  (mlx_arange* res
               (exact->inexact start)
               (exact->inexact stop)
               (exact->inexact step)
               dtype default-stream)
  (read-result res))

;; ============================================================
;; Concatenate
;; ============================================================

(define (mx-concatenate arrays axis)
  (define vec (mlx_vector_array_new))
  (for ([a (in-list arrays)])
    (mlx_vector_array_append_value vec a))
  (define res (make-result-buf))
  (mlx_concatenate_axis* res vec axis default-stream)
  (mlx_vector_array_free vec)
  (read-result res))

;; ============================================================
;; Softmax
;; ============================================================

(define (mx-softmax arr #:axis [axis -1])
  (define res (make-result-buf))
  (mlx_softmax_axis* res arr axis #f default-stream)
  (read-result res))

;; ============================================================
;; Cumsum
;; ============================================================

(define (mx-cumsum arr #:axis [axis 0] #:reverse [rev #f] #:inclusive [inc #t])
  (define res (make-result-buf))
  (mlx_cumsum* res arr axis rev inc default-stream)
  (read-result res))

;; ============================================================
;; Fast ops
;; ============================================================

(define null-array #f)  ; NULL pointer for optional mlx_array params

(define (mx-rms-norm x weight eps)
  (define res (make-result-buf))
  (mlx_fast_rms_norm* res x
                      (or weight null-array)
                      (exact->inexact eps)
                      default-stream)
  (read-result res))

(define (mx-rope x dims
                 #:traditional [traditional #f]
                 #:base [base #f]
                 #:scale [scale 1.0]
                 #:offset [offset 0])
  (define res (make-result-buf))
  (mlx_fast_rope* res x dims traditional
                  (make-optional-float base)
                  (exact->inexact scale)
                  offset
                  null-array  ; no custom freqs
                  default-stream)
  (read-result res))

(define (mx-sdpa queries keys values scale
                 #:mask [mask #f]
                 #:mask-mode [mask-mode "none"])
  (define res (make-result-buf))
  (mlx_fast_scaled_dot_product_attention*
   res queries keys values
   (exact->inexact scale)
   mask-mode
   (or mask null-array)
   null-array  ; no sinks
   default-stream)
  (read-result res))

;; ============================================================
;; Quantized matmul
;; ============================================================

(define (mx-quantized-matmul x w scales biases
                             #:transpose [trans #t]
                             #:group-size [gs 64]
                             #:bits [bits 6]
                             #:mode [mode "default"])
  (define res (make-result-buf))
  (mlx_quantized_matmul* res x w scales biases trans
                         (make-optional-int gs)
                         (make-optional-int bits)
                         mode
                         default-stream)
  (read-result res))

;; ============================================================
;; Dequantize
;; ============================================================

(define (mx-dequantize w scales biases
                       #:group-size [gs 64]
                       #:bits [bits 6]
                       #:mode [mode "affine"])
  (define res (make-result-buf))
  (mlx_dequantize* res w scales biases
                   (make-optional-int gs)
                   (make-optional-int bits)
                   mode
                   null-array           ; no global_scale
                   (make-optional-dtype #f)  ; no dtype override
                   default-stream)
  (read-result res))

;; ============================================================
;; Quantize
;; ============================================================

(define (mx-quantize arr #:group-size [gs 64] #:bits [bits 8])
  ;; mlx_quantize takes mlx_vector_array* (output pointer), not by-value
  (define buf (malloc _pointer))
  (ptr-set! buf _pointer #f)
  (mlx_quantize* buf arr
                 (make-optional-int gs)
                 (make-optional-int bits)
                 "affine"
                 null-array       ; no global_scale
                 default-stream)
  (define vec (ptr-ref buf _pointer))
  (define quantized (mx-vector-array-get vec 0))
  (define scales    (mx-vector-array-get vec 1))
  (define biases    (mx-vector-array-get vec 2))
  (mlx_vector_array_free vec)
  (values quantized scales biases))

;; ============================================================
;; I/O — load safetensors
;; ============================================================

;; Returns a hash: string -> mlx_array handle
(define (mx-load-safetensors filename)
  ;; Allocate space for the output map handles (each is struct {void*})
  (define map-arr-buf (malloc _pointer))
  (define map-str-buf (malloc _pointer))
  ;; Initialize with empty maps
  (ptr-set! map-arr-buf _pointer (mlx_map_string_to_array_new))
  (ptr-set! map-str-buf _pointer (mlx_map_string_to_string_new))
  ;; Use CPU stream for loading — file Load ops can't eval on GPU in mlx-c 0.6.0
  (define rc (mlx_load_safetensors map-arr-buf map-str-buf filename cpu-stream))
  (unless (= rc 0)
    (error 'mx-load-safetensors "failed to load ~a (rc=~a)" filename rc))
  ;; Extract actual returned map handle
  (define actual-map (ptr-ref map-arr-buf _pointer))
  ;; Iterate the map using the iterator
  (define result (make-hash))
  (define iter (mlx_map_string_to_array_iterator_new actual-map))
  ;; mlx_map_string_to_array_iterator_next writes const char** and mlx_array*
  (define key-buf (malloc _pointer))  ; const char**
  (define val-buf (malloc _pointer))  ; mlx_array* (pointer to ctx)
  (ptr-set! key-buf _pointer #f)
  (ptr-set! val-buf _pointer (mlx_array_new))
  (let loop ()
    (define rc2
      (mlx_map_string_to_array_iterator_next key-buf val-buf iter))
    (when (= rc2 0)  ; 0 = success, nonzero = end/error
      (define key-str-ptr (ptr-ref key-buf _pointer))
      (when key-str-ptr
        (define key-str (cast key-str-ptr _pointer _string))
        (define val-arr (ptr-ref val-buf _pointer))
        (hash-set! result key-str (register-array! val-arr))
        ;; Reset for next iteration
        (ptr-set! val-buf _pointer (mlx_array_new))
        (loop))))
  (mlx_map_string_to_array_iterator_free iter)
  (mlx_map_string_to_array_free actual-map)
  (mlx_map_string_to_string_free (ptr-ref map-str-buf _pointer))
  result)

;; ============================================================
;; Memory info
;; ============================================================

(define (mx-memory-info)
  (printf "Active: ~a MB  Peak: ~a MB\n"
          (exact->inexact (/ (mlx_get_active_memory) 1024 1024))
          (exact->inexact (/ (mlx_get_peak_memory) 1024 1024))))

(define (mx-active-memory-mb)
  (exact->inexact (/ (mlx_get_active_memory) 1024 1024)))

(define (mx-peak-memory-mb)
  (exact->inexact (/ (mlx_get_peak_memory) 1024 1024)))

(define (mx-clear-cache!)
  (mlx_clear_cache)
  (void))

(define (mx-reset-peak-memory!)
  (mlx_reset_peak_memory)
  (void))

;; ============================================================
;; Vector array helpers
;; ============================================================

(define (mx-vector-array-get vec idx)
  (define buf (make-result-buf))
  (mlx_vector_array_get buf vec idx)
  (register-array! (ptr-ref buf _pointer)))

;; ============================================================
;; RoPE with dynamic (array) offset
;; ============================================================

(define (mx-rope-dynamic x dims
                         #:traditional [traditional #f]
                         #:base [base #f]
                         #:scale [scale 1.0]
                         #:offset offset-arr)
  (define res (make-result-buf))
  (mlx_fast_rope_dynamic* res x dims traditional
                           (make-optional-float base)
                           (exact->inexact scale)
                           offset-arr
                           null-array
                           default-stream)
  (read-result res))

;; ============================================================
;; Closure & Compile
;; ============================================================

(define (mx-compile closure #:shapeless [shapeless #f])
  (define buf (malloc _pointer))
  (ptr-set! buf _pointer #f)
  (mlx_compile* buf closure shapeless)
  (ptr-ref buf _pointer))

(define (mx-closure-apply closure input-vec)
  (define buf (malloc _pointer))
  (ptr-set! buf _pointer #f)
  (mlx_closure_apply buf closure input-vec)
  (ptr-ref buf _pointer))

;; ============================================================
;; Slice update (write `update` into `src` at [start:stop:stride])
;; ============================================================

(define (mx-slice-update src update starts stops [strides #f])
  (define n (length starts))
  (define sp (list->int-ptr starts))
  (define ep (list->int-ptr stops))
  (define tp (if strides
                 (list->int-ptr strides)
                 (list->int-ptr (make-list n 1))))
  (define res (make-result-buf))
  (mlx_slice_update* res src update sp n ep n tp n default-stream)
  (read-result res))

;; ============================================================
;; Async eval (non-blocking — submit GPU work, return immediately)
;; ============================================================

(define (mx-async-eval! . arrs)
  (define vec (mlx_vector_array_new))
  (for ([a (in-list arrs)])
    (mlx_vector_array_append_value vec a))
  (mlx_async_eval vec)
  (mlx_vector_array_free vec)
  (void))

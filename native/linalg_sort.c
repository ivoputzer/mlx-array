#include "bridge.h"

// ============================================================================
// LANE D: SORTING, CUMULATIVE, STRUCTURAL OPS (GPU) & DENSE LINALG (CPU/GPU)
// ============================================================================

static napi_value Export_Sort(napi_env env, napi_callback_info info) {
  napi_value args[2];
  if (!GetArgs(env, info, 2, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array a;
  if (!ExtractMLXArray(env, args[0], &a)) return NULL;

  napi_valuetype ax_type;
  if (napi_typeof(env, args[1], &ax_type) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Failed to inspect sort axis argument");
  }

  mlx_array out = mlx_array_new();
  int status = 0;

  if (ax_type == napi_null || ax_type == napi_undefined) {
    pthread_mutex_lock(&g_eval_mutex);
    ResetMLXError();
    status = mlx_sort(&out, a, g_gpu_stream);
    pthread_mutex_unlock(&g_eval_mutex);
  } else {
    int32_t axis = 0;
    if (napi_get_value_int32(env, args[1], &axis) != napi_ok) {
      return ThrowMLXError(env, "MLX_ERR_OUT_OF_BOUNDS", "sort axis must be an integer or null");
    }
    pthread_mutex_lock(&g_eval_mutex);
    ResetMLXError();
    status = mlx_sort_axis(&out, a, (int)axis, g_gpu_stream);
    pthread_mutex_unlock(&g_eval_mutex);
  }

  if (!CheckMLXStatus(env, status, "MLX_ERR_OUT_OF_BOUNDS")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_Argsort(napi_env env, napi_callback_info info) {
  napi_value args[2];
  if (!GetArgs(env, info, 2, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array a;
  if (!ExtractMLXArray(env, args[0], &a)) return NULL;

  napi_valuetype ax_type;
  if (napi_typeof(env, args[1], &ax_type) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Failed to inspect argsort axis argument");
  }

  mlx_array out = mlx_array_new();
  int status = 0;

  if (ax_type == napi_null || ax_type == napi_undefined) {
    pthread_mutex_lock(&g_eval_mutex);
    ResetMLXError();
    status = mlx_argsort(&out, a, g_gpu_stream);
    pthread_mutex_unlock(&g_eval_mutex);
  } else {
    int32_t axis = 0;
    if (napi_get_value_int32(env, args[1], &axis) != napi_ok) {
      return ThrowMLXError(env, "MLX_ERR_OUT_OF_BOUNDS", "argsort axis must be an integer or null");
    }
    pthread_mutex_lock(&g_eval_mutex);
    ResetMLXError();
    status = mlx_argsort_axis(&out, a, (int)axis, g_gpu_stream);
    pthread_mutex_unlock(&g_eval_mutex);
  }

  if (!CheckMLXStatus(env, status, "MLX_ERR_OUT_OF_BOUNDS")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_Argpartition(napi_env env, napi_callback_info info) {
  napi_value args[3];
  if (!GetArgs(env, info, 3, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array a;
  if (!ExtractMLXArray(env, args[0], &a)) return NULL;

  int32_t kth = 0;
  if (napi_get_value_int32(env, args[1], &kth) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "argpartition kth must be an integer");
  }

  napi_valuetype ax_type;
  if (napi_typeof(env, args[2], &ax_type) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Failed to inspect argpartition axis argument");
  }

  mlx_array out = mlx_array_new();
  int status = 0;

  if (ax_type == napi_null || ax_type == napi_undefined) {
    pthread_mutex_lock(&g_eval_mutex);
    ResetMLXError();
    status = mlx_argpartition(&out, a, (int)kth, g_gpu_stream);
    pthread_mutex_unlock(&g_eval_mutex);
  } else {
    int32_t axis = 0;
    if (napi_get_value_int32(env, args[2], &axis) != napi_ok) {
      return ThrowMLXError(env, "MLX_ERR_OUT_OF_BOUNDS", "argpartition axis must be an integer or null");
    }
    pthread_mutex_lock(&g_eval_mutex);
    ResetMLXError();
    status = mlx_argpartition_axis(&out, a, (int)kth, (int)axis, g_gpu_stream);
    pthread_mutex_unlock(&g_eval_mutex);
  }

  if (!CheckMLXStatus(env, status, "MLX_ERR_OUT_OF_BOUNDS")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_TakeAlongAxis(napi_env env, napi_callback_info info) {
  napi_value args[3];
  if (!GetArgs(env, info, 3, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array a, indices;
  if (!ExtractMLXArray(env, args[0], &a)) return NULL;
  if (!ExtractMLXArray(env, args[1], &indices)) return NULL;

  napi_valuetype ax_type;
  if (napi_typeof(env, args[2], &ax_type) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Failed to inspect takeAlongAxis axis argument");
  }

  mlx_array out = mlx_array_new();
  int status = 0;

  if (ax_type == napi_null || ax_type == napi_undefined) {
    mlx_array flat_a = mlx_array_new();
    pthread_mutex_lock(&g_eval_mutex);
    ResetMLXError();
    status = mlx_flatten(&flat_a, a, 0, -1, g_gpu_stream);
    if (status == 0 && !tls_has_error) {
      status = mlx_take_along_axis(&out, flat_a, indices, 0, g_gpu_stream);
    }
    pthread_mutex_unlock(&g_eval_mutex);
    if (flat_a.ctx != NULL) mlx_array_free(flat_a);
  } else {
    int32_t axis = 0;
    if (napi_get_value_int32(env, args[2], &axis) != napi_ok) {
      return ThrowMLXError(env, "MLX_ERR_OUT_OF_BOUNDS", "takeAlongAxis axis must be an integer or null");
    }
    pthread_mutex_lock(&g_eval_mutex);
    ResetMLXError();
    status = mlx_take_along_axis(&out, a, indices, (int)axis, g_gpu_stream);
    pthread_mutex_unlock(&g_eval_mutex);
  }

  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_PutAlongAxis(napi_env env, napi_callback_info info) {
  napi_value args[4];
  if (!GetArgs(env, info, 4, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array a, indices, values;
  if (!ExtractMLXArray(env, args[0], &a)) return NULL;
  if (!ExtractMLXArray(env, args[1], &indices)) return NULL;
  if (!ExtractMLXArray(env, args[2], &values)) return NULL;

  napi_valuetype ax_type;
  if (napi_typeof(env, args[3], &ax_type) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Failed to inspect putAlongAxis axis argument");
  }

  mlx_array out = mlx_array_new();
  int status = 0;

  if (ax_type == napi_null || ax_type == napi_undefined) {
    size_t orig_ndim = mlx_array_ndim(a);
    const int *orig_shape = mlx_array_shape(a);
    int stack_shape[32];
    int *heap_shape = NULL;
    int *shape_buf = stack_shape;
    if (orig_ndim > 32) {
      heap_shape = (int *)malloc(sizeof(int) * orig_ndim);
      if (heap_shape == NULL) {
        return ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Out of memory copying tensor shape");
      }
      shape_buf = heap_shape;
    }
    for (size_t d = 0; d < orig_ndim; d++) {
      shape_buf[d] = orig_shape[d];
    }

    mlx_array flat_a = mlx_array_new();
    mlx_array flat_out = mlx_array_new();
    int dummy = 0;

    pthread_mutex_lock(&g_eval_mutex);
    ResetMLXError();
    status = mlx_flatten(&flat_a, a, 0, -1, g_gpu_stream);
    if (status == 0 && !tls_has_error) {
      status = mlx_put_along_axis(&flat_out, flat_a, indices, values, 0, g_gpu_stream);
    }
    if (status == 0 && !tls_has_error) {
      status = mlx_reshape(
        &out,
        flat_out,
        orig_ndim > 0 ? shape_buf : &dummy,
        orig_ndim,
        g_gpu_stream
      );
    }
    pthread_mutex_unlock(&g_eval_mutex);

    if (flat_a.ctx != NULL) mlx_array_free(flat_a);
    if (flat_out.ctx != NULL) mlx_array_free(flat_out);
    if (heap_shape != NULL) free(heap_shape);
  } else {
    int32_t axis = 0;
    if (napi_get_value_int32(env, args[3], &axis) != napi_ok) {
      return ThrowMLXError(env, "MLX_ERR_OUT_OF_BOUNDS", "putAlongAxis axis must be an integer or null");
    }
    pthread_mutex_lock(&g_eval_mutex);
    ResetMLXError();
    status = mlx_put_along_axis(&out, a, indices, values, (int)axis, g_gpu_stream);
    pthread_mutex_unlock(&g_eval_mutex);
  }

  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_Cumsum(napi_env env, napi_callback_info info) {
  size_t argc = 5;
  napi_value args[5];
  if (napi_get_cb_info(env, info, &argc, args, NULL, NULL) != napi_ok || argc < 4) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Insufficient arguments passed to cumsum");
  }
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array a;
  if (!ExtractMLXArray(env, args[0], &a)) return NULL;

  napi_valuetype ax_type;
  if (napi_typeof(env, args[1], &ax_type) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Failed to inspect cumsum axis argument");
  }

  bool reverse = false;
  bool inclusive = true;
  if (napi_get_value_bool(env, args[2], &reverse) != napi_ok ||
      napi_get_value_bool(env, args[3], &inclusive) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "cumsum reverse and inclusive must be booleans");
  }

  mlx_optional_dtype opt_dtype = { MLX_FLOAT32, false };
  if (argc >= 5) {
    napi_valuetype dt_type;
    if (napi_typeof(env, args[4], &dt_type) == napi_ok &&
        dt_type != napi_null &&
        dt_type != napi_undefined) {
      if (!ExtractDtypeArg(env, args[4], &opt_dtype.value)) return NULL;
      opt_dtype.has_value = true;
    }
  }

  mlx_array out = mlx_array_new();
  int status = 0;

  if (ax_type == napi_null || ax_type == napi_undefined) {
    pthread_mutex_lock(&g_eval_mutex);
    ResetMLXError();
    status = mlx_cumsum(&out, a, reverse, inclusive, opt_dtype, g_gpu_stream);
    pthread_mutex_unlock(&g_eval_mutex);
  } else {
    int32_t axis = 0;
    if (napi_get_value_int32(env, args[1], &axis) != napi_ok) {
      return ThrowMLXError(env, "MLX_ERR_OUT_OF_BOUNDS", "cumsum axis must be an integer or null");
    }
    pthread_mutex_lock(&g_eval_mutex);
    ResetMLXError();
    status = mlx_cumsum_axis(&out, a, (int)axis, reverse, inclusive, opt_dtype, g_gpu_stream);
    pthread_mutex_unlock(&g_eval_mutex);
  }

  if (!CheckMLXStatus(env, status, "MLX_ERR_OUT_OF_BOUNDS")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_Cumprod(napi_env env, napi_callback_info info) {
  size_t argc = 5;
  napi_value args[5];
  if (napi_get_cb_info(env, info, &argc, args, NULL, NULL) != napi_ok || argc < 4) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Insufficient arguments passed to cumprod");
  }
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array a;
  if (!ExtractMLXArray(env, args[0], &a)) return NULL;

  napi_valuetype ax_type;
  if (napi_typeof(env, args[1], &ax_type) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Failed to inspect cumprod axis argument");
  }

  bool reverse = false;
  bool inclusive = true;
  if (napi_get_value_bool(env, args[2], &reverse) != napi_ok ||
      napi_get_value_bool(env, args[3], &inclusive) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "cumprod reverse and inclusive must be booleans");
  }

  mlx_optional_dtype opt_dtype = { MLX_FLOAT32, false };
  if (argc >= 5) {
    napi_valuetype dt_type;
    if (napi_typeof(env, args[4], &dt_type) == napi_ok &&
        dt_type != napi_null &&
        dt_type != napi_undefined) {
      if (!ExtractDtypeArg(env, args[4], &opt_dtype.value)) return NULL;
      opt_dtype.has_value = true;
    }
  }

  mlx_array out = mlx_array_new();
  int status = 0;

  if (ax_type == napi_null || ax_type == napi_undefined) {
    pthread_mutex_lock(&g_eval_mutex);
    ResetMLXError();
    status = mlx_cumprod(&out, a, reverse, inclusive, opt_dtype, g_gpu_stream);
    pthread_mutex_unlock(&g_eval_mutex);
  } else {
    int32_t axis = 0;
    if (napi_get_value_int32(env, args[1], &axis) != napi_ok) {
      return ThrowMLXError(env, "MLX_ERR_OUT_OF_BOUNDS", "cumprod axis must be an integer or null");
    }
    pthread_mutex_lock(&g_eval_mutex);
    ResetMLXError();
    status = mlx_cumprod_axis(&out, a, (int)axis, reverse, inclusive, opt_dtype, g_gpu_stream);
    pthread_mutex_unlock(&g_eval_mutex);
  }

  if (!CheckMLXStatus(env, status, "MLX_ERR_OUT_OF_BOUNDS")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_Einsum(napi_env env, napi_callback_info info) {
  napi_value args[2];
  if (!GetArgs(env, info, 2, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  char *heap_sub = NULL;
  if (!ExtractUTF8HeapNoNul(env, args[0], false, true, &heap_sub, "einsum subscripts must be a non-empty string")) {
    return NULL;
  }
  const char *sub_ptr = heap_sub;

  mlx_vector_array vec = { NULL };
  uint32_t op_len = 0;
  if (!ExtractVectorArrayFromJS(env, args[1], &vec, &op_len)) {
    if (heap_sub != NULL) free(heap_sub);
    return NULL;
  }
  if (op_len == 0) {
    if (vec.ctx != NULL) mlx_vector_array_free(vec);
    if (heap_sub != NULL) free(heap_sub);
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "einsum requires at least one operand tensor");
  }

  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_einsum(&out, sub_ptr, vec, g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);

  mlx_vector_array_free(vec);
  if (heap_sub != NULL) free(heap_sub);

  const char *fallback_code = "MLX_ERR_INVALID_ARG";
  if ((status != 0 || tls_has_error) &&
      (strstr(tls_mlx_error, "shape") != NULL ||
       strstr(tls_mlx_error, "size") != NULL ||
       strstr(tls_mlx_error, "dimension") != NULL ||
       strstr(tls_mlx_error, "Dimension") != NULL ||
       strstr(tls_mlx_error, "broadcast") != NULL)) {
    fallback_code = "MLX_ERR_SHAPE_MISMATCH";
  }

  if (!CheckMLXStatus(env, status, fallback_code)) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_Repeat(napi_env env, napi_callback_info info) {
  napi_value args[3];
  if (!GetArgs(env, info, 3, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array a;
  if (!ExtractMLXArray(env, args[0], &a)) return NULL;

  int32_t repeats = 0;
  if (napi_get_value_int32(env, args[1], &repeats) != napi_ok || repeats < 0) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "repeat requires a non-negative integer repeats count");
  }

  napi_valuetype ax_type;
  if (napi_typeof(env, args[2], &ax_type) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Failed to inspect repeat axis argument");
  }

  mlx_array out = mlx_array_new();
  int status = 0;

  if (ax_type == napi_null || ax_type == napi_undefined) {
    size_t flat_size = mlx_array_size(a);
    if (repeats > 0 && flat_size > (size_t)INT_MAX / (size_t)repeats) {
      return ThrowMLXError(env, "MLX_ERR_SHAPE_MISMATCH", "repeat output dimension overflows int32");
    }
    pthread_mutex_lock(&g_eval_mutex);
    ResetMLXError();
    status = mlx_repeat(&out, a, (int)repeats, g_gpu_stream);
    pthread_mutex_unlock(&g_eval_mutex);
  } else {
    int32_t axis = 0;
    if (napi_get_value_int32(env, args[2], &axis) != napi_ok) {
      return ThrowMLXError(env, "MLX_ERR_OUT_OF_BOUNDS", "repeat axis must be an integer or null");
    }
    size_t ndim = mlx_array_ndim(a);
    int norm_axis = axis < 0 ? (int)axis + (int)ndim : (int)axis;
    if (ndim > 0 && norm_axis >= 0 && (size_t)norm_axis < ndim) {
      int64_t out_dim = (int64_t)mlx_array_dim(a, norm_axis) * (int64_t)repeats;
      if (out_dim > (int64_t)INT_MAX) {
        return ThrowMLXError(env, "MLX_ERR_SHAPE_MISMATCH", "repeat output dimension overflows int32");
      }
    }
    pthread_mutex_lock(&g_eval_mutex);
    ResetMLXError();
    status = mlx_repeat_axis(&out, a, (int)repeats, (int)axis, g_gpu_stream);
    pthread_mutex_unlock(&g_eval_mutex);
  }

  if (!CheckMLXStatus(env, status, "MLX_ERR_OUT_OF_BOUNDS")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_Tile(napi_env env, napi_callback_info info) {
  napi_value args[2];
  if (!GetArgs(env, info, 2, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array a;
  if (!ExtractMLXArray(env, args[0], &a)) return NULL;

  const int *reps = NULL;
  size_t reps_len = 0;
  if (!ExtractRawInt32Array(env, args[1], &reps, &reps_len)) return NULL;
  if (reps_len == 0) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "tile reps must be non-empty");
  }
  if (reps_len > (size_t)MLX_MAX_NDIM) {
    return ThrowMLXError(env, "MLX_ERR_SHAPE_MISMATCH", "tile rank exceeds maximum supported rank (64)");
  }
  for (size_t i = 0; i < reps_len; i++) {
    if (reps[i] < 0) {
      return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "tile repetition counts must be non-negative");
    }
  }
  {
    size_t src_ndim = mlx_array_ndim(a);
    const int *src_shape = mlx_array_shape(a);
    size_t out_rank = src_ndim > reps_len ? src_ndim : reps_len;
    size_t max_elems = SIZE_MAX / 8u;
    size_t prod = 1;
    for (size_t i = 0; i < out_rank; i++) {
      int64_t dim = (i < src_ndim) ? (int64_t)src_shape[src_ndim - 1 - i] : 1LL;
      int64_t rep = (i < reps_len) ? (int64_t)reps[reps_len - 1 - i] : 1LL;
      int64_t out_dim = dim * rep;
      if (out_dim > (int64_t)INT_MAX) {
        return ThrowMLXError(env, "MLX_ERR_SHAPE_MISMATCH", "tile output dimension overflows int32");
      }
      if (out_dim > 0 && prod > max_elems / (size_t)out_dim) {
        return ThrowMLXError(env, "MLX_ERR_SHAPE_MISMATCH", "tile output byte size overflows size_t");
      }
      prod *= (size_t)out_dim;
    }
  }

  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_tile(&out, a, reps, reps_len, g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_Pad(napi_env env, napi_callback_info info) {
  napi_value args[6];
  if (!GetArgs(env, info, 6, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array a, pad_val;
  if (!ExtractMLXArray(env, args[0], &a)) return NULL;

  const int *axes = NULL;
  const int *low_pads = NULL;
  const int *high_pads = NULL;
  size_t axes_len = 0;
  size_t low_len = 0;
  size_t high_len = 0;
  if (!ExtractRawInt32Array(env, args[1], &axes, &axes_len)) return NULL;
  if (!ExtractRawInt32Array(env, args[2], &low_pads, &low_len)) return NULL;
  if (!ExtractRawInt32Array(env, args[3], &high_pads, &high_len)) return NULL;

  if (axes_len != low_len || axes_len != high_len) {
    return ThrowMLXError(env, "MLX_ERR_SHAPE_MISMATCH", "pad axes, lowPad, and highPad lengths must match");
  }
  size_t src_ndim = mlx_array_ndim(a);
  for (size_t i = 0; i < axes_len; i++) {
    if (low_pads[i] < 0 || high_pads[i] < 0) {
      return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "pad widths must be non-negative integers");
    }
    int ax = axes[i] < 0 ? axes[i] + (int)src_ndim : axes[i];
    if (src_ndim > 0 && ax >= 0 && (size_t)ax < src_ndim) {
      int64_t padded_dim = (int64_t)mlx_array_dim(a, ax) + (int64_t)low_pads[i] + (int64_t)high_pads[i];
      if (padded_dim > (int64_t)INT_MAX) {
        return ThrowMLXError(env, "MLX_ERR_SHAPE_MISMATCH", "pad output dimension overflows int32");
      }
    }
  }

  if (!ExtractMLXArray(env, args[4], &pad_val)) return NULL;

  char mode_buf[32] = { 0 };
  if (!ExtractUTF8FixedNoNul(
    env,
    args[5],
    false,
    NULL,
    true,
    mode_buf,
    sizeof(mode_buf),
    "pad mode must be a string (\"constant\" or \"edge\")"
  )) {
    return NULL;
  }

  const char *safe_mode = NULL;
  if (strcmp(mode_buf, "constant") == 0) {
    safe_mode = "constant";
  } else if (strcmp(mode_buf, "edge") == 0) {
    safe_mode = "edge";
  } else {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "pad mode must be \"constant\" or \"edge\"");
  }

  int dummy = 0;
  const int *safe_axes = axes_len > 0 ? axes : &dummy;
  const int *safe_low = low_len > 0 ? low_pads : &dummy;
  const int *safe_high = high_len > 0 ? high_pads : &dummy;

  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_pad(
    &out,
    a,
    safe_axes,
    axes_len,
    safe_low,
    low_len,
    safe_high,
    high_len,
    pad_val,
    safe_mode,
    g_gpu_stream
  );
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, "MLX_ERR_INVALID_ARG")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

// ============================================================================
// MATRIX DECOMPOSITIONS (CPU STREAM FOR LAPACK OPS, GPU STREAM FOR CROSS)
// ============================================================================

static napi_value Export_LinalgQr(napi_env env, napi_callback_info info) {
  napi_value args[1];
  if (!GetArgs(env, info, 1, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array a;
  if (!ExtractMLXArray(env, args[0], &a)) return NULL;

  mlx_array q = mlx_array_new();
  mlx_array r = mlx_array_new();

  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_linalg_qr(&q, &r, a, g_cpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, "MLX_ERR_EVAL_FAILED")) {
    if (q.ctx != NULL) mlx_array_free(q);
    if (r.ctx != NULL) mlx_array_free(r);
    return NULL;
  }

  napi_value q_ext = WrapMLXArray(env, q);
  if (q_ext == NULL) {
    if (r.ctx != NULL) mlx_array_free(r);
    return NULL;
  }
  napi_value r_ext = WrapMLXArray(env, r);
  if (r_ext == NULL) {
    return NULL;
  }

  napi_value obj;
  if (napi_create_object(env, &obj) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Failed to create QR result object");
  }
  napi_set_named_property(env, obj, "q", q_ext);
  napi_set_named_property(env, obj, "r", r_ext);
  return obj;
}

static napi_value Export_LinalgSvd(napi_env env, napi_callback_info info) {
  napi_value args[2];
  if (!GetArgs(env, info, 2, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array a;
  if (!ExtractMLXArray(env, args[0], &a)) return NULL;

  bool compute_uv = true;
  if (napi_get_value_bool(env, args[1], &compute_uv) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "linalgSvd computeUv must be a boolean");
  }

  mlx_vector_array res_vec = mlx_vector_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_linalg_svd(&res_vec, a, compute_uv, g_cpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, "MLX_ERR_EVAL_FAILED")) {
    mlx_vector_array_free(res_vec);
    return NULL;
  }

  size_t count = mlx_vector_array_size(res_vec);
  if (!compute_uv) {
    mlx_array s_arr = mlx_array_new();
    if (count < 1 || mlx_vector_array_get(&s_arr, res_vec, 0) != 0 || s_arr.ctx == NULL) {
      if (s_arr.ctx != NULL) mlx_array_free(s_arr);
      mlx_vector_array_free(res_vec);
      return ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Failed to extract singular values from MLX SVD vector");
    }
    mlx_vector_array_free(res_vec);
    return WrapMLXArray(env, s_arr);
  }

  mlx_array u_arr = mlx_array_new();
  mlx_array s_arr = mlx_array_new();
  mlx_array vt_arr = mlx_array_new();
  bool ok =
    count >= 3 &&
    mlx_vector_array_get(&u_arr, res_vec, 0) == 0 && u_arr.ctx != NULL &&
    mlx_vector_array_get(&s_arr, res_vec, 1) == 0 && s_arr.ctx != NULL &&
    mlx_vector_array_get(&vt_arr, res_vec, 2) == 0 && vt_arr.ctx != NULL;
  mlx_vector_array_free(res_vec);

  if (!ok) {
    if (u_arr.ctx != NULL) mlx_array_free(u_arr);
    if (s_arr.ctx != NULL) mlx_array_free(s_arr);
    if (vt_arr.ctx != NULL) mlx_array_free(vt_arr);
    return ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Failed to extract U, S, Vt factors from MLX SVD vector");
  }

  napi_value u_ext = WrapMLXArray(env, u_arr);
  if (u_ext == NULL) {
    mlx_array_free(s_arr);
    mlx_array_free(vt_arr);
    return NULL;
  }
  napi_value s_ext = WrapMLXArray(env, s_arr);
  if (s_ext == NULL) {
    mlx_array_free(vt_arr);
    return NULL;
  }
  napi_value vt_ext = WrapMLXArray(env, vt_arr);
  if (vt_ext == NULL) {
    return NULL;
  }

  napi_value obj;
  if (napi_create_object(env, &obj) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Failed to create SVD result object");
  }
  napi_set_named_property(env, obj, "u", u_ext);
  napi_set_named_property(env, obj, "s", s_ext);
  napi_set_named_property(env, obj, "vt", vt_ext);
  return obj;
}

static napi_value Export_LinalgInv(napi_env env, napi_callback_info info) {
  napi_value args[1];
  if (!GetArgs(env, info, 1, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array a;
  if (!ExtractMLXArray(env, args[0], &a)) return NULL;

  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_linalg_inv(&out, a, g_cpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, "MLX_ERR_EVAL_FAILED")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_LinalgCholesky(napi_env env, napi_callback_info info) {
  napi_value args[2];
  if (!GetArgs(env, info, 2, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array a;
  if (!ExtractMLXArray(env, args[0], &a)) return NULL;

  bool upper = false;
  if (napi_get_value_bool(env, args[1], &upper) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "linalgCholesky upper must be a boolean");
  }

  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_linalg_cholesky(&out, a, upper, g_cpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, "MLX_ERR_EVAL_FAILED")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_LinalgSolve(napi_env env, napi_callback_info info) {
  napi_value args[2];
  if (!GetArgs(env, info, 2, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array a, b;
  if (!ExtractMLXArray(env, args[0], &a)) return NULL;
  if (!ExtractMLXArray(env, args[1], &b)) return NULL;

  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_linalg_solve(&out, a, b, g_cpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, "MLX_ERR_EVAL_FAILED")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_LinalgCross(napi_env env, napi_callback_info info) {
  napi_value args[3];
  if (!GetArgs(env, info, 3, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array a, b;
  if (!ExtractMLXArray(env, args[0], &a)) return NULL;
  if (!ExtractMLXArray(env, args[1], &b)) return NULL;

  int32_t axis = -1;
  if (napi_get_value_int32(env, args[2], &axis) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_OUT_OF_BOUNDS", "linalgCross axis must be an integer");
  }

  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_linalg_cross(&out, a, b, (int)axis, g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

napi_status RegisterLinalgSortExports(napi_env env, napi_value exports) {
  napi_property_descriptor desc[] = {
    MLX_METHOD("sort", Export_Sort),
    MLX_METHOD("argsort", Export_Argsort),
    MLX_METHOD("argpartition", Export_Argpartition),
    MLX_METHOD("takeAlongAxis", Export_TakeAlongAxis),
    MLX_METHOD("putAlongAxis", Export_PutAlongAxis),
    MLX_METHOD("cumsum", Export_Cumsum),
    MLX_METHOD("cumprod", Export_Cumprod),
    MLX_METHOD("einsum", Export_Einsum),
    MLX_METHOD("repeat", Export_Repeat),
    MLX_METHOD("tile", Export_Tile),
    MLX_METHOD("pad", Export_Pad),
    MLX_METHOD("linalgQr", Export_LinalgQr),
    MLX_METHOD("linalgSvd", Export_LinalgSvd),
    MLX_METHOD("linalgInv", Export_LinalgInv),
    MLX_METHOD("linalgCholesky", Export_LinalgCholesky),
    MLX_METHOD("linalgSolve", Export_LinalgSolve),
    MLX_METHOD("linalgCross", Export_LinalgCross)
  };
  return napi_define_properties(env, exports, sizeof(desc) / sizeof(desc[0]), desc);
}

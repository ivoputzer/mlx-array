#include "bridge.h"

typedef int (*MLXUnaryOpFn)(mlx_array *res, const mlx_array a, const mlx_stream s);
typedef int (*MLXTriOpFn)(mlx_array *res, const mlx_array x, int k, const mlx_stream s);

static bool ExtractOptionalMLXArray(napi_env env, napi_value val, mlx_array *out) {
  napi_valuetype t;
  if (napi_typeof(env, val, &t) != napi_ok) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Failed to inspect argument type");
    return false;
  }
  if (t == napi_null || t == napi_undefined) {
    *out = mlx_array_new();
    return true;
  }
  return ExtractMLXArray(env, val, out);
}

static bool ExtractFiniteFloatArg(
  napi_env env,
  napi_value val,
  float *out,
  const char *err_msg
) {
  napi_valuetype t;
  double d = 0.0;
  if (napi_typeof(env, val, &t) != napi_ok ||
      t != napi_number ||
      napi_get_value_double(env, val, &d) != napi_ok ||
      !isfinite(d)) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", err_msg);
    return false;
  }
  *out = (float)d;
  return true;
}

static bool ExtractOptionalIntArg(
  napi_env env,
  napi_value val,
  mlx_optional_int *out,
  const char *err_msg
) {
  napi_valuetype t;
  if (napi_typeof(env, val, &t) != napi_ok) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", err_msg);
    return false;
  }
  if (t == napi_null || t == napi_undefined) {
    out->value = 0;
    out->has_value = false;
    return true;
  }
  int32_t v = 0;
  if (t != napi_number || napi_get_value_int32(env, val, &v) != napi_ok || v <= 0) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", err_msg);
    return false;
  }
  out->value = (int)v;
  out->has_value = true;
  return true;
}

static bool ExtractSafeModeString(
  napi_env env,
  napi_value val,
  char *buf,
  size_t buf_size,
  const char *default_str,
  const char *err_msg
) {
  napi_valuetype t;
  if (napi_typeof(env, val, &t) != napi_ok) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", err_msg);
    return false;
  }
  if (t == napi_null || t == napi_undefined) {
    snprintf(buf, buf_size, "%s", default_str != NULL ? default_str : "");
    return true;
  }
  if (t != napi_string) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", err_msg);
    return false;
  }
  size_t str_len = 0;
  if (napi_get_value_string_utf8(env, val, NULL, 0, &str_len) != napi_ok || str_len >= buf_size) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", err_msg);
    return false;
  }
  size_t copied = 0;
  if (napi_get_value_string_utf8(env, val, buf, buf_size, &copied) != napi_ok) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", err_msg);
    return false;
  }
  buf[copied] = '\0';
  return true;
}

static napi_value RunUnaryFastOp(napi_env env, napi_callback_info info, MLXUnaryOpFn fn) {
  napi_value args[1];
  if (!GetArgs(env, info, 1, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array a;
  if (!ExtractMLXArray(env, args[0], &a)) return NULL;

  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  int status = fn(&out, a, g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, "MLX_ERR_EVAL_FAILED")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value RunTriOp(napi_env env, napi_callback_info info, MLXTriOpFn fn) {
  napi_value args[2];
  if (!GetArgs(env, info, 2, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array x;
  if (!ExtractMLXArray(env, args[0], &x)) return NULL;

  int32_t k = 0;
  if (napi_get_value_int32(env, args[1], &k) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Diagonal offset k must be an integer");
  }

  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  int status = fn(&out, x, (int)k, g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_Sigmoid(napi_env env, napi_callback_info info) {
  return RunUnaryFastOp(env, info, mlx_sigmoid);
}

static napi_value Export_Tanh(napi_env env, napi_callback_info info) {
  return RunUnaryFastOp(env, info, mlx_tanh);
}

static napi_value Export_Erf(napi_env env, napi_callback_info info) {
  return RunUnaryFastOp(env, info, mlx_erf);
}

static napi_value Export_Tril(napi_env env, napi_callback_info info) {
  return RunTriOp(env, info, mlx_tril);
}

static napi_value Export_Triu(napi_env env, napi_callback_info info) {
  return RunTriOp(env, info, mlx_triu);
}

static napi_value Export_FastRmsNorm(napi_env env, napi_callback_info info) {
  napi_value args[3];
  if (!GetArgs(env, info, 3, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array x;
  if (!ExtractMLXArray(env, args[0], &x)) return NULL;

  mlx_array weight = mlx_array_new();
  if (!ExtractOptionalMLXArray(env, args[1], &weight)) return NULL;

  float eps = 1e-5f;
  if (!ExtractFiniteFloatArg(env, args[2], &eps, "fastRmsNorm eps must be a positive finite number")) {
    return NULL;
  }
  if (eps <= 0.0f) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "fastRmsNorm eps must be a positive finite number");
  }

  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  int status = mlx_fast_rms_norm(&out, x, weight, eps, g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_FastLayerNorm(napi_env env, napi_callback_info info) {
  napi_value args[4];
  if (!GetArgs(env, info, 4, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array x;
  if (!ExtractMLXArray(env, args[0], &x)) return NULL;

  mlx_array weight = mlx_array_new();
  if (!ExtractOptionalMLXArray(env, args[1], &weight)) return NULL;

  mlx_array bias = mlx_array_new();
  if (!ExtractOptionalMLXArray(env, args[2], &bias)) return NULL;

  float eps = 1e-5f;
  if (!ExtractFiniteFloatArg(env, args[3], &eps, "fastLayerNorm eps must be a positive finite number")) {
    return NULL;
  }
  if (eps <= 0.0f) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "fastLayerNorm eps must be a positive finite number");
  }

  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  int status = mlx_fast_layer_norm(&out, x, weight, bias, eps, g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_FastRope(napi_env env, napi_callback_info info) {
  napi_value args[7];
  if (!GetArgs(env, info, 7, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array x;
  if (!ExtractMLXArray(env, args[0], &x)) return NULL;

  int32_t dims = 0;
  if (napi_get_value_int32(env, args[1], &dims) != napi_ok || dims <= 0 || (dims % 2) != 0) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "fastRope dims must be a positive even integer");
  }

  bool traditional = false;
  if (napi_get_value_bool(env, args[2], &traditional) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "fastRope traditional must be a boolean");
  }

  mlx_array freqs = mlx_array_new();
  if (!ExtractOptionalMLXArray(env, args[6], &freqs)) return NULL;

  napi_valuetype base_type;
  if (napi_typeof(env, args[3], &base_type) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Invalid fastRope base argument");
  }

  mlx_optional_float opt_base = { 0.0f, false };
  if (base_type != napi_null && base_type != napi_undefined) {
    float base_val = 0.0f;
    if (!ExtractFiniteFloatArg(env, args[3], &base_val, "fastRope base must be a positive finite number")) {
      return NULL;
    }
    if (base_val <= 0.0f) {
      return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "fastRope base must be a positive finite number");
    }
    opt_base.value = base_val;
    opt_base.has_value = true;
  }

  if (freqs.ctx != NULL && opt_base.has_value) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "fastRope accepts either base or freqs, not both");
  }
  if (freqs.ctx == NULL && !opt_base.has_value) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "fastRope requires either base or freqs");
  }

  float scale = 1.0f;
  if (!ExtractFiniteFloatArg(env, args[4], &scale, "fastRope scale must be a positive finite number")) {
    return NULL;
  }
  if (scale <= 0.0f) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "fastRope scale must be a positive finite number");
  }

  napi_valuetype off_type;
  if (napi_typeof(env, args[5], &off_type) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Invalid fastRope offset argument");
  }

  bool use_dynamic_offset = false;
  int32_t offset_int = 0;
  mlx_array offset_arr = mlx_array_new();

  if (off_type == napi_number) {
    double off_d = 0.0;
    if (napi_get_value_double(env, args[5], &off_d) != napi_ok ||
        !isfinite(off_d) ||
        floor(off_d) != off_d ||
        off_d < (double)INT_MIN ||
        off_d > (double)INT_MAX) {
      return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "fastRope numeric offset must be a 32-bit integer");
    }
    offset_int = (int32_t)off_d;
  } else if (off_type == napi_external) {
    if (!ExtractMLXArray(env, args[5], &offset_arr)) return NULL;
    use_dynamic_offset = true;
  } else {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "fastRope offset must be an integer or integer MLXArray");
  }

  mlx_array out = mlx_array_new();
  mlx_array scalar_offset = mlx_array_new();
  int status = 0;
  pthread_mutex_lock(&g_eval_mutex);
  if (use_dynamic_offset) {
    mlx_array effective_offset = offset_arr;
    // Work around MLX Metal RoPE kernel using offset.strides()[0] == 1 for 1D [1] tensors when B > 1
    if (mlx_array_ndim(offset_arr) == 1 && mlx_array_size(offset_arr) == 1) {
      int empty_shape_dummy = 0;
      status = mlx_reshape(&scalar_offset, offset_arr, &empty_shape_dummy, 0, g_gpu_stream);
      effective_offset = scalar_offset;
    }
    if (status == 0) {
      status = mlx_fast_rope_dynamic(
        &out,
        x,
        (int)dims,
        traditional,
        opt_base,
        scale,
        effective_offset,
        freqs,
        g_gpu_stream
      );
    }
  } else {
    status = mlx_fast_rope(
      &out,
      x,
      (int)dims,
      traditional,
      opt_base,
      scale,
      (int)offset_int,
      freqs,
      g_gpu_stream
    );
  }
  pthread_mutex_unlock(&g_eval_mutex);

  if (scalar_offset.ctx != NULL) mlx_array_free(scalar_offset);

  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_FastScaledDotProductAttention(napi_env env, napi_callback_info info) {
  napi_value args[6];
  if (!GetArgs(env, info, 6, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array q, k, v;
  if (!ExtractMLXArray(env, args[0], &q)) return NULL;
  if (!ExtractMLXArray(env, args[1], &k)) return NULL;
  if (!ExtractMLXArray(env, args[2], &v)) return NULL;

  float scale = 1.0f;
  if (!ExtractFiniteFloatArg(env, args[3], &scale, "fastScaledDotProductAttention scale must be a finite number")) {
    return NULL;
  }

  char mask_mode[16] = "";
  if (!ExtractSafeModeString(
    env,
    args[4],
    mask_mode,
    sizeof(mask_mode),
    "",
    "fastScaledDotProductAttention maskMode must be '', 'causal', or 'array'"
  )) {
    return NULL;
  }

  if (strcmp(mask_mode, "") != 0 &&
      strcmp(mask_mode, "causal") != 0 &&
      strcmp(mask_mode, "array") != 0) {
    return ThrowMLXError(
      env,
      "MLX_ERR_INVALID_ARG",
      "fastScaledDotProductAttention maskMode must be '', 'causal', or 'array'"
    );
  }

  mlx_array mask_arr = mlx_array_new();
  if (!ExtractOptionalMLXArray(env, args[5], &mask_arr)) return NULL;

  if (strcmp(mask_mode, "causal") == 0 && mask_arr.ctx != NULL) {
    return ThrowMLXError(
      env,
      "MLX_ERR_INVALID_ARG",
      "fastScaledDotProductAttention cannot specify both maskMode 'causal' and a mask tensor"
    );
  }
  if (strcmp(mask_mode, "array") == 0 && mask_arr.ctx == NULL) {
    return ThrowMLXError(
      env,
      "MLX_ERR_INVALID_ARG",
      "fastScaledDotProductAttention maskMode 'array' requires a mask tensor"
    );
  }

  mlx_array sinks = mlx_array_new();
  mlx_array out = mlx_array_new();

  pthread_mutex_lock(&g_eval_mutex);
  int status = mlx_fast_scaled_dot_product_attention(
    &out,
    q,
    k,
    v,
    scale,
    mask_mode,
    mask_arr,
    sinks,
    false,
    g_gpu_stream
  );
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_Quantize(napi_env env, napi_callback_info info) {
  napi_value args[4];
  if (!GetArgs(env, info, 4, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array w;
  if (!ExtractMLXArray(env, args[0], &w)) return NULL;

  mlx_optional_int opt_gs = { 0, false };
  if (!ExtractOptionalIntArg(env, args[1], &opt_gs, "quantize groupSize must be a positive integer")) {
    return NULL;
  }

  mlx_optional_int opt_bits = { 0, false };
  if (!ExtractOptionalIntArg(env, args[2], &opt_bits, "quantize bits must be a positive integer")) {
    return NULL;
  }

  char mode[16] = "affine";
  if (!ExtractSafeModeString(
    env,
    args[3],
    mode,
    sizeof(mode),
    "affine",
    "quantize mode must be a supported quantization mode string"
  )) {
    return NULL;
  }

  mlx_array global_scale = mlx_array_new();
  mlx_vector_array res_vec = mlx_vector_array_new();

  pthread_mutex_lock(&g_eval_mutex);
  int status = mlx_quantize(&res_vec, w, opt_gs, opt_bits, mode, global_scale, g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    mlx_vector_array_free(res_vec);
    return NULL;
  }
  return WrapVectorArrayToJS(env, res_vec);
}

static napi_value Export_Dequantize(napi_env env, napi_callback_info info) {
  napi_value args[7];
  if (!GetArgs(env, info, 7, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array w, scales;
  if (!ExtractMLXArray(env, args[0], &w)) return NULL;
  if (!ExtractMLXArray(env, args[1], &scales)) return NULL;

  mlx_array biases = mlx_array_new();
  if (!ExtractOptionalMLXArray(env, args[2], &biases)) return NULL;

  mlx_optional_int opt_gs = { 0, false };
  if (!ExtractOptionalIntArg(env, args[3], &opt_gs, "dequantize groupSize must be a positive integer")) {
    return NULL;
  }

  mlx_optional_int opt_bits = { 0, false };
  if (!ExtractOptionalIntArg(env, args[4], &opt_bits, "dequantize bits must be a positive integer")) {
    return NULL;
  }

  napi_valuetype dt_type;
  if (napi_typeof(env, args[5], &dt_type) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_DTYPE", "Invalid dequantize dtype argument");
  }

  mlx_optional_dtype opt_dtype = { MLX_FLOAT16, false };
  if (dt_type != napi_null && dt_type != napi_undefined) {
    mlx_dtype dt;
    if (!ExtractDtypeArg(env, args[5], &dt)) return NULL;
    if (dt != MLX_FLOAT16 && dt != MLX_BFLOAT16 && dt != MLX_FLOAT32) {
      return ThrowMLXError(
        env,
        "MLX_ERR_INVALID_DTYPE",
        "dequantize target dtype must be float16, bfloat16, or float32"
      );
    }
    opt_dtype.value = dt;
    opt_dtype.has_value = true;
  }

  char mode[16] = "affine";
  if (!ExtractSafeModeString(
    env,
    args[6],
    mode,
    sizeof(mode),
    "affine",
    "dequantize mode must be a supported quantization mode string"
  )) {
    return NULL;
  }

  mlx_array global_scale = mlx_array_new();
  mlx_array out = mlx_array_new();

  pthread_mutex_lock(&g_eval_mutex);
  int status = mlx_dequantize(
    &out,
    w,
    scales,
    biases,
    opt_gs,
    opt_bits,
    mode,
    global_scale,
    opt_dtype,
    g_gpu_stream
  );
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_QuantizedMatmul(napi_env env, napi_callback_info info) {
  napi_value args[8];
  if (!GetArgs(env, info, 8, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array x, w, scales;
  if (!ExtractMLXArray(env, args[0], &x)) return NULL;
  if (!ExtractMLXArray(env, args[1], &w)) return NULL;
  if (!ExtractMLXArray(env, args[2], &scales)) return NULL;

  mlx_array biases = mlx_array_new();
  if (!ExtractOptionalMLXArray(env, args[3], &biases)) return NULL;

  bool transpose = true;
  if (napi_get_value_bool(env, args[4], &transpose) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "quantizedMatmul transpose must be a boolean");
  }

  mlx_optional_int opt_gs = { 0, false };
  if (!ExtractOptionalIntArg(env, args[5], &opt_gs, "quantizedMatmul groupSize must be a positive integer")) {
    return NULL;
  }

  mlx_optional_int opt_bits = { 0, false };
  if (!ExtractOptionalIntArg(env, args[6], &opt_bits, "quantizedMatmul bits must be a positive integer")) {
    return NULL;
  }

  char mode[16] = "affine";
  if (!ExtractSafeModeString(
    env,
    args[7],
    mode,
    sizeof(mode),
    "affine",
    "quantizedMatmul mode must be a supported quantization mode string"
  )) {
    return NULL;
  }

  mlx_array out = mlx_array_new();

  pthread_mutex_lock(&g_eval_mutex);
  int status = mlx_quantized_matmul(
    &out,
    x,
    w,
    scales,
    biases,
    transpose,
    opt_gs,
    opt_bits,
    mode,
    g_gpu_stream
  );
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_GatherQmm(napi_env env, napi_callback_info info) {
  napi_value args[12];
  if (!GetArgs(env, info, 12, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array x, w, scales;
  if (!ExtractMLXArray(env, args[0], &x)) return NULL;
  if (!ExtractMLXArray(env, args[1], &w)) return NULL;
  if (!ExtractMLXArray(env, args[2], &scales)) return NULL;

  mlx_array biases = { NULL };
  if (!ExtractOptionalMLXArray(env, args[3], &biases)) return NULL;

  mlx_array lhs_indices = { NULL };
  if (!ExtractOptionalMLXArray(env, args[4], &lhs_indices)) return NULL;

  mlx_array rhs_indices = { NULL };
  if (!ExtractOptionalMLXArray(env, args[5], &rhs_indices)) return NULL;

  bool transpose = true;
  if (napi_get_value_bool(env, args[6], &transpose) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "gatherQmm transpose must be a boolean");
  }

  mlx_optional_int opt_gs = { 0, false };
  if (!ExtractOptionalIntArg(env, args[7], &opt_gs, "gatherQmm groupSize must be a positive integer")) {
    return NULL;
  }

  mlx_optional_int opt_bits = { 0, false };
  if (!ExtractOptionalIntArg(env, args[8], &opt_bits, "gatherQmm bits must be a positive integer")) {
    return NULL;
  }

  char mode[16] = "affine";
  if (!ExtractSafeModeString(
    env,
    args[9],
    mode,
    sizeof(mode),
    "affine",
    "gatherQmm mode must be a supported quantization mode string"
  )) {
    return NULL;
  }

  mlx_array global_scale = { NULL };
  if (!ExtractOptionalMLXArray(env, args[10], &global_scale)) return NULL;

  bool sorted_indices = false;
  if (napi_get_value_bool(env, args[11], &sorted_indices) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "gatherQmm sortedIndices must be a boolean");
  }

  mlx_array out = mlx_array_new();

  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_gather_qmm(
    &out,
    x,
    w,
    scales,
    biases,
    lhs_indices,
    rhs_indices,
    transpose,
    opt_gs,
    opt_bits,
    mode,
    global_scale,
    sorted_indices,
    g_gpu_stream
  );
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

// ============================================================================
// CUSTOM APPLE METAL SHADING LANGUAGE (MSL) KERNELS (fastMetalKernel)
// ============================================================================

static bool DestroyMetalKernelResource(MetalKernelResource *res) {
  if (res != NULL && res->alive) {
    if (res->kernel.ctx != NULL) {
      mlx_fast_metal_kernel_free(res->kernel);
      res->kernel.ctx = NULL;
    }
    res->alive = false;
    return true;
  }
  return false;
}

static void GC_FinalizeMetalKernelResource(napi_env env, void *finalize_data, void *finalize_hint) {
  (void)env;
  (void)finalize_hint;
  MetalKernelResource *res = (MetalKernelResource *)finalize_data;
  DestroyMetalKernelResource(res);
  free(res);
}

static bool ExtractMetalKernelResource(napi_env env, napi_value val, MetalKernelResource **out_res) {
  napi_valuetype type;
  if (napi_typeof(env, val, &type) != napi_ok || type != napi_external) {
    ThrowMLXError(env, "MLX_ERR_INVALID_RESOURCE", "Expected a native MetalKernelResource handle");
    return false;
  }

  MetalKernelResource *res = NULL;
  if (napi_get_value_external(env, val, (void **)&res) != napi_ok ||
      res == NULL ||
      res->magic != METAL_KERNEL_RESOURCE_MAGIC) {
    ThrowMLXError(env, "MLX_ERR_INVALID_RESOURCE", "Invalid native MetalKernelResource handle");
    return false;
  }

  if (!res->alive || res->kernel.ctx == NULL) {
    ThrowMLXError(env, "MLX_ERR_DISPOSED", "Cannot execute a disposed MLXMetalKernel");
    return false;
  }

  *out_res = res;
  return true;
}

static bool ExtractHeapUtf8String(
  napi_env env,
  napi_value val,
  bool allow_null_as_empty,
  bool require_non_empty,
  char **out_str,
  const char *err_msg
) {
  *out_str = NULL;
  napi_valuetype t;
  if (napi_typeof(env, val, &t) != napi_ok) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", err_msg);
    return false;
  }
  if (allow_null_as_empty && (t == napi_null || t == napi_undefined)) {
    char *empty = (char *)malloc(1);
    if (empty == NULL) {
      ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Out of memory allocating string");
      return false;
    }
    empty[0] = '\0';
    *out_str = empty;
    return true;
  }
  if (t != napi_string) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", err_msg);
    return false;
  }

  size_t len = 0;
  if (napi_get_value_string_utf8(env, val, NULL, 0, &len) != napi_ok) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", err_msg);
    return false;
  }
  if (require_non_empty && len == 0) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", err_msg);
    return false;
  }

  char *buf = (char *)malloc(len + 1);
  if (buf == NULL) {
    ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Out of memory allocating string");
    return false;
  }
  size_t copied = 0;
  if (napi_get_value_string_utf8(env, val, buf, len + 1, &copied) != napi_ok) {
    free(buf);
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", err_msg);
    return false;
  }
  buf[copied] = '\0';
  *out_str = buf;
  return true;
}

static bool ExtractVectorStringArg(
  napi_env env,
  napi_value js_arr,
  bool allow_empty,
  mlx_vector_string *out_vec,
  uint32_t *out_len,
  const char *err_msg
) {
  *out_vec = (mlx_vector_string){ NULL };
  *out_len = 0;

  bool is_arr = false;
  if (napi_is_array(env, js_arr, &is_arr) != napi_ok || !is_arr) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", err_msg);
    return false;
  }

  uint32_t len = 0;
  if (napi_get_array_length(env, js_arr, &len) != napi_ok || (!allow_empty && len == 0)) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", err_msg);
    return false;
  }

  mlx_vector_string vec = mlx_vector_string_new();
  if (vec.ctx == NULL) {
    ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Failed to allocate mlx_vector_string");
    return false;
  }

  for (uint32_t i = 0; i < len; i++) {
    napi_value elem;
    if (napi_get_element(env, js_arr, i, &elem) != napi_ok) {
      mlx_vector_string_free(vec);
      ThrowMLXError(env, "MLX_ERR_INVALID_ARG", err_msg);
      return false;
    }
    char *item_str = NULL;
    if (!ExtractHeapUtf8String(env, elem, false, true, &item_str, err_msg)) {
      mlx_vector_string_free(vec);
      return false;
    }
    int status = mlx_vector_string_append_value(vec, item_str);
    free(item_str);
    if (status != 0) {
      mlx_vector_string_free(vec);
      ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Failed to append string to mlx_vector_string");
      return false;
    }
  }

  *out_vec = vec;
  *out_len = len;
  return true;
}

static napi_value Export_FastMetalKernelNew(napi_env env, napi_callback_info info) {
  napi_value args[7];
  if (!GetArgs(env, info, 7, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  char *name = NULL;
  char *source = NULL;
  char *header = NULL;
  mlx_vector_string input_names = { NULL };
  mlx_vector_string output_names = { NULL };
  uint32_t num_inputs = 0;
  uint32_t num_outputs = 0;
  napi_value result = NULL;

  if (!ExtractHeapUtf8String(env, args[0], false, true, &name, "fastMetalKernel name must be a non-empty string")) {
    goto cleanup;
  }
  if (!ExtractVectorStringArg(env, args[1], true, &input_names, &num_inputs, "fastMetalKernel inputNames must be an array of non-empty strings")) {
    goto cleanup;
  }
  if (!ExtractVectorStringArg(env, args[2], false, &output_names, &num_outputs, "fastMetalKernel outputNames must be a non-empty array of non-empty strings")) {
    goto cleanup;
  }
  if (!ExtractHeapUtf8String(env, args[3], false, true, &source, "fastMetalKernel source must be a non-empty MSL string")) {
    goto cleanup;
  }
  if (!ExtractHeapUtf8String(env, args[4], true, false, &header, "fastMetalKernel header must be a string")) {
    goto cleanup;
  }

  bool ensure_row_contiguous = true;
  bool atomic_outputs = false;
  if (napi_get_value_bool(env, args[5], &ensure_row_contiguous) != napi_ok ||
      napi_get_value_bool(env, args[6], &atomic_outputs) != napi_ok) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "fastMetalKernel ensureRowContiguous and atomicOutputs must be booleans");
    goto cleanup;
  }

  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  mlx_fast_metal_kernel kernel = mlx_fast_metal_kernel_new(
    name,
    input_names,
    output_names,
    source,
    header,
    ensure_row_contiguous,
    atomic_outputs
  );
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, kernel.ctx == NULL ? 1 : 0, "MLX_ERR_INVALID_ARG")) {
    if (kernel.ctx != NULL) mlx_fast_metal_kernel_free(kernel);
    goto cleanup;
  }

  MetalKernelResource *res = (MetalKernelResource *)malloc(sizeof(MetalKernelResource));
  if (res == NULL) {
    mlx_fast_metal_kernel_free(kernel);
    ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Out of memory allocating MetalKernelResource");
    goto cleanup;
  }

  res->magic = METAL_KERNEL_RESOURCE_MAGIC;
  res->kernel = kernel;
  res->alive = true;
  res->num_inputs = num_inputs;
  res->num_outputs = num_outputs;

  if (napi_create_external(env, res, GC_FinalizeMetalKernelResource, NULL, &result) != napi_ok) {
    DestroyMetalKernelResource(res);
    free(res);
    result = NULL;
    ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Failed to wrap MetalKernelResource external");
    goto cleanup;
  }

cleanup:
  if (input_names.ctx != NULL) mlx_vector_string_free(input_names);
  if (output_names.ctx != NULL) mlx_vector_string_free(output_names);
  if (name != NULL) free(name);
  if (source != NULL) free(source);
  if (header != NULL) free(header);
  return result;
}

static napi_value Export_FreeMetalKernel(napi_env env, napi_callback_info info) {
  napi_value args[1];
  if (!GetArgs(env, info, 1, args)) return NULL;

  napi_valuetype type;
  if (napi_typeof(env, args[0], &type) != napi_ok || type != napi_external) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_RESOURCE", "Expected a native MetalKernelResource handle");
  }

  MetalKernelResource *res = NULL;
  if (napi_get_value_external(env, args[0], (void **)&res) != napi_ok ||
      res == NULL ||
      res->magic != METAL_KERNEL_RESOURCE_MAGIC) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_RESOURCE", "Invalid native MetalKernelResource handle");
  }

  bool freed = DestroyMetalKernelResource(res);
  napi_value out;
  napi_get_boolean(env, freed, &out);
  return out;
}

static napi_value Export_FastMetalKernelApply(napi_env env, napi_callback_info info) {
  napi_value args[9];
  if (!GetArgs(env, info, 9, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  MetalKernelResource *kres = NULL;
  if (!ExtractMetalKernelResource(env, args[0], &kres)) return NULL;

  mlx_vector_array inputs_vec = { NULL };
  mlx_fast_metal_kernel_config cfg = { NULL };
  napi_value result = NULL;

  uint32_t in_len = 0;
  if (!ExtractVectorArrayFromJS(env, args[1], &inputs_vec, &in_len)) {
    goto cleanup;
  }
  if (in_len == 0 && inputs_vec.ctx == NULL) {
    inputs_vec = mlx_vector_array_new();
    if (inputs_vec.ctx == NULL) {
      ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Failed to allocate empty inputs vector");
      goto cleanup;
    }
  }
  if (in_len != kres->num_inputs) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "fastMetalKernel inputs count does not match inputNames length");
    goto cleanup;
  }

  cfg = mlx_fast_metal_kernel_config_new();
  if (cfg.ctx == NULL) {
    ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Failed to allocate mlx_fast_metal_kernel_config");
    goto cleanup;
  }

  // Output shapes & output dtypes
  bool is_shapes_arr = false;
  uint32_t shapes_len = 0;
  if (napi_is_array(env, args[2], &is_shapes_arr) != napi_ok ||
      !is_shapes_arr ||
      napi_get_array_length(env, args[2], &shapes_len) != napi_ok ||
      shapes_len != kres->num_outputs) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "fastMetalKernel outputShapes length must match outputNames length");
    goto cleanup;
  }

  const int *dtype_codes = NULL;
  size_t dtypes_len = 0;
  if (!ExtractRawInt32Array(env, args[3], &dtype_codes, &dtypes_len)) {
    goto cleanup;
  }
  if (dtypes_len != (size_t)kres->num_outputs) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "fastMetalKernel outputDtypes length must match outputNames length");
    goto cleanup;
  }

  for (uint32_t i = 0; i < shapes_len; i++) {
    napi_value js_shape;
    if (napi_get_element(env, args[2], i, &js_shape) != napi_ok) {
      ThrowMLXError(env, "MLX_ERR_SHAPE_MISMATCH", "Failed to read output shape Int32Array");
      goto cleanup;
    }
    const int *shape_ptr = NULL;
    int ndim = 0;
    if (!ExtractShapeInt32(env, js_shape, &shape_ptr, &ndim, NULL)) {
      goto cleanup;
    }
    napi_value js_dt_code;
    napi_create_int32(env, dtype_codes[i], &js_dt_code);
    mlx_dtype out_dt;
    if (!ExtractDtypeArg(env, js_dt_code, &out_dt)) {
      goto cleanup;
    }
    int dummy = 0;
    if (mlx_fast_metal_kernel_config_add_output_arg(
          cfg,
          ndim > 0 ? shape_ptr : &dummy,
          (size_t)ndim,
          out_dt
        ) != 0) {
      ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Failed to configure Metal kernel output argument");
      goto cleanup;
    }
  }

  // Grid & threadgroup 3D sizes
  const int *grid_ptr = NULL;
  size_t grid_len = 0;
  const int *tg_ptr = NULL;
  size_t tg_len = 0;
  if (!ExtractRawInt32Array(env, args[4], &grid_ptr, &grid_len) ||
      !ExtractRawInt32Array(env, args[5], &tg_ptr, &tg_len)) {
    goto cleanup;
  }
  if (grid_len != 3 || grid_ptr[0] < 1 || grid_ptr[1] < 1 || grid_ptr[2] < 1) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "fastMetalKernel grid must contain 3 positive integers >= 1");
    goto cleanup;
  }
  if (tg_len != 3 || tg_ptr[0] < 1 || tg_ptr[1] < 1 || tg_ptr[2] < 1) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "fastMetalKernel threadgroup must contain 3 positive integers >= 1");
    goto cleanup;
  }
  if (mlx_fast_metal_kernel_config_set_grid(cfg, grid_ptr[0], grid_ptr[1], grid_ptr[2]) != 0 ||
      mlx_fast_metal_kernel_config_set_thread_group(cfg, tg_ptr[0], tg_ptr[1], tg_ptr[2]) != 0) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Failed to configure Metal kernel grid/threadgroup");
    goto cleanup;
  }

  // Template args: array of [name: string, kind: 0(dtype)|1(int)|2(bool), val]
  bool is_targs_arr = false;
  if (napi_is_array(env, args[6], &is_targs_arr) != napi_ok || !is_targs_arr) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "fastMetalKernel templateArgs must be a normalized array");
    goto cleanup;
  }
  uint32_t targs_len = 0;
  napi_get_array_length(env, args[6], &targs_len);
  for (uint32_t i = 0; i < targs_len; i++) {
    napi_value entry, name_v, kind_v, val_v;
    if (napi_get_element(env, args[6], i, &entry) != napi_ok ||
        napi_get_element(env, entry, 0, &name_v) != napi_ok ||
        napi_get_element(env, entry, 1, &kind_v) != napi_ok ||
        napi_get_element(env, entry, 2, &val_v) != napi_ok) {
      ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Invalid Metal kernel templateArg tuple");
      goto cleanup;
    }
    char *tname = NULL;
    if (!ExtractHeapUtf8String(env, name_v, false, true, &tname, "Metal kernel template parameter name must be non-empty")) {
      goto cleanup;
    }
    int32_t kind = -1;
    if (napi_get_value_int32(env, kind_v, &kind) != napi_ok) {
      free(tname);
      ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Invalid Metal kernel templateArg kind");
      goto cleanup;
    }
    int t_status = 0;
    if (kind == 0) {
      mlx_dtype t_dt;
      if (!ExtractDtypeArg(env, val_v, &t_dt)) {
        free(tname);
        goto cleanup;
      }
      t_status = mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, tname, t_dt);
    } else if (kind == 1) {
      int32_t t_iv = 0;
      if (napi_get_value_int32(env, val_v, &t_iv) != napi_ok) {
        free(tname);
        ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Metal kernel integer templateArg must be a 32-bit integer");
        goto cleanup;
      }
      t_status = mlx_fast_metal_kernel_config_add_template_arg_int(cfg, tname, (int)t_iv);
    } else if (kind == 2) {
      bool t_bv = false;
      if (napi_get_value_bool(env, val_v, &t_bv) != napi_ok) {
        free(tname);
        ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Metal kernel boolean templateArg must be a boolean");
        goto cleanup;
      }
      t_status = mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, tname, t_bv);
    } else {
      free(tname);
      ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Unsupported Metal kernel templateArg kind");
      goto cleanup;
    }
    free(tname);
    if (t_status != 0) {
      ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Failed to add Metal kernel template argument");
      goto cleanup;
    }
  }

  // Optional initValue
  napi_valuetype init_type;
  if (napi_typeof(env, args[7], &init_type) != napi_ok) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Failed to inspect initValue argument");
    goto cleanup;
  }
  if (init_type != napi_null && init_type != napi_undefined) {
    float init_val = 0.0f;
    if (!ExtractFiniteFloatArg(env, args[7], &init_val, "fastMetalKernel initValue must be a finite number")) {
      goto cleanup;
    }
    if (mlx_fast_metal_kernel_config_set_init_value(cfg, init_val) != 0) {
      ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Failed to set Metal kernel initValue");
      goto cleanup;
    }
  }

  bool verbose = false;
  if (napi_get_value_bool(env, args[8], &verbose) != napi_ok) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "fastMetalKernel verbose must be a boolean");
    goto cleanup;
  }
  mlx_fast_metal_kernel_config_set_verbose(cfg, verbose);

  mlx_vector_array outputs_vec = mlx_vector_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int apply_status = mlx_fast_metal_kernel_apply(
    &outputs_vec,
    kres->kernel,
    inputs_vec,
    cfg,
    g_gpu_stream
  );
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, apply_status, "MLX_ERR_EVAL_FAILED")) {
    if (outputs_vec.ctx != NULL) mlx_vector_array_free(outputs_vec);
    goto cleanup;
  }
  result = WrapVectorArrayToJS(env, outputs_vec);

cleanup:
  if (cfg.ctx != NULL) mlx_fast_metal_kernel_config_free(cfg);
  if (inputs_vec.ctx != NULL) mlx_vector_array_free(inputs_vec);
  return result;
}

napi_status RegisterFastQuantExports(napi_env env, napi_value exports) {
  napi_property_descriptor desc[] = {
    MLX_METHOD("sigmoid", Export_Sigmoid),
    MLX_METHOD("tanh", Export_Tanh),
    MLX_METHOD("erf", Export_Erf),
    MLX_METHOD("tril", Export_Tril),
    MLX_METHOD("triu", Export_Triu),
    MLX_METHOD("fastRmsNorm", Export_FastRmsNorm),
    MLX_METHOD("fastLayerNorm", Export_FastLayerNorm),
    MLX_METHOD("fastRope", Export_FastRope),
    MLX_METHOD("fastScaledDotProductAttention", Export_FastScaledDotProductAttention),
    MLX_METHOD("fastMetalKernelNew", Export_FastMetalKernelNew),
    MLX_METHOD("freeMetalKernel", Export_FreeMetalKernel),
    MLX_METHOD("fastMetalKernelApply", Export_FastMetalKernelApply),
    MLX_METHOD("quantize", Export_Quantize),
    MLX_METHOD("dequantize", Export_Dequantize),
    MLX_METHOD("quantizedMatmul", Export_QuantizedMatmul),
    MLX_METHOD("gatherQmm", Export_GatherQmm)
  };
  return napi_define_properties(env, exports, sizeof(desc) / sizeof(desc[0]), desc);
}

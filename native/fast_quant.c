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
    MLX_METHOD("quantize", Export_Quantize),
    MLX_METHOD("dequantize", Export_Dequantize),
    MLX_METHOD("quantizedMatmul", Export_QuantizedMatmul)
  };
  return napi_define_properties(env, exports, sizeof(desc) / sizeof(desc[0]), desc);
}

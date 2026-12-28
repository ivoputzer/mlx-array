#include "bridge.h"

static inline void SafeFreeArray(mlx_array *arr) {
  if (arr != NULL && arr->ctx != NULL) {
    mlx_array_free(*arr);
    arr->ctx = NULL;
  }
}

static bool IsFloatRandomDtype(mlx_dtype dtype) {
  return dtype == MLX_FLOAT16 || dtype == MLX_BFLOAT16 || dtype == MLX_FLOAT32;
}

static bool IsIntegerRandomDtype(mlx_dtype dtype) {
  switch (dtype) {
    case MLX_UINT8:
    case MLX_UINT16:
    case MLX_UINT32:
    case MLX_INT8:
    case MLX_INT16:
    case MLX_INT32:
    case MLX_INT64:
      return true;
    default:
      return false;
  }
}

static bool ExtractUint64Seed(napi_env env, napi_value val, uint64_t *out_seed) {
  napi_valuetype type;
  if (napi_typeof(env, val, &type) != napi_ok) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Failed to inspect PRNG seed value");
    return false;
  }

  if (type == napi_bigint) {
    uint64_t seed = 0;
    bool lossless = false;
    if (napi_get_value_bigint_uint64(env, val, &seed, &lossless) != napi_ok || !lossless) {
      ThrowMLXError(
        env,
        "MLX_ERR_INVALID_ARG",
        "PRNG seed BigInt must be an unsigned 64-bit integer in [0n, 18446744073709551615n]"
      );
      return false;
    }
    *out_seed = seed;
    return true;
  }

  if (type == napi_number) {
    double raw = 0.0;
    if (napi_get_value_double(env, val, &raw) != napi_ok ||
        !isfinite(raw) ||
        raw < 0.0 ||
        floor(raw) != raw ||
        raw > 9007199254740991.0) {
      ThrowMLXError(
        env,
        "MLX_ERR_INVALID_ARG",
        "PRNG seed number must be a non-negative safe integer; pass BigInt for full uint64 seeds"
      );
      return false;
    }
    *out_seed = (uint64_t)raw;
    return true;
  }

  ThrowMLXError(
    env,
    "MLX_ERR_INVALID_ARG",
    "PRNG seed must be a non-negative safe integer or uint64 BigInt"
  );
  return false;
}

static bool ValidatePRNGKeyArray(napi_env env, mlx_array key) {
  if (mlx_array_dtype(key) != MLX_UINT32) {
    ThrowMLXError(env, "MLX_ERR_INVALID_DTYPE", "PRNG key must have dtype \"uint32\"");
    return false;
  }
  if (mlx_array_ndim(key) != 1 || mlx_array_dim(key, 0) != 2) {
    ThrowMLXError(env, "MLX_ERR_SHAPE_MISMATCH", "PRNG key must have shape [2]");
    return false;
  }
  return true;
}

static bool ExtractRequiredPRNGKey(napi_env env, napi_value val, mlx_array *out_key) {
  if (!ExtractMLXArray(env, val, out_key)) return false;
  return ValidatePRNGKeyArray(env, *out_key);
}

static bool ExtractOptionalPRNGKey(napi_env env, napi_value val, mlx_array *out_key) {
  napi_valuetype type;
  if (napi_typeof(env, val, &type) != napi_ok) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Invalid PRNG key argument");
    return false;
  }
  if (type == napi_null || type == napi_undefined) {
    *out_key = mlx_array_new();
    return true;
  }
  return ExtractRequiredPRNGKey(env, val, out_key);
}

static bool ExtractOptionalMLXArray(napi_env env, napi_value val, mlx_array *out_arr) {
  napi_valuetype type;
  if (napi_typeof(env, val, &type) != napi_ok) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Invalid optional tensor argument");
    return false;
  }
  if (type == napi_null || type == napi_undefined) {
    *out_arr = mlx_array_new();
    return true;
  }
  return ExtractMLXArray(env, val, out_arr);
}

// ============================================================================
// 1. SEED & PRNG KEYS
// ============================================================================

static napi_value Export_RandomSeed(napi_env env, napi_callback_info info) {
  napi_value args[1];
  if (!GetArgs(env, info, 1, args)) return NULL;

  uint64_t seed = 0;
  if (!ExtractUint64Seed(env, args[0], &seed)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_random_seed(seed);
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, "MLX_ERR_EVAL_FAILED")) return NULL;

  napi_value undef;
  napi_get_undefined(env, &undef);
  return undef;
}

static napi_value Export_RandomKey(napi_env env, napi_callback_info info) {
  napi_value args[1];
  if (!GetArgs(env, info, 1, args)) return NULL;

  uint64_t seed = 0;
  if (!ExtractUint64Seed(env, args[0], &seed)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_random_key(&out, seed);
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, "MLX_ERR_EVAL_FAILED")) {
    SafeFreeArray(&out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_RandomSplit(napi_env env, napi_callback_info info) {
  napi_value args[2];
  if (!GetArgs(env, info, 2, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array key;
  if (!ExtractRequiredPRNGKey(env, args[0], &key)) return NULL;

  int32_t num = 0;
  if (napi_get_value_int32(env, args[1], &num) != napi_ok || num < 1 || num > MLX_MAX_RANDOM_SPLIT) {
    return ThrowMLXError(
      env,
      "MLX_ERR_INVALID_ARG",
      "randomSplit num must be an integer in [1, 65536]"
    );
  }

  if (num == 2) {
    mlx_array k0 = mlx_array_new();
    mlx_array k1 = mlx_array_new();

    pthread_mutex_lock(&g_eval_mutex);
    ResetMLXError();
    int status = mlx_random_split(&k0, &k1, key, g_gpu_stream);
    pthread_mutex_unlock(&g_eval_mutex);

    if (!CheckMLXStatus(env, status, "MLX_ERR_EVAL_FAILED")) {
      SafeFreeArray(&k0);
      SafeFreeArray(&k1);
      return NULL;
    }

    napi_value w0 = WrapMLXArray(env, k0);
    if (w0 == NULL) {
      SafeFreeArray(&k1);
      return NULL;
    }
    napi_value w1 = WrapMLXArray(env, k1);
    if (w1 == NULL) {
      return NULL;
    }

    napi_value js_arr;
    napi_create_array_with_length(env, 2, &js_arr);
    napi_set_element(env, js_arr, 0, w0);
    napi_set_element(env, js_arr, 1, w1);
    return js_arr;
  }

  mlx_array split_mat = mlx_array_new();
  mlx_vector_array vec = { NULL };

  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_random_split_num(&split_mat, key, (int)num, g_gpu_stream);
  if (status == 0 && !tls_has_error) {
    status = mlx_unstack_axis(&vec, split_mat, 0, g_gpu_stream);
  }
  pthread_mutex_unlock(&g_eval_mutex);

  SafeFreeArray(&split_mat);

  if (!CheckMLXStatus(env, status, "MLX_ERR_EVAL_FAILED")) {
    if (vec.ctx != NULL) mlx_vector_array_free(vec);
    return NULL;
  }
  return WrapVectorArrayToJS(env, vec);
}

// ============================================================================
// 2. PROBABILITY DISTRIBUTIONS
// ============================================================================

static napi_value Export_RandomUniform(napi_env env, napi_callback_info info) {
  napi_value args[5];
  if (!GetArgs(env, info, 5, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  const int *shape = NULL;
  int ndim = 0;
  if (!ExtractShapeInt32(env, args[0], &shape, &ndim, NULL)) return NULL;

  mlx_array low;
  mlx_array high;
  if (!ExtractMLXArray(env, args[1], &low)) return NULL;
  if (!ExtractMLXArray(env, args[2], &high)) return NULL;

  mlx_dtype dtype;
  if (!ExtractDtypeArg(env, args[3], &dtype)) return NULL;
  if (!IsFloatRandomDtype(dtype)) {
    return ThrowMLXError(
      env,
      "MLX_ERR_INVALID_DTYPE",
      "randomUniform requires a floating-point dtype (\"float16\", \"bfloat16\", or \"float32\")"
    );
  }

  mlx_array key;
  if (!ExtractOptionalPRNGKey(env, args[4], &key)) return NULL;

  int dummy = 0;
  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_random_uniform(
    &out,
    low,
    high,
    ndim > 0 ? shape : &dummy,
    (size_t)ndim,
    dtype,
    key,
    g_gpu_stream
  );
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    SafeFreeArray(&out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_RandomNormal(napi_env env, napi_callback_info info) {
  napi_value args[5];
  if (!GetArgs(env, info, 5, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  const int *shape = NULL;
  int ndim = 0;
  if (!ExtractShapeInt32(env, args[0], &shape, &ndim, NULL)) return NULL;

  mlx_dtype dtype;
  if (!ExtractDtypeArg(env, args[1], &dtype)) return NULL;
  if (!IsFloatRandomDtype(dtype)) {
    return ThrowMLXError(
      env,
      "MLX_ERR_INVALID_DTYPE",
      "randomNormal requires a floating-point dtype (\"float16\", \"bfloat16\", or \"float32\")"
    );
  }

  double loc = 0.0;
  double scale = 1.0;
  if (napi_get_value_double(env, args[2], &loc) != napi_ok ||
      napi_get_value_double(env, args[3], &scale) != napi_ok ||
      !isfinite(loc) || !isfinite(scale)) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "randomNormal requires finite numeric loc and scale");
  }

  mlx_array key;
  if (!ExtractOptionalPRNGKey(env, args[4], &key)) return NULL;

  int dummy = 0;
  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_random_normal(
    &out,
    ndim > 0 ? shape : &dummy,
    (size_t)ndim,
    dtype,
    (float)loc,
    (float)scale,
    key,
    g_gpu_stream
  );
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    SafeFreeArray(&out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_RandomNormalBroadcast(napi_env env, napi_callback_info info) {
  napi_value args[5];
  if (!GetArgs(env, info, 5, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  const int *shape = NULL;
  int ndim = 0;
  if (!ExtractShapeInt32(env, args[0], &shape, &ndim, NULL)) return NULL;

  mlx_dtype dtype;
  if (!ExtractDtypeArg(env, args[1], &dtype)) return NULL;
  if (!IsFloatRandomDtype(dtype)) {
    return ThrowMLXError(
      env,
      "MLX_ERR_INVALID_DTYPE",
      "randomNormal requires a floating-point dtype (\"float16\", \"bfloat16\", or \"float32\")"
    );
  }

  mlx_array loc;
  mlx_array scale;
  mlx_array key;
  if (!ExtractOptionalMLXArray(env, args[2], &loc)) return NULL;
  if (!ExtractOptionalMLXArray(env, args[3], &scale)) return NULL;
  if (!ExtractOptionalPRNGKey(env, args[4], &key)) return NULL;

  int dummy = 0;
  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_random_normal_broadcast(
    &out,
    ndim > 0 ? shape : &dummy,
    (size_t)ndim,
    dtype,
    loc,
    scale,
    key,
    g_gpu_stream
  );
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    SafeFreeArray(&out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_RandomBernoulli(napi_env env, napi_callback_info info) {
  napi_value args[3];
  if (!GetArgs(env, info, 3, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array p;
  if (!ExtractMLXArray(env, args[0], &p)) return NULL;
  if (!IsFloatRandomDtype(mlx_array_dtype(p))) {
    return ThrowMLXError(
      env,
      "MLX_ERR_INVALID_DTYPE",
      "randomBernoulli probability tensor p must have a floating-point dtype"
    );
  }

  const int *shape = NULL;
  int ndim = 0;
  if (!ExtractShapeInt32(env, args[1], &shape, &ndim, NULL)) return NULL;

  mlx_array key;
  if (!ExtractOptionalPRNGKey(env, args[2], &key)) return NULL;

  int dummy = 0;
  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_random_bernoulli(
    &out,
    p,
    ndim > 0 ? shape : &dummy,
    (size_t)ndim,
    key,
    g_gpu_stream
  );
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    SafeFreeArray(&out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_RandomRandint(napi_env env, napi_callback_info info) {
  napi_value args[5];
  if (!GetArgs(env, info, 5, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array low;
  mlx_array high;
  if (!ExtractMLXArray(env, args[0], &low)) return NULL;
  if (!ExtractMLXArray(env, args[1], &high)) return NULL;

  const int *shape = NULL;
  int ndim = 0;
  if (!ExtractShapeInt32(env, args[2], &shape, &ndim, NULL)) return NULL;

  mlx_dtype dtype;
  if (!ExtractDtypeArg(env, args[3], &dtype)) return NULL;
  if (!IsIntegerRandomDtype(dtype)) {
    return ThrowMLXError(
      env,
      "MLX_ERR_INVALID_DTYPE",
      "randomRandint requires an integer dtype"
    );
  }

  mlx_array key;
  if (!ExtractOptionalPRNGKey(env, args[4], &key)) return NULL;

  int dummy = 0;
  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_random_randint(
    &out,
    low,
    high,
    ndim > 0 ? shape : &dummy,
    (size_t)ndim,
    dtype,
    key,
    g_gpu_stream
  );
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    SafeFreeArray(&out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_RandomCategorical(napi_env env, napi_callback_info info) {
  napi_value args[3];
  if (!GetArgs(env, info, 3, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array logits;
  if (!ExtractMLXArray(env, args[0], &logits)) return NULL;

  int32_t axis = -1;
  if (napi_get_value_int32(env, args[1], &axis) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_OUT_OF_BOUNDS", "randomCategorical axis must be an integer");
  }

  mlx_array key;
  if (!ExtractOptionalPRNGKey(env, args[2], &key)) return NULL;

  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_random_categorical(&out, logits, (int)axis, key, g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, "MLX_ERR_OUT_OF_BOUNDS")) {
    SafeFreeArray(&out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_RandomCategoricalNumSamples(napi_env env, napi_callback_info info) {
  napi_value args[4];
  if (!GetArgs(env, info, 4, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array logits;
  if (!ExtractMLXArray(env, args[0], &logits)) return NULL;

  int32_t axis = -1;
  int32_t num_samples = 0;
  if (napi_get_value_int32(env, args[1], &axis) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_OUT_OF_BOUNDS", "randomCategorical axis must be an integer");
  }
  if (napi_get_value_int32(env, args[2], &num_samples) != napi_ok || num_samples < 0) {
    return ThrowMLXError(
      env,
      "MLX_ERR_INVALID_ARG",
      "randomCategorical numSamples must be a non-negative integer"
    );
  }

  mlx_array key;
  if (!ExtractOptionalPRNGKey(env, args[3], &key)) return NULL;

  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_random_categorical_num_samples(
    &out,
    logits,
    (int)axis,
    (int)num_samples,
    key,
    g_gpu_stream
  );
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, "MLX_ERR_OUT_OF_BOUNDS")) {
    SafeFreeArray(&out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_RandomCategoricalShape(napi_env env, napi_callback_info info) {
  napi_value args[4];
  if (!GetArgs(env, info, 4, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array logits;
  if (!ExtractMLXArray(env, args[0], &logits)) return NULL;

  int32_t axis = -1;
  if (napi_get_value_int32(env, args[1], &axis) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_OUT_OF_BOUNDS", "randomCategorical axis must be an integer");
  }

  const int *shape = NULL;
  int ndim = 0;
  if (!ExtractShapeInt32(env, args[2], &shape, &ndim, NULL)) return NULL;

  mlx_array key;
  if (!ExtractOptionalPRNGKey(env, args[3], &key)) return NULL;

  int dummy = 0;
  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_random_categorical_shape(
    &out,
    logits,
    (int)axis,
    ndim > 0 ? shape : &dummy,
    (size_t)ndim,
    key,
    g_gpu_stream
  );
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    SafeFreeArray(&out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

// ============================================================================
// 3. ON-GPU TOKEN SAMPLER HELPERS (TOP-K & TOP-P IN SORTED INDEX SPACE)
// ============================================================================

static napi_value Export_RandomTopKMask(napi_env env, napi_callback_info info) {
  napi_value args[2];
  if (!GetArgs(env, info, 2, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array logits;
  if (!ExtractMLXArray(env, args[0], &logits)) return NULL;

  int32_t k = 0;
  if (napi_get_value_int32(env, args[1], &k) != napi_ok || k <= 0) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "randomTopKMask k must be a positive integer");
  }

  size_t ndim = mlx_array_ndim(logits);
  if (ndim == 0) {
    return ThrowMLXError(env, "MLX_ERR_SHAPE_MISMATCH", "randomTopKMask requires at least a 1D tensor");
  }

  int last_axis = (int)(ndim - 1);
  int vocab_size = mlx_array_dim(logits, last_axis);
  if (k >= vocab_size) {
    mlx_array copy_out = mlx_array_new();
    pthread_mutex_lock(&g_eval_mutex);
    ResetMLXError();
    int c_status = mlx_copy(&copy_out, logits, g_gpu_stream);
    pthread_mutex_unlock(&g_eval_mutex);
    if (!CheckMLXStatus(env, c_status, "MLX_ERR_EVAL_FAILED")) {
      SafeFreeArray(&copy_out);
      return NULL;
    }
    return WrapMLXArray(env, copy_out);
  }

  int *start = (int *)malloc(sizeof(int) * ndim);
  int *stop = (int *)malloc(sizeof(int) * ndim);
  int *strides = (int *)malloc(sizeof(int) * ndim);
  if (start == NULL || stop == NULL || strides == NULL) {
    free(start);
    free(stop);
    free(strides);
    return ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Out of memory in randomTopKMask");
  }

  const int *shape = mlx_array_shape(logits);
  for (size_t d = 0; d < ndim; d++) {
    start[d] = 0;
    stop[d] = ((int)d == last_axis) ? (vocab_size - (int)k) : shape[d];
    strides[d] = 1;
  }

  mlx_array part_idx = mlx_array_new();
  mlx_array mask_idx = mlx_array_new();
  mlx_array neg_inf = mlx_array_new();
  mlx_array out = mlx_array_new();

  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  neg_inf = mlx_array_new_float32(-INFINITY);
  int status = (neg_inf.ctx != NULL && !tls_has_error) ? 0 : 1;
  if (status == 0) {
    status = mlx_argpartition_axis(&part_idx, logits, vocab_size - (int)k, last_axis, g_gpu_stream);
  }
  if (status == 0) {
    status = mlx_slice(&mask_idx, part_idx, start, ndim, stop, ndim, strides, ndim, g_gpu_stream);
  }
  if (status == 0) {
    status = mlx_put_along_axis(&out, logits, mask_idx, neg_inf, last_axis, g_gpu_stream);
  }
  pthread_mutex_unlock(&g_eval_mutex);

  free(start);
  free(stop);
  free(strides);
  SafeFreeArray(&part_idx);
  SafeFreeArray(&mask_idx);
  SafeFreeArray(&neg_inf);

  if (!CheckMLXStatus(env, status, "MLX_ERR_EVAL_FAILED")) {
    SafeFreeArray(&out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_RandomTopPFilter(napi_env env, napi_callback_info info) {
  napi_value args[2];
  if (!GetArgs(env, info, 2, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array logits;
  if (!ExtractMLXArray(env, args[0], &logits)) return NULL;

  double top_p = 1.0;
  if (napi_get_value_double(env, args[1], &top_p) != napi_ok ||
      !isfinite(top_p) || top_p <= 0.0 || top_p > 1.0) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "randomTopPFilter topP must be in (0, 1]");
  }

  size_t ndim = mlx_array_ndim(logits);
  if (ndim == 0) {
    return ThrowMLXError(env, "MLX_ERR_SHAPE_MISMATCH", "randomTopPFilter requires at least a 1D tensor");
  }
  int last_axis = (int)(ndim - 1);
  int vocab_size = mlx_array_dim(logits, last_axis);
  if (vocab_size <= 0) {
    return ThrowMLXError(env, "MLX_ERR_SHAPE_MISMATCH", "randomTopPFilter vocab dimension must be >= 1");
  }

  mlx_array asc_idx = mlx_array_new();
  mlx_array sorted_indices = mlx_array_new();
  mlx_array sorted_logits = mlx_array_new();
  mlx_array sorted_probs = mlx_array_new();
  mlx_array shifted_cumsum = mlx_array_new();
  mlx_array top_p_arr = mlx_array_new();
  mlx_array keep_mask = mlx_array_new();
  mlx_array col_idx = mlx_array_new();
  mlx_array zero_arr = mlx_array_new();
  mlx_array is_first = mlx_array_new();
  mlx_array safe_keep = mlx_array_new();
  mlx_array neg_inf = mlx_array_new();
  mlx_array filtered_logits = mlx_array_new();

  mlx_optional_dtype no_dtype = { MLX_FLOAT32, false };

  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  top_p_arr = mlx_array_new_float32((float)top_p);
  zero_arr = mlx_array_new_int(0);
  neg_inf = mlx_array_new_float32(-INFINITY);

  int status = (top_p_arr.ctx != NULL && zero_arr.ctx != NULL && neg_inf.ctx != NULL && !tls_has_error) ? 0 : 1;
  if (status == 0) status = mlx_argsort_axis(&asc_idx, logits, last_axis, g_gpu_stream);
  if (status == 0) status = mlx_flip_axis(&sorted_indices, asc_idx, last_axis, g_gpu_stream);
  if (status == 0) status = mlx_take_along_axis(&sorted_logits, logits, sorted_indices, last_axis, g_gpu_stream);
  if (status == 0) status = mlx_softmax_axis(&sorted_probs, sorted_logits, last_axis, true, g_gpu_stream);
  // Exclusive forward cumsum equals (inclusive_cumsum - sorted_probs) without float cancellation error
  if (status == 0) {
    status = mlx_cumsum_axis(&shifted_cumsum, sorted_probs, last_axis, false, false, no_dtype, g_gpu_stream);
  }
  if (status == 0) status = mlx_less(&keep_mask, shifted_cumsum, top_p_arr, g_gpu_stream);
  if (status == 0) status = mlx_arange(&col_idx, 0.0, (double)vocab_size, 1.0, MLX_INT32, g_gpu_stream);
  if (status == 0) status = mlx_equal(&is_first, col_idx, zero_arr, g_gpu_stream);
  if (status == 0) status = mlx_logical_or(&safe_keep, keep_mask, is_first, g_gpu_stream);
  if (status == 0) status = mlx_where(&filtered_logits, safe_keep, sorted_logits, neg_inf, g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);

  SafeFreeArray(&asc_idx);
  SafeFreeArray(&sorted_logits);
  SafeFreeArray(&sorted_probs);
  SafeFreeArray(&shifted_cumsum);
  SafeFreeArray(&top_p_arr);
  SafeFreeArray(&keep_mask);
  SafeFreeArray(&col_idx);
  SafeFreeArray(&zero_arr);
  SafeFreeArray(&is_first);
  SafeFreeArray(&safe_keep);
  SafeFreeArray(&neg_inf);

  if (!CheckMLXStatus(env, status, "MLX_ERR_EVAL_FAILED")) {
    SafeFreeArray(&filtered_logits);
    SafeFreeArray(&sorted_indices);
    return NULL;
  }

  napi_value logits_ext = WrapMLXArray(env, filtered_logits);
  if (logits_ext == NULL) {
    SafeFreeArray(&sorted_indices);
    return NULL;
  }
  napi_value indices_ext = WrapMLXArray(env, sorted_indices);
  if (indices_ext == NULL) {
    return NULL;
  }

  napi_value res;
  napi_create_object(env, &res);
  napi_set_named_property(env, res, "sortedLogits", logits_ext);
  napi_set_named_property(env, res, "sortedIndices", indices_ext);
  return res;
}

static napi_value Export_RandomTakeSortedTokens(napi_env env, napi_callback_info info) {
  napi_value args[2];
  if (!GetArgs(env, info, 2, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array sorted_indices;
  mlx_array sampled_idx;
  if (!ExtractMLXArray(env, args[0], &sorted_indices)) return NULL;
  if (!ExtractMLXArray(env, args[1], &sampled_idx)) return NULL;

  mlx_array expanded_idx = mlx_array_new();
  mlx_array gathered = mlx_array_new();
  mlx_array out = mlx_array_new();

  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_expand_dims(&expanded_idx, sampled_idx, -1, g_gpu_stream);
  if (status == 0) status = mlx_take_along_axis(&gathered, sorted_indices, expanded_idx, -1, g_gpu_stream);
  if (status == 0) status = mlx_squeeze_axis(&out, gathered, -1, g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);

  SafeFreeArray(&expanded_idx);
  SafeFreeArray(&gathered);

  if (!CheckMLXStatus(env, status, "MLX_ERR_EVAL_FAILED")) {
    SafeFreeArray(&out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

napi_status RegisterRandomExports(napi_env env, napi_value exports) {
  napi_property_descriptor desc[] = {
    MLX_METHOD("randomSeed", Export_RandomSeed),
    MLX_METHOD("randomKey", Export_RandomKey),
    MLX_METHOD("randomSplit", Export_RandomSplit),
    MLX_METHOD("randomUniform", Export_RandomUniform),
    MLX_METHOD("randomNormal", Export_RandomNormal),
    MLX_METHOD("randomNormalBroadcast", Export_RandomNormalBroadcast),
    MLX_METHOD("randomBernoulli", Export_RandomBernoulli),
    MLX_METHOD("randomRandint", Export_RandomRandint),
    MLX_METHOD("randomCategorical", Export_RandomCategorical),
    MLX_METHOD("randomCategoricalNumSamples", Export_RandomCategoricalNumSamples),
    MLX_METHOD("randomCategoricalShape", Export_RandomCategoricalShape),
    MLX_METHOD("randomTopKMask", Export_RandomTopKMask),
    MLX_METHOD("randomTopPFilter", Export_RandomTopPFilter),
    MLX_METHOD("randomTakeSortedTokens", Export_RandomTakeSortedTokens)
  };
  return napi_define_properties(env, exports, sizeof(desc) / sizeof(desc[0]), desc);
}

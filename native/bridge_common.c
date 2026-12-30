#include "bridge.h"
#include <dlfcn.h>
#include <libgen.h>

_Thread_local char tls_mlx_error[1024];
_Thread_local bool tls_has_error = false;

static pthread_once_t g_eval_mutex_once = PTHREAD_ONCE_INIT;
static pthread_once_t g_metal_once = PTHREAD_ONCE_INIT;
pthread_mutex_t g_eval_mutex;
size_t g_cache_limit = 0;
mlx_stream g_gpu_stream = { NULL };
mlx_stream g_cpu_stream = { NULL };

static void InitEvalMutexOnce(void) {
  pthread_mutexattr_t attr;
  pthread_mutexattr_init(&attr);
  pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE);
  pthread_mutex_init(&g_eval_mutex, &attr);
  pthread_mutexattr_destroy(&attr);
}

void EnsureEvalMutexReady(void) {
  pthread_once(&g_eval_mutex_once, InitEvalMutexOnce);
}

void Bridge_OnMLXError(const char *msg, void *data) {
  (void)data;
  tls_has_error = true;
  snprintf(tls_mlx_error, sizeof(tls_mlx_error), "%s", msg ? msg : "Unknown MLX error");
}

napi_value ThrowMLXError(napi_env env, const char *code, const char *msg) {
  napi_value code_val, msg_val, err;
  napi_create_string_utf8(env, code ? code : "MLX_ERR_EVAL_FAILED", NAPI_AUTO_LENGTH, &code_val);
  napi_create_string_utf8(env, msg ? msg : "Unknown MLX error", NAPI_AUTO_LENGTH, &msg_val);
  napi_create_error(env, code_val, msg_val, &err);
  napi_throw(env, err);
  return NULL;
}

bool CheckMLXStatus(napi_env env, int status, const char *fallback_code) {
  if (status != 0 || tls_has_error) {
    const char *msg = tls_mlx_error[0] != '\0' ? tls_mlx_error : "MLX native operation failed";
    ThrowMLXError(env, fallback_code, msg);
    ResetMLXError();
    return false;
  }
  return true;
}

static void InitMetalRuntimeOnce(void) {
  Dl_info dl_info;
  if (dladdr((void *)InitMetalRuntimeOnce, &dl_info) && dl_info.dli_fname != NULL) {
    char *fname_copy = strdup(dl_info.dli_fname);
    if (fname_copy != NULL) {
      const char *dir = dirname(fname_copy);
      char metallib_path[PATH_MAX];
      int written = snprintf(metallib_path, sizeof(metallib_path), "%s/default.metallib", dir);
      if (written > 0 && (size_t)written < sizeof(metallib_path)) {
        mlx_metal_set_metallib_path(metallib_path);
      }
      free(fname_copy);
    }
  }

  size_t initial_limit = 0;
  size_t dummy = 0;
  if (mlx_set_cache_limit(&initial_limit, SIZE_MAX) == 0) {
    mlx_set_cache_limit(&dummy, initial_limit);
    g_cache_limit = initial_limit;
  }

  mlx_device gpu_dev = mlx_device_new_type(MLX_GPU, 0);
  g_gpu_stream = mlx_stream_new_thread_unsafe(gpu_dev);
  mlx_set_default_stream(g_gpu_stream);
  mlx_device_free(gpu_dev);

  mlx_device cpu_dev = mlx_device_new_type(MLX_CPU, 0);
  g_cpu_stream = mlx_stream_new_thread_unsafe(cpu_dev);
  mlx_device_free(cpu_dev);
}

bool EnsureMetalReady(napi_env env) {
  EnsureEvalMutexReady();
  if (!mlx_bridge_has_metal_device()) {
    ThrowMLXError(
      env,
      "MLX_ERR_NO_METAL_DEVICE",
      "No Apple Silicon Metal GPU device is accessible in the current environment"
    );
    return false;
  }
  pthread_once(&g_metal_once, InitMetalRuntimeOnce);
  ResetMLXError();
  return true;
}

bool DestroyArrayResource(napi_env env, ArrayResource *res) {
  if (res != NULL && res->magic == ARRAY_RESOURCE_MAGIC && res->alive) {
    if (res->arr.ctx != NULL) {
      mlx_array_free(res->arr);
      res->arr.ctx = NULL;
    }
    res->alive = false;
    if (res->tracked_bytes > 0) {
      int64_t adjusted = 0;
      napi_adjust_external_memory(env, -res->tracked_bytes, &adjusted);
      res->tracked_bytes = 0;
    }
    return true;
  }
  return false;
}

static void GC_FinalizeArrayResource(napi_env env, void *finalize_data, void *finalize_hint) {
  (void)finalize_hint;
  ArrayResource *res = (ArrayResource *)finalize_data;
  DestroyArrayResource(env, res);
  free(res);
}

napi_value WrapMLXArray(napi_env env, mlx_array arr) {
  if (arr.ctx == NULL || tls_has_error) {
    const char *msg = tls_mlx_error[0] != '\0' ? tls_mlx_error : "Failed to construct MLX array";
    if (arr.ctx != NULL) mlx_array_free(arr);
    ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", msg);
    ResetMLXError();
    return NULL;
  }

  size_t nbytes = mlx_array_nbytes(arr);
  ArrayResource *res = (ArrayResource *)malloc(sizeof(ArrayResource));
  if (res == NULL) {
    mlx_array_free(arr);
    return ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Out of memory allocating ArrayResource");
  }

  res->magic = ARRAY_RESOURCE_MAGIC;
  res->arr = arr;
  res->alive = true;
  res->tracked_bytes = (int64_t)nbytes;

  if (res->tracked_bytes > 0) {
    int64_t adjusted = 0;
    napi_adjust_external_memory(env, res->tracked_bytes, &adjusted);
  }

  napi_value ext;
  if (napi_create_external(env, res, GC_FinalizeArrayResource, NULL, &ext) != napi_ok) {
    DestroyArrayResource(env, res);
    free(res);
    return ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Failed to create N-API external handle");
  }
  return ext;
}

bool ExtractTypedExternal(
  napi_env env,
  napi_value val,
  uint32_t expected_magic,
  const char *err_msg,
  void **out_ptr
) {
  napi_valuetype type;
  void *raw = NULL;
  if (napi_typeof(env, val, &type) != napi_ok ||
      type != napi_external ||
      napi_get_value_external(env, val, &raw) != napi_ok ||
      raw == NULL ||
      *(const uint32_t *)raw != expected_magic) {
    ThrowMLXError(env, "MLX_ERR_INVALID_RESOURCE", err_msg);
    return false;
  }
  *out_ptr = raw;
  return true;
}

bool ExtractMLXArray(napi_env env, napi_value val, mlx_array *out) {
  ArrayResource *res = NULL;
  if (!ExtractTypedExternal(env, val, ARRAY_RESOURCE_MAGIC, "Invalid native MLXArray resource handle", (void **)&res)) {
    return false;
  }
  if (!res->alive || res->arr.ctx == NULL) {
    ThrowMLXError(env, "MLX_ERR_DISPOSED", "Cannot operate on a disposed MLXArray");
    return false;
  }
  *out = res->arr;
  return true;
}

bool ExtractOptionalMLXArray(napi_env env, napi_value val, mlx_array *out) {
  napi_valuetype type;
  if (napi_typeof(env, val, &type) != napi_ok) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Failed to inspect optional tensor argument");
    return false;
  }
  if (type == napi_null || type == napi_undefined) {
    *out = mlx_array_new();
    return true;
  }
  return ExtractMLXArray(env, val, out);
}

napi_value WrapArrayPairObject(
  napi_env env,
  mlx_array a,
  const char *key_a,
  mlx_array b,
  const char *key_b
) {
  napi_value ext_a = WrapMLXArray(env, a);
  if (ext_a == NULL) {
    SafeFreeArray(&b);
    return NULL;
  }
  napi_value ext_b = WrapMLXArray(env, b);
  if (ext_b == NULL) {
    return NULL;
  }
  napi_value obj;
  if (napi_create_object(env, &obj) != napi_ok ||
      napi_set_named_property(env, obj, key_a, ext_a) != napi_ok ||
      napi_set_named_property(env, obj, key_b, ext_b) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Failed to construct native tensor pair object");
  }
  return obj;
}

bool GetArgsAndData(napi_env env, napi_callback_info info, size_t expected, napi_value *args, void **out_data) {
  size_t argc = expected;
  if (napi_get_cb_info(env, info, &argc, args, NULL, out_data) != napi_ok || argc < expected) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Insufficient arguments passed to native driver");
    return false;
  }
  return true;
}

bool GetArgs(napi_env env, napi_callback_info info, size_t expected, napi_value *args) {
  return GetArgsAndData(env, info, expected, args, NULL);
}

bool ExtractInt32Tuple(napi_env env, const napi_value *vals, size_t count, int32_t *out, const char *err_msg) {
  for (size_t i = 0; i < count; i++) {
    if (napi_get_value_int32(env, vals[i], &out[i]) != napi_ok) {
      ThrowMLXError(env, "MLX_ERR_INVALID_ARG", err_msg);
      return false;
    }
  }
  return true;
}

bool ExtractFiniteFloatArg(napi_env env, napi_value val, float *out, const char *err_msg) {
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

bool ExtractOptionalInt32Axis(napi_env env, napi_value val, bool *out_has_axis, int *out_axis) {
  napi_valuetype ax_type;
  if (napi_typeof(env, val, &ax_type) != napi_ok) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Failed to inspect axis argument");
    return false;
  }
  if (ax_type == napi_null || ax_type == napi_undefined) {
    *out_has_axis = false;
    *out_axis = 0;
    return true;
  }
  int32_t axis = 0;
  if (napi_get_value_int32(env, val, &axis) != napi_ok) {
    ThrowMLXError(env, "MLX_ERR_OUT_OF_BOUNDS", "axis must be an integer or null");
    return false;
  }
  *out_has_axis = true;
  *out_axis = (int)axis;
  return true;
}

bool ExtractOptionalAxesArray(napi_env env, napi_value val, bool *out_has_axes, const int **out_axes, size_t *out_len) {
  napi_valuetype ax_type;
  if (napi_typeof(env, val, &ax_type) != napi_ok) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Failed to inspect axes argument");
    return false;
  }
  if (ax_type == napi_null || ax_type == napi_undefined) {
    *out_has_axes = false;
    *out_axes = NULL;
    *out_len = 0;
    return true;
  }
  if (!ExtractRawInt32Array(env, val, out_axes, out_len)) return false;
  *out_has_axes = true;
  return true;
}

napi_value Export_DispatchedUnaryOp(napi_env env, napi_callback_info info) {
  napi_value args[1];
  const MLXUnaryOpSpec *spec = NULL;
  if (!GetArgsAndData(env, info, 1, args, (void **)&spec) || !EnsureMetalReady(env)) return NULL;

  mlx_array a;
  if (!ExtractMLXArray(env, args[0], &a)) return NULL;

  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = spec->fn(&out, a, spec->use_cpu ? g_cpu_stream : g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, spec->err_code)) {
    SafeFreeArray(&out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

napi_value Export_DispatchedBinaryOp(napi_env env, napi_callback_info info) {
  napi_value args[2];
  const MLXBinaryOpSpec *spec = NULL;
  if (!GetArgsAndData(env, info, 2, args, (void **)&spec) || !EnsureMetalReady(env)) return NULL;

  mlx_array a, b;
  if (!ExtractMLXArray(env, args[0], &a) || !ExtractMLXArray(env, args[1], &b)) return NULL;

  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = spec->fn(&out, a, b, spec->use_cpu ? g_cpu_stream : g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, spec->err_code)) {
    SafeFreeArray(&out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

napi_value Export_DispatchedOptionalAxisOp(napi_env env, napi_callback_info info) {
  napi_value args[2];
  const MLXOptionalAxisOpSpec *spec = NULL;
  if (!GetArgsAndData(env, info, 2, args, (void **)&spec) || !EnsureMetalReady(env)) return NULL;

  mlx_array a;
  bool has_axis = false;
  int axis = 0;
  if (!ExtractMLXArray(env, args[0], &a) || !ExtractOptionalInt32Axis(env, args[1], &has_axis, &axis)) {
    return NULL;
  }

  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = has_axis
    ? spec->axis_fn(&out, a, axis, g_gpu_stream)
    : spec->flat_fn(&out, a, g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, spec->err_code)) {
    SafeFreeArray(&out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

napi_value Export_DispatchedOptionalAxesOp(napi_env env, napi_callback_info info) {
  napi_value args[2];
  const MLXOptionalAxesOpSpec *spec = NULL;
  if (!GetArgsAndData(env, info, 2, args, (void **)&spec) || !EnsureMetalReady(env)) return NULL;

  mlx_array a;
  bool has_axes = false;
  const int *axes = NULL;
  size_t axes_len = 0;
  if (!ExtractMLXArray(env, args[0], &a) ||
      !ExtractOptionalAxesArray(env, args[1], &has_axes, &axes, &axes_len)) {
    return NULL;
  }

  int dummy = 0;
  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = has_axes
    ? spec->axes_fn(&out, a, axes_len > 0 ? axes : &dummy, axes_len, g_gpu_stream)
    : spec->all_fn(&out, a, g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, spec->err_code)) {
    SafeFreeArray(&out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

napi_value Export_DispatchedAxesFlagOp(napi_env env, napi_callback_info info) {
  napi_value args[3];
  const MLXAxesFlagOpSpec *spec = NULL;
  if (!GetArgsAndData(env, info, 3, args, (void **)&spec) || !EnsureMetalReady(env)) return NULL;

  mlx_array a;
  if (!ExtractMLXArray(env, args[0], &a)) return NULL;

  bool flag = false;
  if (napi_get_value_bool(env, args[2], &flag) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Expected a boolean option flag");
  }

  bool has_axes = false;
  const int *axes = NULL;
  size_t axes_len = 0;
  if (!ExtractOptionalAxesArray(env, args[1], &has_axes, &axes, &axes_len)) return NULL;

  int dummy = 0;
  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = has_axes
    ? spec->axes_fn(&out, a, axes_len > 0 ? axes : &dummy, axes_len, flag, g_gpu_stream)
    : spec->all_fn(&out, a, flag, g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, spec->err_code)) {
    SafeFreeArray(&out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

bool IsSupportedMLXArrayDtype(mlx_dtype dt) {
  switch (dt) {
    case MLX_BOOL:
    case MLX_UINT8:
    case MLX_UINT16:
    case MLX_UINT32:
    case MLX_INT8:
    case MLX_INT16:
    case MLX_INT32:
    case MLX_INT64:
    case MLX_FLOAT16:
    case MLX_FLOAT32:
    case MLX_BFLOAT16:
      return true;
    default:
      return false;
  }
}

static bool IsSupportedDtypeCode(int32_t code, mlx_dtype *out_dtype) {
  if (!IsSupportedMLXArrayDtype((mlx_dtype)code)) {
    return false;
  }
  *out_dtype = (mlx_dtype)code;
  return true;
}

bool ExtractDtypeArg(napi_env env, napi_value val, mlx_dtype *out_dtype) {
  int32_t code = -1;
  if (napi_get_value_int32(env, val, &code) != napi_ok) {
    ThrowMLXError(env, "MLX_ERR_INVALID_DTYPE", "Expected integer dtype enum code");
    return false;
  }
  if (code == MLX_FLOAT64) {
    ThrowMLXError(env, "MLX_ERR_FLOAT64_UNSUPPORTED", "Metal GPU does not support float64");
    return false;
  }
  if (!IsSupportedDtypeCode(code, out_dtype)) {
    ThrowMLXError(env, "MLX_ERR_INVALID_DTYPE", "Unsupported MLX dtype enum code");
    return false;
  }
  return true;
}

bool ExtractShapeInt32(napi_env env, napi_value val, const int **out_ptr, int *out_ndim, size_t *out_product) {
  napi_typedarray_type ta_type;
  size_t len = 0;
  void *data = NULL;
  size_t byte_offset = 0;
  if (napi_get_typedarray_info(env, val, &ta_type, &len, &data, NULL, &byte_offset) != napi_ok ||
      ta_type != napi_int32_array) {
    ThrowMLXError(env, "MLX_ERR_SHAPE_MISMATCH", "Shape must be passed as an Int32Array");
    return false;
  }
  if (len > (size_t)MLX_MAX_NDIM) {
    ThrowMLXError(env, "MLX_ERR_SHAPE_MISMATCH", "Shape rank exceeds maximum supported rank (64)");
    return false;
  }

  const int *dims = len > 0 ? (const int *)((const char *)data + byte_offset) : NULL;
  size_t prod = 1;
  // Cap element product at SIZE_MAX / 8 (max itemsize = 8 bytes) so element_count * itemsize never overflows size_t
  const size_t max_elements = SIZE_MAX / 8u;
  for (size_t i = 0; i < len; i++) {
    if (dims[i] < 0) {
      ThrowMLXError(env, "MLX_ERR_SHAPE_MISMATCH", "Tensor shape dimensions must be non-negative");
      return false;
    }
    if (dims[i] > 0 && prod > max_elements / (size_t)dims[i]) {
      ThrowMLXError(env, "MLX_ERR_SHAPE_MISMATCH", "Tensor shape byte size overflows size_t");
      return false;
    }
    prod *= (size_t)dims[i];
  }

  *out_ptr = dims;
  *out_ndim = (int)len;
  if (out_product != NULL) *out_product = prod;
  return true;
}

bool ExtractRawInt32Array(napi_env env, napi_value val, const int **out_ptr, size_t *out_len) {
  napi_typedarray_type ta_type;
  size_t len = 0;
  void *data = NULL;
  size_t byte_offset = 0;
  if (napi_get_typedarray_info(env, val, &ta_type, &len, &data, NULL, &byte_offset) != napi_ok ||
      ta_type != napi_int32_array) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Expected an Int32Array argument");
    return false;
  }
  *out_ptr = len > 0 ? (const int *)((const char *)data + byte_offset) : NULL;
  *out_len = len;
  return true;
}

napi_value WrapVectorArrayToJS(napi_env env, mlx_vector_array vec) {
  size_t count = mlx_vector_array_size(vec);
  napi_value js_arr;
  napi_create_array_with_length(env, count, &js_arr);

  for (size_t i = 0; i < count; i++) {
    mlx_array item = mlx_array_new();
    if (mlx_vector_array_get(&item, vec, i) != 0 || item.ctx == NULL) {
      mlx_vector_array_free(vec);
      return ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Failed to extract element from MLX array vector");
    }
    napi_value wrapped = WrapMLXArray(env, item);
    if (wrapped == NULL) {
      mlx_vector_array_free(vec);
      return NULL;
    }
    napi_set_element(env, js_arr, (uint32_t)i, wrapped);
  }

  mlx_vector_array_free(vec);
  return js_arr;
}

bool ExtractVectorArrayFromJS(napi_env env, napi_value js_arr, mlx_vector_array *out_vec, uint32_t *out_len) {
  bool is_arr = false;
  if (napi_is_array(env, js_arr, &is_arr) != napi_ok || !is_arr) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Expected an array of MLXArray handles");
    return false;
  }

  uint32_t len = 0;
  napi_get_array_length(env, js_arr, &len);
  *out_len = len;
  if (len == 0) {
    *out_vec = (mlx_vector_array){ NULL };
    return true;
  }

  mlx_vector_array vec = mlx_vector_array_new();
  for (uint32_t i = 0; i < len; i++) {
    napi_value elem = NULL;
    if (napi_get_element(env, js_arr, i, &elem) != napi_ok) {
      mlx_vector_array_free(vec);
      return false;
    }
    mlx_array arr;
    if (!ExtractMLXArray(env, elem, &arr)) {
      mlx_vector_array_free(vec);
      return false;
    }
    if (mlx_vector_array_append_value(vec, arr) != 0) {
      mlx_vector_array_free(vec);
      ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Failed to append MLXArray handle to evaluation vector");
      return false;
    }
  }

  *out_vec = vec;
  return true;
}

napi_value CastAndWrapIfNeeded(napi_env env, mlx_array arr, mlx_dtype target_dtype) {
  if (arr.ctx == NULL || tls_has_error) {
    return WrapMLXArray(env, arr);
  }
  if (mlx_array_dtype(arr) == target_dtype) {
    return WrapMLXArray(env, arr);
  }
  mlx_array casted = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  int status = mlx_astype(&casted, arr, target_dtype, g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);
  mlx_array_free(arr);
  if (!CheckMLXStatus(env, status, "MLX_ERR_EVAL_FAILED")) {
    if (casted.ctx != NULL) mlx_array_free(casted);
    return NULL;
  }
  return WrapMLXArray(env, casted);
}

int EvalVectorSafe(const mlx_vector_array vec, char *err_buf, size_t err_buf_len) {
  ResetMLXError();
  pthread_mutex_lock(&g_eval_mutex);
  int status = mlx_async_eval(vec);
  bool had_err = tls_has_error;
  if (status != 0 || had_err) {
    if (err_buf != NULL && err_buf_len > 0) {
      snprintf(err_buf, err_buf_len, "%s", tls_mlx_error[0] != '\0' ? tls_mlx_error : "MLX evaluation failed");
    }
    ResetMLXError();
    pthread_mutex_unlock(&g_eval_mutex);
    return status != 0 ? status : 1;
  }
  pthread_mutex_unlock(&g_eval_mutex);

  size_t count = mlx_vector_array_size(vec);
  for (size_t i = 0; i < count; i++) {
    mlx_array item = mlx_array_new();
    if (mlx_vector_array_get(&item, vec, i) == 0 && item.ctx != NULL) {
      int ws = _mlx_array_wait(item);
      mlx_array_free(item);
      if (ws != 0 || tls_has_error) {
        if (err_buf != NULL && err_buf_len > 0) {
          snprintf(err_buf, err_buf_len, "%s", tls_mlx_error[0] != '\0' ? tls_mlx_error : "MLX GPU wait failed");
        }
        ResetMLXError();
        return ws != 0 ? ws : 1;
      }
    }
  }
  return 0;
}

int EvalSingleSafe(mlx_array arr, char *err_buf, size_t err_buf_len) {
  mlx_vector_array vec = mlx_vector_array_new_value(arr);
  int status = EvalVectorSafe(vec, err_buf, err_buf_len);
  mlx_vector_array_free(vec);
  return status;
}

void SetObjectDouble(napi_env env, napi_value obj, const char *key, double val) {
  napi_value v;
  napi_create_double(env, val, &v);
  napi_set_named_property(env, obj, key, v);
}

void SetObjectString(napi_env env, napi_value obj, const char *key, const char *val) {
  napi_value v;
  napi_create_string_utf8(env, val ? val : "", NAPI_AUTO_LENGTH, &v);
  napi_set_named_property(env, obj, key, v);
}

bool DefineOwnPropertyValue(napi_env env, napi_value obj, const char *key, napi_value val) {
  if (key == NULL || val == NULL) return false;
  napi_property_descriptor desc = {
    key,
    NULL,
    NULL,
    NULL,
    NULL,
    val,
    (napi_property_attributes)(napi_writable | napi_enumerable | napi_configurable),
    NULL
  };
  return napi_define_properties(env, obj, 1, &desc) == napi_ok;
}

bool DefineOwnPropertyString(napi_env env, napi_value obj, const char *key, const char *val) {
  if (key == NULL) return false;
  napi_value str_val = NULL;
  if (napi_create_string_utf8(env, val ? val : "", NAPI_AUTO_LENGTH, &str_val) != napi_ok) {
    return false;
  }
  return DefineOwnPropertyValue(env, obj, key, str_val);
}

bool ExtractUTF8FixedNoNul(
  napi_env env,
  napi_value val,
  bool allow_null_default,
  const char *default_str,
  bool require_non_empty,
  char *buf,
  size_t buf_size,
  const char *err_msg
) {
  if (buf == NULL || buf_size == 0) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", err_msg ? err_msg : "Invalid string buffer");
    return false;
  }
  napi_valuetype t;
  if (napi_typeof(env, val, &t) != napi_ok) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", err_msg ? err_msg : "Invalid string argument");
    return false;
  }
  if (allow_null_default && (t == napi_null || t == napi_undefined)) {
    const char *def = default_str != NULL ? default_str : "";
    size_t def_len = strlen(def);
    if (def_len >= buf_size) {
      ThrowMLXError(env, "MLX_ERR_INVALID_ARG", err_msg ? err_msg : "Default string exceeds buffer");
      return false;
    }
    memcpy(buf, def, def_len + 1);
    return true;
  }
  if (t != napi_string) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", err_msg ? err_msg : "Expected a string argument");
    return false;
  }

  size_t str_len = 0;
  if (napi_get_value_string_utf8(env, val, NULL, 0, &str_len) != napi_ok) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", err_msg ? err_msg : "Failed to inspect UTF-8 string length");
    return false;
  }
  if ((require_non_empty && str_len == 0) || str_len >= buf_size) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", err_msg ? err_msg : "Invalid string length");
    return false;
  }

  size_t copied = 0;
  if (napi_get_value_string_utf8(env, val, buf, buf_size, &copied) != napi_ok || copied != str_len) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", err_msg ? err_msg : "Failed to read UTF-8 string");
    return false;
  }
  buf[copied] = '\0';
  if (memchr(buf, '\0', copied) != NULL) {
    buf[0] = '\0';
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "String argument must not contain embedded NUL bytes");
    return false;
  }
  return true;
}

bool ExtractUTF8HeapNoNul(
  napi_env env,
  napi_value val,
  bool allow_null_empty,
  bool require_non_empty,
  char **out_str,
  const char *err_msg
) {
  *out_str = NULL;
  napi_valuetype t;
  if (napi_typeof(env, val, &t) != napi_ok) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", err_msg ? err_msg : "Invalid string argument");
    return false;
  }
  if (allow_null_empty && (t == napi_null || t == napi_undefined)) {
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
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", err_msg ? err_msg : "Expected a string argument");
    return false;
  }

  size_t str_len = 0;
  if (napi_get_value_string_utf8(env, val, NULL, 0, &str_len) != napi_ok) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", err_msg ? err_msg : "Failed to inspect UTF-8 string length");
    return false;
  }
  if (require_non_empty && str_len == 0) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", err_msg ? err_msg : "String argument must be non-empty");
    return false;
  }
  if (str_len == SIZE_MAX) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "String length overflows size_t");
    return false;
  }

  char *buf = (char *)malloc(str_len + 1);
  if (buf == NULL) {
    ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Out of memory allocating string");
    return false;
  }

  size_t copied = 0;
  if (napi_get_value_string_utf8(env, val, buf, str_len + 1, &copied) != napi_ok || copied != str_len) {
    free(buf);
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", err_msg ? err_msg : "Failed to read UTF-8 string");
    return false;
  }
  buf[copied] = '\0';
  if (memchr(buf, '\0', copied) != NULL) {
    free(buf);
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "String argument must not contain embedded NUL bytes");
    return false;
  }
  *out_str = buf;
  return true;
}

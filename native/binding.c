#include <node_api.h>
#include <dlfcn.h>
#include <libgen.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "mlx/c/mlx.h"

extern bool mlx_bridge_has_metal_device(void);

#define ARRAY_RESOURCE_MAGIC 0x4D4C5841u

typedef struct {
  uint32_t magic;
  mlx_array arr;
  bool alive;
  int64_t tracked_bytes;
} ArrayResource;

// ============================================================================
// 1. THREAD-LOCAL MLX ERROR TRAPPING & LAZY METAL BOOTSTRAP
// ============================================================================

static _Thread_local char tls_mlx_error[1024];
static _Thread_local bool tls_has_error = false;

static pthread_once_t g_metal_once = PTHREAD_ONCE_INIT;
static size_t g_cache_limit = 0;
static mlx_stream g_gpu_stream = { NULL };

static napi_value init(napi_env env, napi_value exports);

static void Bridge_OnMLXError(const char *msg, void *data) {
  (void)data;
  tls_has_error = true;
  snprintf(tls_mlx_error, sizeof(tls_mlx_error), "%s", msg ? msg : "Unknown MLX error");
}

static inline void ResetMLXError(void) {
  tls_has_error = false;
  tls_mlx_error[0] = '\0';
}

static napi_value ThrowMLXError(napi_env env, const char *code, const char *msg) {
  napi_value code_val, msg_val, err;
  napi_create_string_utf8(env, code ? code : "MLX_ERR_EVAL_FAILED", NAPI_AUTO_LENGTH, &code_val);
  napi_create_string_utf8(env, msg ? msg : "Unknown MLX error", NAPI_AUTO_LENGTH, &msg_val);
  napi_create_error(env, code_val, msg_val, &err);
  napi_throw(env, err);
  return NULL;
}

static bool CheckMLXStatus(napi_env env, int status, const char *fallback_code) {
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
  if (dladdr((void *)init, &dl_info) && dl_info.dli_fname != NULL) {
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

  g_gpu_stream = mlx_default_gpu_stream_new();
}

static bool EnsureMetalReady(napi_env env) {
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

// ============================================================================
// 2. ARRAY RESOURCE LIFECYCLE, TOMBSTONING & EXTERNAL MEMORY ACCOUNTING
// ============================================================================

static bool DestroyArrayResource(napi_env env, ArrayResource *res) {
  if (res != NULL && res->alive) {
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

static napi_value WrapMLXArray(napi_env env, mlx_array arr) {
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

static bool ExtractMLXArray(napi_env env, napi_value val, mlx_array *out) {
  napi_valuetype type;
  if (napi_typeof(env, val, &type) != napi_ok || type != napi_external) {
    ThrowMLXError(env, "MLX_ERR_INVALID_RESOURCE", "Expected a native MLXArray resource handle");
    return false;
  }

  ArrayResource *res = NULL;
  if (napi_get_value_external(env, val, (void **)&res) != napi_ok ||
      res == NULL ||
      res->magic != ARRAY_RESOURCE_MAGIC) {
    ThrowMLXError(env, "MLX_ERR_INVALID_RESOURCE", "Invalid native MLXArray resource handle");
    return false;
  }

  if (!res->alive || res->arr.ctx == NULL) {
    ThrowMLXError(env, "MLX_ERR_DISPOSED", "Cannot operate on a disposed MLXArray");
    return false;
  }

  *out = res->arr;
  return true;
}

// ============================================================================
// 3. N-API ARGUMENT & DTYPE HELPERS
// ============================================================================

static bool GetArgs(napi_env env, napi_callback_info info, size_t expected, napi_value *args) {
  size_t argc = expected;
  if (napi_get_cb_info(env, info, &argc, args, NULL, NULL) != napi_ok || argc < expected) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Insufficient arguments passed to native driver");
    return false;
  }
  return true;
}

static bool IsSupportedDtypeCode(int32_t code, mlx_dtype *out_dtype) {
  switch (code) {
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
      *out_dtype = (mlx_dtype)code;
      return true;
    default:
      return false;
  }
}

static bool ExtractDtypeArg(napi_env env, napi_value val, mlx_dtype *out_dtype) {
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

static bool ExtractShapeInt32(napi_env env, napi_value val, const int **out_ptr, int *out_ndim, size_t *out_product) {
  napi_typedarray_type ta_type;
  size_t len = 0;
  void *data = NULL;
  size_t byte_offset = 0;
  if (napi_get_typedarray_info(env, val, &ta_type, &len, &data, NULL, &byte_offset) != napi_ok ||
      ta_type != napi_int32_array) {
    ThrowMLXError(env, "MLX_ERR_SHAPE_MISMATCH", "Shape must be passed as an Int32Array");
    return false;
  }

  const int *dims = len > 0 ? (const int *)((const char *)data + byte_offset) : NULL;
  size_t prod = 1;
  for (size_t i = 0; i < len; i++) {
    if (dims[i] < 0) {
      ThrowMLXError(env, "MLX_ERR_SHAPE_MISMATCH", "Tensor shape dimensions must be non-negative");
      return false;
    }
    prod *= (size_t)dims[i];
  }

  *out_ptr = dims;
  *out_ndim = (int)len;
  if (out_product != NULL) *out_product = prod;
  return true;
}

static napi_value CastAndWrapIfNeeded(napi_env env, mlx_array arr, mlx_dtype target_dtype) {
  if (arr.ctx == NULL || tls_has_error) {
    return WrapMLXArray(env, arr);
  }
  if (mlx_array_dtype(arr) == target_dtype) {
    return WrapMLXArray(env, arr);
  }
  mlx_array casted = mlx_array_new();
  int status = mlx_astype(&casted, arr, target_dtype, g_gpu_stream);
  mlx_array_free(arr);
  if (!CheckMLXStatus(env, status, "MLX_ERR_EVAL_FAILED")) {
    if (casted.ctx != NULL) mlx_array_free(casted);
    return NULL;
  }
  return WrapMLXArray(env, casted);
}

static void SetObjectDouble(napi_env env, napi_value obj, const char *key, double val) {
  napi_value v;
  napi_create_double(env, val, &v);
  napi_set_named_property(env, obj, key, v);
}

static void SetObjectString(napi_env env, napi_value obj, const char *key, const char *val) {
  napi_value v;
  napi_create_string_utf8(env, val ? val : "", NAPI_AUTO_LENGTH, &v);
  napi_set_named_property(env, obj, key, v);
}

static bool ExtractByteLimitArg(napi_env env, napi_callback_info info, size_t *out_bytes) {
  size_t argc = 1;
  napi_value args[1];
  if (napi_get_cb_info(env, info, &argc, args, NULL, NULL) != napi_ok || argc < 1) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Expected a non-negative integer byte limit");
    return false;
  }

  napi_valuetype type;
  if (napi_typeof(env, args[0], &type) != napi_ok || type != napi_number) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Byte limit must be a finite non-negative integer");
    return false;
  }

  double raw = 0.0;
  if (napi_get_value_double(env, args[0], &raw) != napi_ok ||
      !isfinite(raw) ||
      raw < 0.0 ||
      floor(raw) != raw ||
      raw > 9007199254740991.0) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Byte limit must be a safe non-negative integer");
    return false;
  }

  *out_bytes = (size_t)raw;
  return true;
}

// ============================================================================
// 4. MILESTONE 1 EXPORTS: DEVICE & MEMORY METRICS
// ============================================================================

static napi_value Export_IsMetalAvailable(napi_env env, napi_callback_info info) {
  (void)info;
  napi_value res;
  napi_get_boolean(env, mlx_bridge_has_metal_device(), &res);
  return res;
}

static napi_value Export_DeviceInfo(napi_env env, napi_callback_info info) {
  (void)info;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_device dev = mlx_device_new_type(MLX_GPU, 0);
  if (!CheckMLXStatus(env, 0, "MLX_ERR_NO_METAL_DEVICE")) {
    return NULL;
  }

  mlx_device_info dev_info = mlx_device_info_new();
  int status = mlx_device_info_get(&dev_info, dev);
  if (!CheckMLXStatus(env, status, "MLX_ERR_NO_METAL_DEVICE")) {
    mlx_device_info_free(dev_info);
    mlx_device_free(dev);
    return NULL;
  }

  const char *device_name = "";
  const char *architecture = "";
  size_t max_buffer_len = 0;
  size_t max_working_set = 0;
  size_t memory_size = 0;
  size_t resource_limit = 0;

  mlx_device_info_get_string(&device_name, dev_info, "device_name");
  mlx_device_info_get_string(&architecture, dev_info, "architecture");
  mlx_device_info_get_size(&max_buffer_len, dev_info, "max_buffer_length");
  mlx_device_info_get_size(&max_working_set, dev_info, "max_recommended_working_set_size");
  mlx_device_info_get_size(&memory_size, dev_info, "memory_size");
  mlx_device_info_get_size(&resource_limit, dev_info, "resource_limit");
  ResetMLXError();

  napi_value obj;
  napi_create_object(env, &obj);
  SetObjectString(env, obj, "deviceName", device_name);
  SetObjectString(env, obj, "architecture", architecture);
  SetObjectDouble(env, obj, "maxBufferLength", (double)max_buffer_len);
  SetObjectDouble(env, obj, "maxRecommendedWorkingSetSize", (double)max_working_set);
  SetObjectDouble(env, obj, "memorySize", (double)memory_size);
  SetObjectDouble(env, obj, "resourceLimit", (double)resource_limit);

  mlx_device_info_free(dev_info);
  mlx_device_free(dev);
  return obj;
}

static napi_value Export_MemorySnapshot(napi_env env, napi_callback_info info) {
  (void)info;
  if (!EnsureMetalReady(env)) return NULL;

  size_t active = 0;
  size_t cache = 0;
  size_t peak = 0;
  size_t memory_limit = 0;

  if (!CheckMLXStatus(env, mlx_get_active_memory(&active), "MLX_ERR_EVAL_FAILED")) return NULL;
  if (!CheckMLXStatus(env, mlx_get_cache_memory(&cache), "MLX_ERR_EVAL_FAILED")) return NULL;
  if (!CheckMLXStatus(env, mlx_get_peak_memory(&peak), "MLX_ERR_EVAL_FAILED")) return NULL;
  if (!CheckMLXStatus(env, mlx_get_memory_limit(&memory_limit), "MLX_ERR_EVAL_FAILED")) return NULL;

  napi_value obj;
  napi_create_object(env, &obj);
  SetObjectDouble(env, obj, "active", (double)active);
  SetObjectDouble(env, obj, "cache", (double)cache);
  SetObjectDouble(env, obj, "peak", (double)peak);
  SetObjectDouble(env, obj, "memoryLimit", (double)memory_limit);
  SetObjectDouble(env, obj, "cacheLimit", (double)g_cache_limit);
  return obj;
}

static napi_value Export_ResetPeakMemory(napi_env env, napi_callback_info info) {
  (void)info;
  if (!EnsureMetalReady(env)) return NULL;
  if (!CheckMLXStatus(env, mlx_reset_peak_memory(), "MLX_ERR_EVAL_FAILED")) return NULL;

  napi_value undef;
  napi_get_undefined(env, &undef);
  return undef;
}

static napi_value Export_ClearCache(napi_env env, napi_callback_info info) {
  (void)info;
  if (!EnsureMetalReady(env)) return NULL;
  if (!CheckMLXStatus(env, mlx_clear_cache(), "MLX_ERR_EVAL_FAILED")) return NULL;

  napi_value undef;
  napi_get_undefined(env, &undef);
  return undef;
}

static napi_value Export_SetCacheLimit(napi_env env, napi_callback_info info) {
  size_t limit = 0;
  if (!ExtractByteLimitArg(env, info, &limit)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  size_t prev = 0;
  if (!CheckMLXStatus(env, mlx_set_cache_limit(&prev, limit), "MLX_ERR_EVAL_FAILED")) return NULL;
  g_cache_limit = limit;

  napi_value res;
  napi_create_double(env, (double)prev, &res);
  return res;
}

static napi_value Export_SetMemoryLimit(napi_env env, napi_callback_info info) {
  size_t limit = 0;
  if (!ExtractByteLimitArg(env, info, &limit)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  size_t prev = 0;
  if (!CheckMLXStatus(env, mlx_set_memory_limit(&prev, limit), "MLX_ERR_EVAL_FAILED")) return NULL;

  napi_value res;
  napi_create_double(env, (double)prev, &res);
  return res;
}

// ============================================================================
// 5. MILESTONE 2 EXPORTS: ARRAY LIFECYCLE, METADATA & CREATION
// ============================================================================

static napi_value Export_FreeArray(napi_env env, napi_callback_info info) {
  napi_value args[1];
  if (!GetArgs(env, info, 1, args)) return NULL;

  napi_valuetype type;
  if (napi_typeof(env, args[0], &type) != napi_ok || type != napi_external) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_RESOURCE", "Expected a native MLXArray resource handle");
  }

  ArrayResource *res = NULL;
  if (napi_get_value_external(env, args[0], (void **)&res) != napi_ok ||
      res == NULL ||
      res->magic != ARRAY_RESOURCE_MAGIC) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_RESOURCE", "Invalid native MLXArray resource handle");
  }

  bool freed = DestroyArrayResource(env, res);
  napi_value out;
  napi_get_boolean(env, freed, &out);
  return out;
}

static napi_value Export_ArrayShape(napi_env env, napi_callback_info info) {
  napi_value args[1];
  if (!GetArgs(env, info, 1, args)) return NULL;

  mlx_array arr;
  if (!ExtractMLXArray(env, args[0], &arr)) return NULL;

  size_t ndim = mlx_array_ndim(arr);
  const int *shape = mlx_array_shape(arr);

  napi_value js_arr;
  napi_create_array_with_length(env, ndim, &js_arr);
  for (size_t i = 0; i < ndim; i++) {
    napi_value dim_val;
    napi_create_int32(env, shape[i], &dim_val);
    napi_set_element(env, js_arr, (uint32_t)i, dim_val);
  }
  return js_arr;
}

static napi_value Export_ArrayDtype(napi_env env, napi_callback_info info) {
  napi_value args[1];
  if (!GetArgs(env, info, 1, args)) return NULL;

  mlx_array arr;
  if (!ExtractMLXArray(env, args[0], &arr)) return NULL;

  napi_value res;
  napi_create_int32(env, (int32_t)mlx_array_dtype(arr), &res);
  return res;
}

static napi_value Export_ArraySize(napi_env env, napi_callback_info info) {
  napi_value args[1];
  if (!GetArgs(env, info, 1, args)) return NULL;

  mlx_array arr;
  if (!ExtractMLXArray(env, args[0], &arr)) return NULL;

  napi_value res;
  napi_create_double(env, (double)mlx_array_size(arr), &res);
  return res;
}

static napi_value Export_ArrayItemsize(napi_env env, napi_callback_info info) {
  napi_value args[1];
  if (!GetArgs(env, info, 1, args)) return NULL;

  mlx_array arr;
  if (!ExtractMLXArray(env, args[0], &arr)) return NULL;

  napi_value res;
  napi_create_int32(env, (int32_t)mlx_array_itemsize(arr), &res);
  return res;
}

static napi_value Export_ArrayNbytes(napi_env env, napi_callback_info info) {
  napi_value args[1];
  if (!GetArgs(env, info, 1, args)) return NULL;

  mlx_array arr;
  if (!ExtractMLXArray(env, args[0], &arr)) return NULL;

  napi_value res;
  napi_create_double(env, (double)mlx_array_nbytes(arr), &res);
  return res;
}

static napi_value Export_FromTypedArray(napi_env env, napi_callback_info info) {
  napi_value args[4];
  if (!GetArgs(env, info, 4, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  napi_typedarray_type ta_type;
  size_t length = 0;
  void *data = NULL;
  size_t byte_offset = 0;
  if (napi_get_typedarray_info(env, args[0], &ta_type, &length, &data, NULL, &byte_offset) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "First argument must be a TypedArray");
  }
  if (ta_type == napi_float64_array) {
    return ThrowMLXError(env, "MLX_ERR_FLOAT64_UNSUPPORTED", "Metal GPU does not support Float64Array");
  }

  const int *shape = NULL;
  int ndim = 0;
  size_t expected_size = 0;
  if (!ExtractShapeInt32(env, args[1], &shape, &ndim, &expected_size)) return NULL;

  if (length != expected_size) {
    return ThrowMLXError(
      env,
      "MLX_ERR_SHAPE_MISMATCH",
      "TypedArray element length does not match shape product"
    );
  }

  mlx_dtype src_dtype;
  mlx_dtype target_dtype;
  if (!ExtractDtypeArg(env, args[2], &src_dtype)) return NULL;
  if (!ExtractDtypeArg(env, args[3], &target_dtype)) return NULL;

  int empty_shape_dummy = 0;
  const int *safe_shape = ndim > 0 ? shape : &empty_shape_dummy;
  uint64_t empty_data_dummy = 0;
  const void *raw_ptr = (data != NULL && length > 0)
    ? (const void *)((const char *)data + byte_offset)
    : (const void *)&empty_data_dummy;

  mlx_array arr = mlx_array_new_data(raw_ptr, safe_shape, ndim, src_dtype);
  return CastAndWrapIfNeeded(env, arr, target_dtype);
}

static napi_value Export_FromScalarBool(napi_env env, napi_callback_info info) {
  napi_value args[2];
  if (!GetArgs(env, info, 2, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  bool val = false;
  if (napi_get_value_bool(env, args[0], &val) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Expected a boolean scalar");
  }
  mlx_dtype target_dtype;
  if (!ExtractDtypeArg(env, args[1], &target_dtype)) return NULL;

  mlx_array arr = mlx_array_new_bool(val);
  return CastAndWrapIfNeeded(env, arr, target_dtype);
}

static napi_value Export_FromScalarInt(napi_env env, napi_callback_info info) {
  napi_value args[2];
  if (!GetArgs(env, info, 2, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  int32_t val = 0;
  if (napi_get_value_int32(env, args[0], &val) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Expected a 32-bit integer scalar");
  }
  mlx_dtype target_dtype;
  if (!ExtractDtypeArg(env, args[1], &target_dtype)) return NULL;

  mlx_array arr = mlx_array_new_int((int)val);
  return CastAndWrapIfNeeded(env, arr, target_dtype);
}

static napi_value Export_FromScalarFloat(napi_env env, napi_callback_info info) {
  napi_value args[2];
  if (!GetArgs(env, info, 2, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  double val = 0.0;
  if (napi_get_value_double(env, args[0], &val) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Expected a numeric scalar");
  }
  mlx_dtype target_dtype;
  if (!ExtractDtypeArg(env, args[1], &target_dtype)) return NULL;

  mlx_array arr = mlx_array_new_float32((float)val);
  return CastAndWrapIfNeeded(env, arr, target_dtype);
}

static napi_value Export_Zeros(napi_env env, napi_callback_info info) {
  napi_value args[2];
  if (!GetArgs(env, info, 2, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  const int *shape = NULL;
  int ndim = 0;
  if (!ExtractShapeInt32(env, args[0], &shape, &ndim, NULL)) return NULL;

  mlx_dtype dtype;
  if (!ExtractDtypeArg(env, args[1], &dtype)) return NULL;

  mlx_array out = mlx_array_new();
  int status = mlx_zeros(&out, shape, (size_t)ndim, dtype, g_gpu_stream);
  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_Ones(napi_env env, napi_callback_info info) {
  napi_value args[2];
  if (!GetArgs(env, info, 2, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  const int *shape = NULL;
  int ndim = 0;
  if (!ExtractShapeInt32(env, args[0], &shape, &ndim, NULL)) return NULL;

  mlx_dtype dtype;
  if (!ExtractDtypeArg(env, args[1], &dtype)) return NULL;

  mlx_array out = mlx_array_new();
  int status = mlx_ones(&out, shape, (size_t)ndim, dtype, g_gpu_stream);
  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_Full(napi_env env, napi_callback_info info) {
  napi_value args[3];
  if (!GetArgs(env, info, 3, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  const int *shape = NULL;
  int ndim = 0;
  if (!ExtractShapeInt32(env, args[0], &shape, &ndim, NULL)) return NULL;

  mlx_array vals;
  if (!ExtractMLXArray(env, args[1], &vals)) return NULL;

  mlx_dtype dtype;
  if (!ExtractDtypeArg(env, args[2], &dtype)) return NULL;

  mlx_array out = mlx_array_new();
  int status = mlx_full(&out, shape, (size_t)ndim, vals, dtype, g_gpu_stream);
  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_Arange(napi_env env, napi_callback_info info) {
  napi_value args[4];
  if (!GetArgs(env, info, 4, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  double start = 0.0;
  double stop = 0.0;
  double step = 0.0;
  if (napi_get_value_double(env, args[0], &start) != napi_ok ||
      napi_get_value_double(env, args[1], &stop) != napi_ok ||
      napi_get_value_double(env, args[2], &step) != napi_ok ||
      !isfinite(start) || !isfinite(stop) || !isfinite(step) || step == 0.0) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "arange requires finite start, stop, and non-zero step");
  }

  mlx_dtype dtype;
  if (!ExtractDtypeArg(env, args[3], &dtype)) return NULL;

  mlx_array out = mlx_array_new();
  int status = mlx_arange(&out, start, stop, step, dtype, g_gpu_stream);
  if (!CheckMLXStatus(env, status, "MLX_ERR_INVALID_ARG")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_Linspace(napi_env env, napi_callback_info info) {
  napi_value args[4];
  if (!GetArgs(env, info, 4, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  double start = 0.0;
  double stop = 0.0;
  int32_t num = 0;
  if (napi_get_value_double(env, args[0], &start) != napi_ok ||
      napi_get_value_double(env, args[1], &stop) != napi_ok ||
      napi_get_value_int32(env, args[2], &num) != napi_ok ||
      !isfinite(start) || !isfinite(stop) || num < 0) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "linspace requires finite start/stop and non-negative integer num");
  }

  mlx_dtype dtype;
  if (!ExtractDtypeArg(env, args[3], &dtype)) return NULL;

  mlx_array out = mlx_array_new();
  int status = mlx_linspace(&out, start, stop, (int)num, dtype, g_gpu_stream);
  if (!CheckMLXStatus(env, status, "MLX_ERR_INVALID_ARG")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_Eye(napi_env env, napi_callback_info info) {
  napi_value args[4];
  if (!GetArgs(env, info, 4, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  int32_t n = 0;
  int32_t m = 0;
  int32_t k = 0;
  if (napi_get_value_int32(env, args[0], &n) != napi_ok ||
      napi_get_value_int32(env, args[1], &m) != napi_ok ||
      napi_get_value_int32(env, args[2], &k) != napi_ok ||
      n < 0 || m < 0) {
    return ThrowMLXError(env, "MLX_ERR_SHAPE_MISMATCH", "eye requires non-negative integer dimensions n and m");
  }

  mlx_dtype dtype;
  if (!ExtractDtypeArg(env, args[3], &dtype)) return NULL;

  mlx_array out = mlx_array_new();
  int status = mlx_eye(&out, (int)n, (int)m, (int)k, dtype, g_gpu_stream);
  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

// ============================================================================
// 6. MODULE INITIALIZATION (STRICTLY LAZY — NO METAL CALLS, NO CHDIR)
// ============================================================================

#define MLX_METHOD(name, fn) \
  { name, NULL, fn, NULL, NULL, NULL, (napi_property_attributes)(napi_writable | napi_enumerable | napi_configurable), NULL }

static napi_value init(napi_env env, napi_value exports) {
  mlx_set_error_handler(&Bridge_OnMLXError, NULL, NULL);

  napi_value version_val;
  napi_create_string_utf8(env, PACKAGE_VERSION, NAPI_AUTO_LENGTH, &version_val);

  napi_property_descriptor desc[] = {
    {
      "version",
      NULL,
      NULL,
      NULL,
      NULL,
      version_val,
      (napi_property_attributes)(napi_writable | napi_enumerable | napi_configurable),
      NULL
    },
    MLX_METHOD("isMetalAvailable", Export_IsMetalAvailable),
    MLX_METHOD("deviceInfo", Export_DeviceInfo),
    MLX_METHOD("memorySnapshot", Export_MemorySnapshot),
    MLX_METHOD("resetPeakMemory", Export_ResetPeakMemory),
    MLX_METHOD("clearCache", Export_ClearCache),
    MLX_METHOD("setCacheLimit", Export_SetCacheLimit),
    MLX_METHOD("setMemoryLimit", Export_SetMemoryLimit),

    MLX_METHOD("freeArray", Export_FreeArray),
    MLX_METHOD("arrayShape", Export_ArrayShape),
    MLX_METHOD("arrayDtype", Export_ArrayDtype),
    MLX_METHOD("arraySize", Export_ArraySize),
    MLX_METHOD("arrayItemsize", Export_ArrayItemsize),
    MLX_METHOD("arrayNbytes", Export_ArrayNbytes),

    MLX_METHOD("fromTypedArray", Export_FromTypedArray),
    MLX_METHOD("fromScalarBool", Export_FromScalarBool),
    MLX_METHOD("fromScalarInt", Export_FromScalarInt),
    MLX_METHOD("fromScalarFloat", Export_FromScalarFloat),
    MLX_METHOD("zeros", Export_Zeros),
    MLX_METHOD("ones", Export_Ones),
    MLX_METHOD("full", Export_Full),
    MLX_METHOD("arange", Export_Arange),
    MLX_METHOD("linspace", Export_Linspace),
    MLX_METHOD("eye", Export_Eye)
  };

  napi_define_properties(env, exports, sizeof(desc) / sizeof(desc[0]), desc);
  return exports;
}

NAPI_MODULE(NODE_GYP_MODULE_NAME, init)

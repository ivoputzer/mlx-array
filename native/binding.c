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
static pthread_mutex_t g_eval_mutex = PTHREAD_MUTEX_INITIALIZER;
static size_t g_cache_limit = 0;
static mlx_stream g_gpu_stream = { NULL };
static mlx_stream g_cpu_stream = { NULL };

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

  mlx_device gpu_dev = mlx_device_new_type(MLX_GPU, 0);
  g_gpu_stream = mlx_stream_new_thread_unsafe(gpu_dev);
  mlx_set_default_stream(g_gpu_stream);
  mlx_device_free(gpu_dev);

  mlx_device cpu_dev = mlx_device_new_type(MLX_CPU, 0);
  g_cpu_stream = mlx_stream_new_thread_unsafe(cpu_dev);
  mlx_device_free(cpu_dev);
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
  if (len > (size_t)INT_MAX) {
    ThrowMLXError(env, "MLX_ERR_SHAPE_MISMATCH", "Shape rank exceeds INT_MAX");
    return false;
  }

  const int *dims = len > 0 ? (const int *)((const char *)data + byte_offset) : NULL;
  size_t prod = 1;
  for (size_t i = 0; i < len; i++) {
    if (dims[i] < 0) {
      ThrowMLXError(env, "MLX_ERR_SHAPE_MISMATCH", "Tensor shape dimensions must be non-negative");
      return false;
    }
    if (dims[i] > 0 && prod > SIZE_MAX / (size_t)dims[i]) {
      ThrowMLXError(env, "MLX_ERR_SHAPE_MISMATCH", "Tensor shape element count overflows size_t");
      return false;
    }
    prod *= (size_t)dims[i];
  }

  *out_ptr = dims;
  *out_ndim = (int)len;
  if (out_product != NULL) *out_product = prod;
  return true;
}

static bool ExtractRawInt32Array(napi_env env, napi_value val, const int **out_ptr, size_t *out_len) {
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

static napi_value WrapVectorArrayToJS(napi_env env, mlx_vector_array vec) {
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

static napi_value CastAndWrapIfNeeded(napi_env env, mlx_array arr, mlx_dtype target_dtype) {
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

  int dummy = 0;
  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  int status = mlx_zeros(&out, ndim > 0 ? shape : &dummy, (size_t)ndim, dtype, g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);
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

  int dummy = 0;
  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  int status = mlx_ones(&out, ndim > 0 ? shape : &dummy, (size_t)ndim, dtype, g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);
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

  int dummy = 0;
  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  int status = mlx_full(&out, ndim > 0 ? shape : &dummy, (size_t)ndim, vals, dtype, g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);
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
  pthread_mutex_lock(&g_eval_mutex);
  int status = mlx_arange(&out, start, stop, step, dtype, g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);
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
  pthread_mutex_lock(&g_eval_mutex);
  int status = mlx_linspace(&out, start, stop, (int)num, dtype, g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);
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
  pthread_mutex_lock(&g_eval_mutex);
  int status = mlx_eye(&out, (int)n, (int)m, (int)k, dtype, g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);
  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

// ============================================================================
// 6. MILESTONE 3 EXPORTS: SYNC/ASYNC EVALUATION, ASTYPE & CONTIGUOUS READBACK
// ============================================================================

static int EvalVectorSafe(const mlx_vector_array vec, char *err_buf, size_t err_buf_len) {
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

static int EvalSingleSafe(mlx_array arr, char *err_buf, size_t err_buf_len) {
  mlx_vector_array vec = mlx_vector_array_new_value(arr);
  int status = EvalVectorSafe(vec, err_buf, err_buf_len);
  mlx_vector_array_free(vec);
  return status;
}

static bool ExtractVectorArrayFromJS(napi_env env, napi_value js_arr, mlx_vector_array *out_vec, uint32_t *out_len) {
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
    napi_value elem;
    napi_get_element(env, js_arr, i, &elem);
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

static napi_value Export_EvalSync(napi_env env, napi_callback_info info) {
  napi_value args[1];
  if (!GetArgs(env, info, 1, args)) return NULL;

  mlx_vector_array vec = { NULL };
  uint32_t len = 0;
  if (!ExtractVectorArrayFromJS(env, args[0], &vec, &len)) return NULL;

  napi_value undef;
  napi_get_undefined(env, &undef);
  if (len == 0) return undef;

  if (!EnsureMetalReady(env)) {
    mlx_vector_array_free(vec);
    return NULL;
  }

  char err_msg[1024] = { 0 };
  int status = EvalVectorSafe(vec, err_msg, sizeof(err_msg));
  mlx_vector_array_free(vec);
  if (status != 0) {
    return ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", err_msg[0] ? err_msg : "MLX synchronous evaluation failed");
  }
  return undef;
}

typedef struct {
  napi_async_work work;
  napi_ref cb_ref;
  mlx_vector_array vec;
  bool ok;
  char err[1024];
} EvalAsyncWork;

static void Execute_EvalAsync(napi_env env, void *data) {
  (void)env;
  EvalAsyncWork *w = (EvalAsyncWork *)data;
  w->err[0] = '\0';
  int status = EvalVectorSafe(w->vec, w->err, sizeof(w->err));
  w->ok = (status == 0);
}

static void Complete_EvalAsync(napi_env env, napi_status status, void *data) {
  EvalAsyncWork *w = (EvalAsyncWork *)data;
  if (w->vec.ctx != NULL) {
    mlx_vector_array_free(w->vec);
    w->vec.ctx = NULL;
  }

  napi_value cb, global, argv[1];
  napi_get_global(env, &global);
  napi_get_reference_value(env, w->cb_ref, &cb);

  if (status == napi_ok && w->ok) {
    napi_get_null(env, &argv[0]);
  } else {
    napi_value code_val, msg_val;
    napi_create_string_utf8(env, "MLX_ERR_EVAL_FAILED", NAPI_AUTO_LENGTH, &code_val);
    const char *msg = w->err[0] != '\0' ? w->err : "MLX async evaluation failed";
    napi_create_string_utf8(env, msg, NAPI_AUTO_LENGTH, &msg_val);
    napi_create_error(env, code_val, msg_val, &argv[0]);
  }

  napi_call_function(env, global, cb, 1, argv, NULL);
  napi_delete_reference(env, w->cb_ref);
  napi_delete_async_work(env, w->work);
  free(w);
}

static napi_value Export_EvalAsync(napi_env env, napi_callback_info info) {
  napi_value args[2];
  if (!GetArgs(env, info, 2, args)) return NULL;

  napi_valuetype cb_type;
  if (napi_typeof(env, args[1], &cb_type) != napi_ok || cb_type != napi_function) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Second argument to evalAsync must be a callback function");
  }

  mlx_vector_array vec = { NULL };
  uint32_t len = 0;
  if (!ExtractVectorArrayFromJS(env, args[0], &vec, &len)) return NULL;

  napi_value undef;
  napi_get_undefined(env, &undef);
  if (len == 0) {
    napi_value global, js_null;
    napi_get_global(env, &global);
    napi_get_null(env, &js_null);
    napi_call_function(env, global, args[1], 1, &js_null, NULL);
    return undef;
  }

  if (!EnsureMetalReady(env)) {
    mlx_vector_array_free(vec);
    return NULL;
  }

  EvalAsyncWork *w = (EvalAsyncWork *)calloc(1, sizeof(EvalAsyncWork));
  if (w == NULL) {
    mlx_vector_array_free(vec);
    return ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Out of memory allocating EvalAsyncWork");
  }

  w->vec = vec;
  w->ok = false;
  napi_create_reference(env, args[1], 1, &w->cb_ref);

  napi_value resource_name;
  napi_create_string_utf8(env, "mlx-array:evalAsync", NAPI_AUTO_LENGTH, &resource_name);
  if (napi_create_async_work(env, NULL, resource_name, Execute_EvalAsync, Complete_EvalAsync, w, &w->work) != napi_ok ||
      napi_queue_async_work(env, w->work) != napi_ok) {
    mlx_vector_array_free(w->vec);
    napi_delete_reference(env, w->cb_ref);
    if (w->work != NULL) napi_delete_async_work(env, w->work);
    free(w);
    return ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Failed to schedule async GPU evaluation work");
  }

  return undef;
}

static napi_value Export_Astype(napi_env env, napi_callback_info info) {
  napi_value args[2];
  if (!GetArgs(env, info, 2, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array arr;
  if (!ExtractMLXArray(env, args[0], &arr)) return NULL;

  mlx_dtype target_dtype;
  if (!ExtractDtypeArg(env, args[1], &target_dtype)) return NULL;

  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  int status = mlx_astype(&out, arr, target_dtype, g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);
  if (!CheckMLXStatus(env, status, "MLX_ERR_EVAL_FAILED")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static bool MapDtypeToTypedArrayType(mlx_dtype dtype, napi_typedarray_type *out_type) {
  switch (dtype) {
    case MLX_BOOL:
    case MLX_UINT8:
      *out_type = napi_uint8_array;
      return true;
    case MLX_UINT16:
    case MLX_FLOAT16:
    case MLX_BFLOAT16:
      *out_type = napi_uint16_array;
      return true;
    case MLX_UINT32:
      *out_type = napi_uint32_array;
      return true;
    case MLX_INT8:
      *out_type = napi_int8_array;
      return true;
    case MLX_INT16:
      *out_type = napi_int16_array;
      return true;
    case MLX_INT32:
      *out_type = napi_int32_array;
      return true;
    case MLX_INT64:
      *out_type = napi_bigint64_array;
      return true;
    case MLX_FLOAT32:
      *out_type = napi_float32_array;
      return true;
    default:
      return false;
  }
}

static napi_value Export_ToTypedArray(napi_env env, napi_callback_info info) {
  napi_value args[1];
  if (!GetArgs(env, info, 1, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array arr;
  if (!ExtractMLXArray(env, args[0], &arr)) return NULL;

  mlx_dtype dtype = mlx_array_dtype(arr);
  napi_typedarray_type ta_type;
  if (!MapDtypeToTypedArrayType(dtype, &ta_type)) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_DTYPE", "Unsupported MLX dtype for TypedArray readback");
  }

  // Always enforce dense row-major contiguity (allow_col_major = false) before memcpy!
  mlx_array contig = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  int c_status = mlx_contiguous(&contig, arr, false, g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);
  if (!CheckMLXStatus(env, c_status, "MLX_ERR_EVAL_FAILED")) {
    if (contig.ctx != NULL) mlx_array_free(contig);
    return NULL;
  }

  char err_msg[1024] = { 0 };
  int e_status = EvalSingleSafe(contig, err_msg, sizeof(err_msg));
  if (e_status != 0) {
    mlx_array_free(contig);
    return ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", err_msg[0] ? err_msg : "MLX evaluation failed during readback");
  }

  size_t size = mlx_array_size(contig);
  size_t nbytes = mlx_array_nbytes(contig);

  void *v8_data = NULL;
  napi_value arraybuffer;
  if (napi_create_arraybuffer(env, nbytes, &v8_data, &arraybuffer) != napi_ok) {
    mlx_array_free(contig);
    return ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Failed to allocate V8 ArrayBuffer for readback");
  }

  if (nbytes > 0 && size > 0) {
    const uint8_t *src = mlx_array_data_uint8(contig);
    if (src == NULL || tls_has_error) {
      mlx_array_free(contig);
      return CheckMLXStatus(env, 1, "MLX_ERR_EVAL_FAILED") ? NULL : NULL;
    }
    if (dtype == MLX_BOOL) {
      uint8_t *dst = (uint8_t *)v8_data;
      for (size_t i = 0; i < size; i++) {
        dst[i] = src[i] ? 1 : 0;
      }
    } else {
      memcpy(v8_data, src, nbytes);
    }
  }

  mlx_array_free(contig);

  napi_value typedarray;
  if (napi_create_typedarray(env, ta_type, size, arraybuffer, 0, &typedarray) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Failed to create TypedArray view");
  }
  return typedarray;
}

// ============================================================================
// 7. MILESTONE 4 EXPORTS: ZERO-COPY SHAPE, VIEW & INDEXING OPERATIONS
// ============================================================================

static napi_value Export_Reshape(napi_env env, napi_callback_info info) {
  napi_value args[2];
  if (!GetArgs(env, info, 2, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array arr;
  if (!ExtractMLXArray(env, args[0], &arr)) return NULL;

  const int *shape = NULL;
  size_t shape_len = 0;
  if (!ExtractRawInt32Array(env, args[1], &shape, &shape_len)) return NULL;

  int dummy = 0;
  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  int status = mlx_reshape(&out, arr, shape_len > 0 ? shape : &dummy, shape_len, g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);
  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_Flatten(napi_env env, napi_callback_info info) {
  napi_value args[3];
  if (!GetArgs(env, info, 3, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array arr;
  if (!ExtractMLXArray(env, args[0], &arr)) return NULL;

  int32_t start_axis = 0;
  int32_t end_axis = -1;
  if (napi_get_value_int32(env, args[1], &start_axis) != napi_ok ||
      napi_get_value_int32(env, args[2], &end_axis) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "flatten requires integer startAxis and endAxis");
  }

  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  int status = mlx_flatten(&out, arr, (int)start_axis, (int)end_axis, g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);
  if (!CheckMLXStatus(env, status, "MLX_ERR_OUT_OF_BOUNDS")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_Squeeze(napi_env env, napi_callback_info info) {
  napi_value args[2];
  if (!GetArgs(env, info, 2, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array arr;
  if (!ExtractMLXArray(env, args[0], &arr)) return NULL;

  napi_valuetype ax_type;
  napi_typeof(env, args[1], &ax_type);

  mlx_array out = mlx_array_new();
  int status = 0;
  if (ax_type == napi_null || ax_type == napi_undefined) {
    pthread_mutex_lock(&g_eval_mutex);
    status = mlx_squeeze(&out, arr, g_gpu_stream);
    pthread_mutex_unlock(&g_eval_mutex);
  } else {
    const int *axes = NULL;
    size_t axes_len = 0;
    if (!ExtractRawInt32Array(env, args[1], &axes, &axes_len)) return NULL;
    int dummy = 0;
    pthread_mutex_lock(&g_eval_mutex);
    status = mlx_squeeze_axes(&out, arr, axes_len > 0 ? axes : &dummy, axes_len, g_gpu_stream);
    pthread_mutex_unlock(&g_eval_mutex);
  }

  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_ExpandDims(napi_env env, napi_callback_info info) {
  napi_value args[2];
  if (!GetArgs(env, info, 2, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array arr;
  if (!ExtractMLXArray(env, args[0], &arr)) return NULL;

  const int *axes = NULL;
  size_t axes_len = 0;
  if (!ExtractRawInt32Array(env, args[1], &axes, &axes_len) || axes_len == 0) {
    if (axes_len == 0) ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "expandDims requires at least one axis");
    return NULL;
  }

  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  int status = mlx_expand_dims_axes(&out, arr, axes, axes_len, g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);
  if (!CheckMLXStatus(env, status, "MLX_ERR_OUT_OF_BOUNDS")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_Transpose(napi_env env, napi_callback_info info) {
  napi_value args[2];
  if (!GetArgs(env, info, 2, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array arr;
  if (!ExtractMLXArray(env, args[0], &arr)) return NULL;

  napi_valuetype ax_type;
  napi_typeof(env, args[1], &ax_type);

  mlx_array out = mlx_array_new();
  int status = 0;
  if (ax_type == napi_null || ax_type == napi_undefined) {
    pthread_mutex_lock(&g_eval_mutex);
    status = mlx_transpose(&out, arr, g_gpu_stream);
    pthread_mutex_unlock(&g_eval_mutex);
  } else {
    const int *axes = NULL;
    size_t axes_len = 0;
    if (!ExtractRawInt32Array(env, args[1], &axes, &axes_len)) return NULL;
    int dummy = 0;
    pthread_mutex_lock(&g_eval_mutex);
    status = mlx_transpose_axes(&out, arr, axes_len > 0 ? axes : &dummy, axes_len, g_gpu_stream);
    pthread_mutex_unlock(&g_eval_mutex);
  }

  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_BroadcastTo(napi_env env, napi_callback_info info) {
  napi_value args[2];
  if (!GetArgs(env, info, 2, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array arr;
  if (!ExtractMLXArray(env, args[0], &arr)) return NULL;

  const int *shape = NULL;
  int ndim = 0;
  if (!ExtractShapeInt32(env, args[1], &shape, &ndim, NULL)) return NULL;

  int dummy = 0;
  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  int status = mlx_broadcast_to(&out, arr, ndim > 0 ? shape : &dummy, (size_t)ndim, g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);
  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_Contiguous(napi_env env, napi_callback_info info) {
  napi_value args[1];
  if (!GetArgs(env, info, 1, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array arr;
  if (!ExtractMLXArray(env, args[0], &arr)) return NULL;

  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  int status = mlx_contiguous(&out, arr, false, g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);
  if (!CheckMLXStatus(env, status, "MLX_ERR_EVAL_FAILED")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_Slice(napi_env env, napi_callback_info info) {
  napi_value args[4];
  if (!GetArgs(env, info, 4, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array arr;
  if (!ExtractMLXArray(env, args[0], &arr)) return NULL;

  const int *start = NULL;
  const int *stop = NULL;
  const int *strides = NULL;
  size_t n_start = 0, n_stop = 0, n_strides = 0;
  if (!ExtractRawInt32Array(env, args[1], &start, &n_start)) return NULL;
  if (!ExtractRawInt32Array(env, args[2], &stop, &n_stop)) return NULL;
  if (!ExtractRawInt32Array(env, args[3], &strides, &n_strides)) return NULL;

  int dummy = 0;
  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  int status = mlx_slice(
    &out,
    arr,
    n_start > 0 ? start : &dummy,
    n_start,
    n_stop > 0 ? stop : &dummy,
    n_stop,
    n_strides > 0 ? strides : &dummy,
    n_strides,
    g_gpu_stream
  );
  pthread_mutex_unlock(&g_eval_mutex);
  if (!CheckMLXStatus(env, status, "MLX_ERR_OUT_OF_BOUNDS")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_Take(napi_env env, napi_callback_info info) {
  napi_value args[3];
  if (!GetArgs(env, info, 3, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array arr;
  mlx_array indices;
  if (!ExtractMLXArray(env, args[0], &arr)) return NULL;
  if (!ExtractMLXArray(env, args[1], &indices)) return NULL;

  napi_valuetype ax_type;
  napi_typeof(env, args[2], &ax_type);

  mlx_array out = mlx_array_new();
  int status = 0;
  if (ax_type == napi_null || ax_type == napi_undefined) {
    pthread_mutex_lock(&g_eval_mutex);
    status = mlx_take(&out, arr, indices, g_gpu_stream);
    pthread_mutex_unlock(&g_eval_mutex);
  } else {
    int32_t axis = 0;
    if (napi_get_value_int32(env, args[2], &axis) != napi_ok) {
      return ThrowMLXError(env, "MLX_ERR_OUT_OF_BOUNDS", "take axis must be an integer");
    }
    pthread_mutex_lock(&g_eval_mutex);
    status = mlx_take_axis(&out, arr, indices, (int)axis, g_gpu_stream);
    pthread_mutex_unlock(&g_eval_mutex);
  }

  if (!CheckMLXStatus(env, status, "MLX_ERR_OUT_OF_BOUNDS")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_Concat(napi_env env, napi_callback_info info) {
  napi_value args[2];
  if (!GetArgs(env, info, 2, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_vector_array vec = { NULL };
  uint32_t len = 0;
  if (!ExtractVectorArrayFromJS(env, args[0], &vec, &len)) return NULL;
  if (len == 0) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "concat requires a non-empty array of MLXArrays");
  }

  napi_valuetype ax_type;
  napi_typeof(env, args[1], &ax_type);

  mlx_array out = mlx_array_new();
  int status = 0;
  if (ax_type == napi_null || ax_type == napi_undefined) {
    pthread_mutex_lock(&g_eval_mutex);
    status = mlx_concatenate(&out, vec, g_gpu_stream);
    pthread_mutex_unlock(&g_eval_mutex);
  } else {
    int32_t axis = 0;
    if (napi_get_value_int32(env, args[1], &axis) != napi_ok) {
      mlx_vector_array_free(vec);
      return ThrowMLXError(env, "MLX_ERR_OUT_OF_BOUNDS", "concat axis must be an integer");
    }
    pthread_mutex_lock(&g_eval_mutex);
    status = mlx_concatenate_axis(&out, vec, (int)axis, g_gpu_stream);
    pthread_mutex_unlock(&g_eval_mutex);
  }

  mlx_vector_array_free(vec);
  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_Stack(napi_env env, napi_callback_info info) {
  napi_value args[2];
  if (!GetArgs(env, info, 2, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_vector_array vec = { NULL };
  uint32_t len = 0;
  if (!ExtractVectorArrayFromJS(env, args[0], &vec, &len)) return NULL;
  if (len == 0) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "stack requires a non-empty array of MLXArrays");
  }

  int32_t axis = 0;
  if (napi_get_value_int32(env, args[1], &axis) != napi_ok) {
    mlx_vector_array_free(vec);
    return ThrowMLXError(env, "MLX_ERR_OUT_OF_BOUNDS", "stack axis must be an integer");
  }

  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  int status = mlx_stack_axis(&out, vec, (int)axis, g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);
  mlx_vector_array_free(vec);

  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_SplitEqual(napi_env env, napi_callback_info info) {
  napi_value args[3];
  if (!GetArgs(env, info, 3, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array arr;
  if (!ExtractMLXArray(env, args[0], &arr)) return NULL;

  int32_t num_splits = 0;
  int32_t axis = 0;
  if (napi_get_value_int32(env, args[1], &num_splits) != napi_ok ||
      napi_get_value_int32(env, args[2], &axis) != napi_ok ||
      num_splits <= 0) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "split requires positive integer sections and integer axis");
  }

  mlx_vector_array res_vec = mlx_vector_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  int status = mlx_split(&res_vec, arr, (int)num_splits, (int)axis, g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);
  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    mlx_vector_array_free(res_vec);
    return NULL;
  }
  return WrapVectorArrayToJS(env, res_vec);
}

static napi_value Export_SplitSections(napi_env env, napi_callback_info info) {
  napi_value args[3];
  if (!GetArgs(env, info, 3, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array arr;
  if (!ExtractMLXArray(env, args[0], &arr)) return NULL;

  const int *indices = NULL;
  size_t indices_len = 0;
  if (!ExtractRawInt32Array(env, args[1], &indices, &indices_len)) return NULL;

  int32_t axis = 0;
  if (napi_get_value_int32(env, args[2], &axis) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_OUT_OF_BOUNDS", "split axis must be an integer");
  }

  int dummy = 0;
  mlx_vector_array res_vec = mlx_vector_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  int status = mlx_split_sections(&res_vec, arr, indices_len > 0 ? indices : &dummy, indices_len, (int)axis, g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);
  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    mlx_vector_array_free(res_vec);
    return NULL;
  }
  return WrapVectorArrayToJS(env, res_vec);
}

// ============================================================================
// 8. MILESTONE 5 EXPORTS: ELEMENTWISE ARITHMETIC, MASKING & AXIS REDUCTIONS
// ============================================================================

#define DEFINE_UNARY_OP(ExportName, MlxFn)                                       \
  static napi_value ExportName(napi_env env, napi_callback_info info) {          \
    napi_value args[1];                                                          \
    if (!GetArgs(env, info, 1, args)) return NULL;                               \
    if (!EnsureMetalReady(env)) return NULL;                                     \
    mlx_array a;                                                                 \
    if (!ExtractMLXArray(env, args[0], &a)) return NULL;                         \
    mlx_array out = mlx_array_new();                                             \
    pthread_mutex_lock(&g_eval_mutex);                                           \
    int status = MlxFn(&out, a, g_gpu_stream);                                   \
    pthread_mutex_unlock(&g_eval_mutex);                                         \
    if (!CheckMLXStatus(env, status, "MLX_ERR_EVAL_FAILED")) {                   \
      if (out.ctx != NULL) mlx_array_free(out);                                  \
      return NULL;                                                               \
    }                                                                            \
    return WrapMLXArray(env, out);                                               \
  }

#define DEFINE_BINARY_OP(ExportName, MlxFn)                                      \
  static napi_value ExportName(napi_env env, napi_callback_info info) {          \
    napi_value args[2];                                                          \
    if (!GetArgs(env, info, 2, args)) return NULL;                               \
    if (!EnsureMetalReady(env)) return NULL;                                     \
    mlx_array a, b;                                                              \
    if (!ExtractMLXArray(env, args[0], &a)) return NULL;                         \
    if (!ExtractMLXArray(env, args[1], &b)) return NULL;                         \
    mlx_array out = mlx_array_new();                                             \
    pthread_mutex_lock(&g_eval_mutex);                                           \
    int status = MlxFn(&out, a, b, g_gpu_stream);                                \
    pthread_mutex_unlock(&g_eval_mutex);                                         \
    if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {                \
      if (out.ctx != NULL) mlx_array_free(out);                                  \
      return NULL;                                                               \
    }                                                                            \
    return WrapMLXArray(env, out);                                               \
  }

DEFINE_BINARY_OP(Export_Add, mlx_add)
DEFINE_BINARY_OP(Export_Sub, mlx_subtract)
DEFINE_BINARY_OP(Export_Mul, mlx_multiply)
DEFINE_BINARY_OP(Export_Div, mlx_divide)
DEFINE_BINARY_OP(Export_Pow, mlx_power)
DEFINE_BINARY_OP(Export_Minimum, mlx_minimum)
DEFINE_BINARY_OP(Export_Maximum, mlx_maximum)
DEFINE_BINARY_OP(Export_Equal, mlx_equal)
DEFINE_BINARY_OP(Export_NotEqual, mlx_not_equal)
DEFINE_BINARY_OP(Export_Less, mlx_less)
DEFINE_BINARY_OP(Export_LessEqual, mlx_less_equal)
DEFINE_BINARY_OP(Export_Greater, mlx_greater)
DEFINE_BINARY_OP(Export_GreaterEqual, mlx_greater_equal)

DEFINE_UNARY_OP(Export_Neg, mlx_negative)
DEFINE_UNARY_OP(Export_Abs, mlx_abs)
DEFINE_UNARY_OP(Export_Sqrt, mlx_sqrt)
DEFINE_UNARY_OP(Export_Rsqrt, mlx_rsqrt)
DEFINE_UNARY_OP(Export_Square, mlx_square)
DEFINE_UNARY_OP(Export_Exp, mlx_exp)
DEFINE_UNARY_OP(Export_Log, mlx_log)
DEFINE_UNARY_OP(Export_Sin, mlx_sin)
DEFINE_UNARY_OP(Export_Cos, mlx_cos)

static napi_value Export_Where(napi_env env, napi_callback_info info) {
  napi_value args[3];
  if (!GetArgs(env, info, 3, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array cond, x, y;
  if (!ExtractMLXArray(env, args[0], &cond)) return NULL;
  if (!ExtractMLXArray(env, args[1], &x)) return NULL;
  if (!ExtractMLXArray(env, args[2], &y)) return NULL;

  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  int status = mlx_where(&out, cond, x, y, g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);
  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_Clip(napi_env env, napi_callback_info info) {
  napi_value args[3];
  if (!GetArgs(env, info, 3, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array a;
  if (!ExtractMLXArray(env, args[0], &a)) return NULL;

  mlx_array a_min = { NULL };
  mlx_array a_max = { NULL };
  napi_valuetype min_type, max_type;
  napi_typeof(env, args[1], &min_type);
  napi_typeof(env, args[2], &max_type);

  if (min_type != napi_null && min_type != napi_undefined) {
    if (!ExtractMLXArray(env, args[1], &a_min)) return NULL;
  }
  if (max_type != napi_null && max_type != napi_undefined) {
    if (!ExtractMLXArray(env, args[2], &a_max)) return NULL;
  }

  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  int status = mlx_clip(&out, a, a_min, a_max, g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);
  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

#define DEFINE_REDUCE_OP(ExportName, MlxAllFn, MlxAxesFn)                        \
  static napi_value ExportName(napi_env env, napi_callback_info info) {          \
    napi_value args[3];                                                          \
    if (!GetArgs(env, info, 3, args)) return NULL;                               \
    if (!EnsureMetalReady(env)) return NULL;                                     \
    mlx_array a;                                                                 \
    if (!ExtractMLXArray(env, args[0], &a)) return NULL;                         \
    bool keepdims = false;                                                       \
    if (napi_get_value_bool(env, args[2], &keepdims) != napi_ok) {               \
      return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "keepDims must be a boolean"); \
    }                                                                            \
    napi_valuetype ax_type;                                                      \
    napi_typeof(env, args[1], &ax_type);                                         \
    mlx_array out = mlx_array_new();                                             \
    int status = 0;                                                              \
    if (ax_type == napi_null || ax_type == napi_undefined) {                     \
      pthread_mutex_lock(&g_eval_mutex);                                         \
      status = MlxAllFn(&out, a, keepdims, g_gpu_stream);                        \
      pthread_mutex_unlock(&g_eval_mutex);                                       \
    } else {                                                                     \
      const int *axes = NULL;                                                    \
      size_t axes_len = 0;                                                       \
      if (!ExtractRawInt32Array(env, args[1], &axes, &axes_len)) return NULL;    \
      int dummy = 0;                                                             \
      pthread_mutex_lock(&g_eval_mutex);                                         \
      status = MlxAxesFn(&out, a, axes_len > 0 ? axes : &dummy, axes_len, keepdims, g_gpu_stream); \
      pthread_mutex_unlock(&g_eval_mutex);                                       \
    }                                                                            \
    if (!CheckMLXStatus(env, status, "MLX_ERR_OUT_OF_BOUNDS")) {                 \
      if (out.ctx != NULL) mlx_array_free(out);                                  \
      return NULL;                                                               \
    }                                                                            \
    return WrapMLXArray(env, out);                                               \
  }

DEFINE_REDUCE_OP(Export_Sum, mlx_sum, mlx_sum_axes)
DEFINE_REDUCE_OP(Export_Mean, mlx_mean, mlx_mean_axes)
DEFINE_REDUCE_OP(Export_Min, mlx_min, mlx_min_axes)
DEFINE_REDUCE_OP(Export_Max, mlx_max, mlx_max_axes)

#define DEFINE_MOMENT_REDUCE_OP(ExportName, MlxAllFn, MlxAxesFn)                 \
  static napi_value ExportName(napi_env env, napi_callback_info info) {          \
    napi_value args[4];                                                          \
    if (!GetArgs(env, info, 4, args)) return NULL;                               \
    if (!EnsureMetalReady(env)) return NULL;                                     \
    mlx_array a;                                                                 \
    if (!ExtractMLXArray(env, args[0], &a)) return NULL;                         \
    bool keepdims = false;                                                       \
    int32_t ddof = 0;                                                            \
    if (napi_get_value_bool(env, args[2], &keepdims) != napi_ok ||               \
        napi_get_value_int32(env, args[3], &ddof) != napi_ok || ddof < 0) {      \
      return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Invalid keepDims or ddof argument"); \
    }                                                                            \
    napi_valuetype ax_type;                                                      \
    napi_typeof(env, args[1], &ax_type);                                         \
    mlx_array out = mlx_array_new();                                             \
    int status = 0;                                                              \
    if (ax_type == napi_null || ax_type == napi_undefined) {                     \
      pthread_mutex_lock(&g_eval_mutex);                                         \
      status = MlxAllFn(&out, a, keepdims, (int)ddof, g_gpu_stream);             \
      pthread_mutex_unlock(&g_eval_mutex);                                       \
    } else {                                                                     \
      const int *axes = NULL;                                                    \
      size_t axes_len = 0;                                                       \
      if (!ExtractRawInt32Array(env, args[1], &axes, &axes_len)) return NULL;    \
      int dummy = 0;                                                             \
      pthread_mutex_lock(&g_eval_mutex);                                         \
      status = MlxAxesFn(&out, a, axes_len > 0 ? axes : &dummy, axes_len, keepdims, (int)ddof, g_gpu_stream); \
      pthread_mutex_unlock(&g_eval_mutex);                                       \
    }                                                                            \
    if (!CheckMLXStatus(env, status, "MLX_ERR_OUT_OF_BOUNDS")) {                 \
      if (out.ctx != NULL) mlx_array_free(out);                                  \
      return NULL;                                                               \
    }                                                                            \
    return WrapMLXArray(env, out);                                               \
  }

DEFINE_MOMENT_REDUCE_OP(Export_Var, mlx_var, mlx_var_axes)
DEFINE_MOMENT_REDUCE_OP(Export_Std, mlx_std, mlx_std_axes)

static napi_value Export_Norm(napi_env env, napi_callback_info info) {
  napi_value args[4];
  if (!GetArgs(env, info, 4, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array a;
  if (!ExtractMLXArray(env, args[0], &a)) return NULL;

  napi_valuetype ord_type, ax_type;
  napi_typeof(env, args[1], &ord_type);
  napi_typeof(env, args[2], &ax_type);

  bool has_ord = (ord_type != napi_null && ord_type != napi_undefined);
  double ord = 2.0;
  if (has_ord && napi_get_value_double(env, args[1], &ord) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "norm ord must be a number");
  }

  const int *axes = NULL;
  size_t axes_len = 0;
  if (ax_type != napi_null && ax_type != napi_undefined) {
    if (!ExtractRawInt32Array(env, args[2], &axes, &axes_len)) return NULL;
  }

  bool keepdims = false;
  if (napi_get_value_bool(env, args[3], &keepdims) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "keepDims must be a boolean");
  }

  mlx_array out = mlx_array_new();
  int status = 0;
  pthread_mutex_lock(&g_eval_mutex);
  if (has_ord) {
    status = mlx_linalg_norm(&out, a, ord, axes, axes_len, keepdims, g_gpu_stream);
  } else {
    status = mlx_linalg_norm_l2(&out, a, axes, axes_len, keepdims, g_gpu_stream);
  }
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, "MLX_ERR_OUT_OF_BOUNDS")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

#define DEFINE_ARG_REDUCE_OP(ExportName, MlxAllFn, MlxAxisFn)                    \
  static napi_value ExportName(napi_env env, napi_callback_info info) {          \
    napi_value args[3];                                                          \
    if (!GetArgs(env, info, 3, args)) return NULL;                               \
    if (!EnsureMetalReady(env)) return NULL;                                     \
    mlx_array a;                                                                 \
    if (!ExtractMLXArray(env, args[0], &a)) return NULL;                         \
    bool keepdims = false;                                                       \
    if (napi_get_value_bool(env, args[2], &keepdims) != napi_ok) {               \
      return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "keepDims must be a boolean"); \
    }                                                                            \
    napi_valuetype ax_type;                                                      \
    napi_typeof(env, args[1], &ax_type);                                         \
    mlx_array out = mlx_array_new();                                             \
    int status = 0;                                                              \
    if (ax_type == napi_null || ax_type == napi_undefined) {                     \
      pthread_mutex_lock(&g_eval_mutex);                                         \
      status = MlxAllFn(&out, a, keepdims, g_gpu_stream);                        \
      pthread_mutex_unlock(&g_eval_mutex);                                       \
    } else {                                                                     \
      int32_t axis = 0;                                                          \
      if (napi_get_value_int32(env, args[1], &axis) != napi_ok) {                \
        return ThrowMLXError(env, "MLX_ERR_OUT_OF_BOUNDS", "axis must be an integer"); \
      }                                                                          \
      pthread_mutex_lock(&g_eval_mutex);                                         \
      status = MlxAxisFn(&out, a, (int)axis, keepdims, g_gpu_stream);            \
      pthread_mutex_unlock(&g_eval_mutex);                                       \
    }                                                                            \
    if (!CheckMLXStatus(env, status, "MLX_ERR_OUT_OF_BOUNDS")) {                 \
      if (out.ctx != NULL) mlx_array_free(out);                                  \
      return NULL;                                                               \
    }                                                                            \
    return WrapMLXArray(env, out);                                               \
  }

DEFINE_ARG_REDUCE_OP(Export_Argmax, mlx_argmax, mlx_argmax_axis)
DEFINE_ARG_REDUCE_OP(Export_Argmin, mlx_argmin, mlx_argmin_axis)

// ============================================================================
// 9. MILESTONE 6 EXPORTS: LINALG, SOFTMAX/TOPK & 16KB ZERO-COPY BUFFER PINNING
// ============================================================================

#define APPLE_SILICON_PAGE_SIZE 16384u

static napi_value Export_Matmul(napi_env env, napi_callback_info info) {
  napi_value args[2];
  if (!GetArgs(env, info, 2, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array a, b;
  if (!ExtractMLXArray(env, args[0], &a)) return NULL;
  if (!ExtractMLXArray(env, args[1], &b)) return NULL;

  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  int status = mlx_matmul(&out, a, b, g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);
  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_Softmax(napi_env env, napi_callback_info info) {
  napi_value args[3];
  if (!GetArgs(env, info, 3, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array a;
  if (!ExtractMLXArray(env, args[0], &a)) return NULL;

  bool precise = true;
  if (napi_get_value_bool(env, args[2], &precise) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "precise must be a boolean");
  }

  napi_valuetype ax_type;
  napi_typeof(env, args[1], &ax_type);

  mlx_array out = mlx_array_new();
  int status = 0;
  if (ax_type == napi_null || ax_type == napi_undefined) {
    pthread_mutex_lock(&g_eval_mutex);
    status = mlx_softmax(&out, a, precise, g_gpu_stream);
    pthread_mutex_unlock(&g_eval_mutex);
  } else {
    const int *axes = NULL;
    size_t axes_len = 0;
    if (!ExtractRawInt32Array(env, args[1], &axes, &axes_len)) return NULL;
    int dummy = 0;
    pthread_mutex_lock(&g_eval_mutex);
    status = mlx_softmax_axes(&out, a, axes_len > 0 ? axes : &dummy, axes_len, precise, g_gpu_stream);
    pthread_mutex_unlock(&g_eval_mutex);
  }

  if (!CheckMLXStatus(env, status, "MLX_ERR_OUT_OF_BOUNDS")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_LogSoftmax(napi_env env, napi_callback_info info) {
  napi_value args[2];
  if (!GetArgs(env, info, 2, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array a;
  if (!ExtractMLXArray(env, args[0], &a)) return NULL;

  napi_valuetype ax_type;
  napi_typeof(env, args[1], &ax_type);

  // Shift by max(a) first so large logits (e.g. 1000.0) retain full 24-bit float32 mantissa precision!
  mlx_array max_a = mlx_array_new();
  mlx_array shifted = mlx_array_new();
  mlx_array lse = mlx_array_new();
  mlx_array out = mlx_array_new();
  int status = 0;

  if (ax_type == napi_null || ax_type == napi_undefined) {
    pthread_mutex_lock(&g_eval_mutex);
    status = mlx_max(&max_a, a, true, g_gpu_stream);
    if (status == 0) status = mlx_subtract(&shifted, a, max_a, g_gpu_stream);
    if (status == 0) status = mlx_logsumexp(&lse, shifted, true, g_gpu_stream);
    if (status == 0) status = mlx_subtract(&out, shifted, lse, g_gpu_stream);
    pthread_mutex_unlock(&g_eval_mutex);
  } else {
    const int *axes = NULL;
    size_t axes_len = 0;
    if (!ExtractRawInt32Array(env, args[1], &axes, &axes_len)) return NULL;
    int dummy = 0;
    const int *safe_axes = axes_len > 0 ? axes : &dummy;
    pthread_mutex_lock(&g_eval_mutex);
    status = mlx_max_axes(&max_a, a, safe_axes, axes_len, true, g_gpu_stream);
    if (status == 0) status = mlx_subtract(&shifted, a, max_a, g_gpu_stream);
    if (status == 0) status = mlx_logsumexp_axes(&lse, shifted, safe_axes, axes_len, true, g_gpu_stream);
    if (status == 0) status = mlx_subtract(&out, shifted, lse, g_gpu_stream);
    pthread_mutex_unlock(&g_eval_mutex);
  }

  if (max_a.ctx != NULL) mlx_array_free(max_a);
  if (shifted.ctx != NULL) mlx_array_free(shifted);
  if (lse.ctx != NULL) mlx_array_free(lse);

  if (!CheckMLXStatus(env, status, "MLX_ERR_OUT_OF_BOUNDS")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_TopK(napi_env env, napi_callback_info info) {
  napi_value args[3];
  if (!GetArgs(env, info, 3, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array a;
  if (!ExtractMLXArray(env, args[0], &a)) return NULL;

  int32_t k = 0;
  int32_t axis = 0;
  if (napi_get_value_int32(env, args[1], &k) != napi_ok ||
      napi_get_value_int32(env, args[2], &axis) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "topK requires integer k and axis");
  }

  size_t ndim = mlx_array_ndim(a);
  if (ndim == 0 || axis < 0 || (size_t)axis >= ndim) {
    return ThrowMLXError(env, "MLX_ERR_OUT_OF_BOUNDS", "topK axis is out of bounds");
  }

  int axis_dim = mlx_array_dim(a, (int)axis);
  if (k <= 0 || k > axis_dim) {
    return ThrowMLXError(env, "MLX_ERR_OUT_OF_BOUNDS", "topK k must be in range [1, axisSize]");
  }

  mlx_array values = mlx_array_new();
  mlx_array indices = mlx_array_new();
  int status = 0;

  pthread_mutex_lock(&g_eval_mutex);
  if (k == 1) {
    mlx_array raw_idx = mlx_array_new();
    status = mlx_argmax_axis(&raw_idx, a, (int)axis, true, g_gpu_stream);
    if (status == 0) status = mlx_astype(&indices, raw_idx, MLX_INT32, g_gpu_stream);
    if (status == 0) status = mlx_take_along_axis(&values, a, indices, (int)axis, g_gpu_stream);
    if (raw_idx.ctx != NULL) mlx_array_free(raw_idx);
  } else if (k == axis_dim) {
    mlx_array asc_idx = mlx_array_new();
    mlx_array desc_idx = mlx_array_new();
    status = mlx_argsort_axis(&asc_idx, a, (int)axis, g_gpu_stream);
    if (status == 0) status = mlx_flip_axis(&desc_idx, asc_idx, (int)axis, g_gpu_stream);
    if (status == 0) status = mlx_astype(&indices, desc_idx, MLX_INT32, g_gpu_stream);
    if (status == 0) status = mlx_take_along_axis(&values, a, indices, (int)axis, g_gpu_stream);
    if (asc_idx.ctx != NULL) mlx_array_free(asc_idx);
    if (desc_idx.ctx != NULL) mlx_array_free(desc_idx);
  } else {
    // O(N) partition of top-k into [axis_dim - k .. axis_dim], then O(K log K) descending sort on the K slice
    mlx_array part_idx = mlx_array_new();
    mlx_array part_top_idx = mlx_array_new();
    mlx_array top_unsorted = mlx_array_new();
    mlx_array local_asc = mlx_array_new();
    mlx_array local_desc = mlx_array_new();
    mlx_array sorted_idx_raw = mlx_array_new();

    const int *shape = mlx_array_shape(a);
    int *start = (int *)malloc(sizeof(int) * ndim);
    int *stop = (int *)malloc(sizeof(int) * ndim);
    int *strides = (int *)malloc(sizeof(int) * ndim);

    if (start == NULL || stop == NULL || strides == NULL) {
      free(start);
      free(stop);
      free(strides);
      pthread_mutex_unlock(&g_eval_mutex);
      return ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Out of memory in topK");
    }

    for (size_t d = 0; d < ndim; d++) {
      start[d] = ((int)d == axis) ? (axis_dim - (int)k) : 0;
      stop[d] = shape[d];
      strides[d] = 1;
    }

    status = mlx_argpartition_axis(&part_idx, a, axis_dim - (int)k, (int)axis, g_gpu_stream);
    if (status == 0) status = mlx_slice(&part_top_idx, part_idx, start, ndim, stop, ndim, strides, ndim, g_gpu_stream);
    if (status == 0) status = mlx_take_along_axis(&top_unsorted, a, part_top_idx, (int)axis, g_gpu_stream);
    if (status == 0) status = mlx_argsort_axis(&local_asc, top_unsorted, (int)axis, g_gpu_stream);
    if (status == 0) status = mlx_flip_axis(&local_desc, local_asc, (int)axis, g_gpu_stream);
    if (status == 0) status = mlx_take_along_axis(&values, top_unsorted, local_desc, (int)axis, g_gpu_stream);
    if (status == 0) status = mlx_take_along_axis(&sorted_idx_raw, part_top_idx, local_desc, (int)axis, g_gpu_stream);
    if (status == 0) status = mlx_astype(&indices, sorted_idx_raw, MLX_INT32, g_gpu_stream);

    free(start);
    free(stop);
    free(strides);
    if (part_idx.ctx != NULL) mlx_array_free(part_idx);
    if (part_top_idx.ctx != NULL) mlx_array_free(part_top_idx);
    if (top_unsorted.ctx != NULL) mlx_array_free(top_unsorted);
    if (local_asc.ctx != NULL) mlx_array_free(local_asc);
    if (local_desc.ctx != NULL) mlx_array_free(local_desc);
    if (sorted_idx_raw.ctx != NULL) mlx_array_free(sorted_idx_raw);
  }
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, "MLX_ERR_EVAL_FAILED")) {
    if (values.ctx != NULL) mlx_array_free(values);
    if (indices.ctx != NULL) mlx_array_free(indices);
    return NULL;
  }

  napi_value val_ext = WrapMLXArray(env, values);
  if (val_ext == NULL) {
    mlx_array_free(indices);
    return NULL;
  }
  napi_value idx_ext = WrapMLXArray(env, indices);
  if (idx_ext == NULL) {
    return NULL;
  }

  napi_value res;
  napi_create_object(env, &res);
  napi_set_named_property(env, res, "values", val_ext);
  napi_set_named_property(env, res, "indices", idx_ext);
  return res;
}

static void GC_FinalizeAlignedBuffer(napi_env env, void *finalize_data, void *finalize_hint) {
  size_t aligned_bytes = (size_t)finalize_hint;
  free(finalize_data);
  if (aligned_bytes > 0) {
    int64_t adj = 0;
    napi_adjust_external_memory(env, -(int64_t)aligned_bytes, &adj);
  }
}

static napi_value Export_AllocateAlignedBuffer(napi_env env, napi_callback_info info) {
  size_t requested_bytes = 0;
  if (!ExtractByteLimitArg(env, info, &requested_bytes)) return NULL;

  size_t aligned_bytes = requested_bytes > 0
    ? ((requested_bytes + APPLE_SILICON_PAGE_SIZE - 1u) / APPLE_SILICON_PAGE_SIZE) * APPLE_SILICON_PAGE_SIZE
    : 0;

  napi_value ab = NULL;
  bool is_page_aligned = false;

  if (aligned_bytes > 0) {
    void *ptr = NULL;
    if (posix_memalign(&ptr, APPLE_SILICON_PAGE_SIZE, aligned_bytes) == 0 && ptr != NULL) {
      memset(ptr, 0, aligned_bytes);
      napi_status st = napi_create_external_arraybuffer(
        env,
        ptr,
        aligned_bytes,
        GC_FinalizeAlignedBuffer,
        (void *)aligned_bytes,
        &ab
      );
      if (st == napi_ok) {
        int64_t adj = 0;
        napi_adjust_external_memory(env, (int64_t)aligned_bytes, &adj);
        is_page_aligned = true;
      } else {
        // Fallback when V8 memory cage / V8_ENABLE_SANDBOX disallows external ArrayBuffers
        free(ptr);
        ab = NULL;
      }
    }
  }

  if (ab == NULL) {
    void *v8_ptr = NULL;
    if (napi_create_arraybuffer(env, requested_bytes, &v8_ptr, &ab) != napi_ok) {
      return ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Failed to allocate ArrayBuffer");
    }
    is_page_aligned =
      requested_bytes > 0 &&
      v8_ptr != NULL &&
      (((uintptr_t)v8_ptr % APPLE_SILICON_PAGE_SIZE) == 0) &&
      ((requested_bytes % APPLE_SILICON_PAGE_SIZE) == 0);
    aligned_bytes = requested_bytes;
  }

  napi_value res, flag_val;
  napi_create_object(env, &res);
  napi_set_named_property(env, res, "buffer", ab);
  napi_get_boolean(env, is_page_aligned, &flag_val);
  napi_set_named_property(env, res, "isPageAligned", flag_val);
  SetObjectDouble(env, res, "byteLength", (double)requested_bytes);
  SetObjectDouble(env, res, "alignedByteLength", (double)aligned_bytes);
  return res;
}

typedef struct {
  napi_ref buffer_ref;
  napi_threadsafe_function tsfn;
} ZeroCopyPin;

static void V8_ReleaseZeroCopyPin(napi_env env, napi_value js_cb, void *context, void *data) {
  (void)js_cb;
  (void)context;
  ZeroCopyPin *pin = (ZeroCopyPin *)data;
  if (pin == NULL) return;
  if (env != NULL && pin->buffer_ref != NULL) {
    napi_delete_reference(env, pin->buffer_ref);
    pin->buffer_ref = NULL;
  }
  if (pin->tsfn != NULL) {
    napi_release_threadsafe_function(pin->tsfn, napi_tsfn_release);
    pin->tsfn = NULL;
  }
  free(pin);
}

static void MLX_ZeroCopyDeleter(void *payload) {
  ZeroCopyPin *pin = (ZeroCopyPin *)payload;
  if (pin == NULL) return;
  if (pin->tsfn != NULL) {
    if (napi_call_threadsafe_function(pin->tsfn, pin, napi_tsfn_nonblocking) == napi_ok) {
      return;
    }
  }
  free(pin);
}

static napi_value Export_FromBufferZeroCopy(napi_env env, napi_callback_info info) {
  napi_value args[3];
  if (!GetArgs(env, info, 3, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  napi_typedarray_type ta_type;
  size_t length = 0;
  void *data = NULL;
  napi_value arraybuffer;
  size_t byte_offset = 0;
  if (napi_get_typedarray_info(env, args[0], &ta_type, &length, &data, &arraybuffer, &byte_offset) != napi_ok) {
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
    return ThrowMLXError(env, "MLX_ERR_SHAPE_MISMATCH", "TypedArray length does not match shape product");
  }

  mlx_dtype dtype;
  if (!ExtractDtypeArg(env, args[2], &dtype)) return NULL;

  size_t itemsize = mlx_dtype_size(dtype);
  size_t nbytes = length * itemsize;
  void *raw_ptr = (data != NULL && length > 0) ? (void *)((char *)data + byte_offset) : NULL;

  bool can_zero_copy =
    raw_ptr != NULL &&
    nbytes > 0 &&
    (((uintptr_t)raw_ptr % APPLE_SILICON_PAGE_SIZE) == 0) &&
    ((nbytes % APPLE_SILICON_PAGE_SIZE) == 0);

  int empty_shape_dummy = 0;
  const int *safe_shape = ndim > 0 ? shape : &empty_shape_dummy;
  mlx_array arr = mlx_array_new();
  bool is_zero_copy = false;

  if (can_zero_copy) {
    ZeroCopyPin *pin = (ZeroCopyPin *)calloc(1, sizeof(ZeroCopyPin));
    if (pin != NULL) {
      napi_value res_name;
      napi_create_string_utf8(env, "mlx-array:zeroCopyPin", NAPI_AUTO_LENGTH, &res_name);
      if (napi_create_reference(env, arraybuffer, 1, &pin->buffer_ref) == napi_ok &&
          napi_create_threadsafe_function(env, NULL, NULL, res_name, 0, 1, NULL, NULL, NULL, V8_ReleaseZeroCopyPin, &pin->tsfn) == napi_ok) {
        // Unref TSFN so an alive zero-copy tensor never blocks Node process exit
        napi_unref_threadsafe_function(env, pin->tsfn);
        arr = mlx_array_new_data_managed_payload(raw_ptr, safe_shape, ndim, dtype, pin, MLX_ZeroCopyDeleter);
        if (arr.ctx != NULL && !tls_has_error) {
          is_zero_copy = (mlx_array_data_uint8(arr) == (const uint8_t *)raw_ptr);
        }
      } else {
        if (pin->buffer_ref != NULL) napi_delete_reference(env, pin->buffer_ref);
        free(pin);
      }
    }
  }

  if (arr.ctx == NULL && !tls_has_error) {
    uint64_t dummy_data = 0;
    const void *safe_ptr = raw_ptr != NULL ? (const void *)raw_ptr : (const void *)&dummy_data;
    arr = mlx_array_new_data(safe_ptr, safe_shape, ndim, dtype);
    is_zero_copy = false;
  }

  napi_value handle = WrapMLXArray(env, arr);
  if (handle == NULL) return NULL;

  napi_value out, flag_val;
  napi_create_object(env, &out);
  napi_set_named_property(env, out, "handle", handle);
  napi_get_boolean(env, is_zero_copy, &flag_val);
  napi_set_named_property(env, out, "isZeroCopy", flag_val);
  return out;
}

// ============================================================================
// 10. MILESTONE 7 EXPORTS: NATIVE DISK I/O (.SAFETENSORS & .NPY)
// ============================================================================

static char *ExtractUTF8String(napi_env env, napi_value val) {
  napi_valuetype type;
  if (napi_typeof(env, val, &type) != napi_ok || type != napi_string) {
    return NULL;
  }
  size_t len = 0;
  if (napi_get_value_string_utf8(env, val, NULL, 0, &len) != napi_ok) {
    return NULL;
  }
  char *buf = (char *)malloc(len + 1);
  if (buf == NULL) return NULL;
  napi_get_value_string_utf8(env, val, buf, len + 1, &len);
  return buf;
}

typedef struct {
  napi_async_work work;
  napi_ref cb_ref;
  char *path;
  mlx_array arr;
  bool is_save;
  bool ok;
  char err[1024];
} NpyIOWork;

static void Execute_NpyIO(napi_env env, void *data) {
  (void)env;
  NpyIOWork *w = (NpyIOWork *)data;
  w->err[0] = '\0';

  if (w->is_save) {
    int es = EvalSingleSafe(w->arr, w->err, sizeof(w->err));
    if (es != 0) {
      w->ok = false;
      return;
    }
    ResetMLXError();
    pthread_mutex_lock(&g_eval_mutex);
    int ss = mlx_save(w->path, w->arr);
    bool save_err = (ss != 0 || tls_has_error);
    if (save_err) {
      snprintf(w->err, sizeof(w->err), "%s", tls_mlx_error[0] ? tls_mlx_error : "Failed to save .npy file");
      ResetMLXError();
    }
    pthread_mutex_unlock(&g_eval_mutex);
    if (save_err) {
      w->ok = false;
      return;
    }
    w->ok = true;
  } else {
    ResetMLXError();
    pthread_mutex_lock(&g_eval_mutex);
    int ls = mlx_load(&w->arr, w->path, g_cpu_stream);
    bool load_err = (ls != 0 || tls_has_error || w->arr.ctx == NULL);
    if (load_err) {
      snprintf(w->err, sizeof(w->err), "%s", tls_mlx_error[0] ? tls_mlx_error : "Failed to load .npy file");
      ResetMLXError();
    }
    pthread_mutex_unlock(&g_eval_mutex);
    if (load_err) {
      if (w->arr.ctx != NULL) {
        mlx_array_free(w->arr);
        w->arr.ctx = NULL;
      }
      w->ok = false;
      return;
    }
    // Materialize off-thread so file descriptor closes immediately and corrupt bodies surface here
    int es = EvalSingleSafe(w->arr, w->err, sizeof(w->err));
    if (es != 0) {
      mlx_array_free(w->arr);
      w->arr.ctx = NULL;
      w->ok = false;
      return;
    }
    w->ok = true;
  }
}

static void Complete_NpyIO(napi_env env, napi_status status, void *data) {
  NpyIOWork *w = (NpyIOWork *)data;
  free(w->path);

  napi_value cb, global, argv[2];
  napi_get_global(env, &global);
  napi_get_reference_value(env, w->cb_ref, &cb);
  napi_get_null(env, &argv[0]);
  napi_get_null(env, &argv[1]);

  if (status == napi_ok && w->ok) {
    if (w->is_save) {
      if (w->arr.ctx != NULL) mlx_array_free(w->arr);
    } else {
      napi_value wrapped = WrapMLXArray(env, w->arr);
      if (wrapped != NULL) {
        argv[1] = wrapped;
      } else {
        napi_value code_val, msg_val;
        napi_create_string_utf8(env, "MLX_ERR_IO", NAPI_AUTO_LENGTH, &code_val);
        napi_create_string_utf8(env, "Failed to wrap loaded .npy array", NAPI_AUTO_LENGTH, &msg_val);
        napi_create_error(env, code_val, msg_val, &argv[0]);
      }
    }
  } else {
    if (w->arr.ctx != NULL) mlx_array_free(w->arr);
    napi_value code_val, msg_val;
    napi_create_string_utf8(env, "MLX_ERR_IO", NAPI_AUTO_LENGTH, &code_val);
    const char *msg = w->err[0] != '\0' ? w->err : "Disk I/O operation failed";
    napi_create_string_utf8(env, msg, NAPI_AUTO_LENGTH, &msg_val);
    napi_create_error(env, code_val, msg_val, &argv[0]);
  }

  napi_call_function(env, global, cb, w->is_save ? 1 : 2, argv, NULL);
  napi_delete_reference(env, w->cb_ref);
  napi_delete_async_work(env, w->work);
  free(w);
}

static napi_value Export_SaveNpy(napi_env env, napi_callback_info info) {
  napi_value args[3];
  if (!GetArgs(env, info, 3, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array arr;
  if (!ExtractMLXArray(env, args[1], &arr)) return NULL;

  napi_valuetype cb_type;
  if (napi_typeof(env, args[2], &cb_type) != napi_ok || cb_type != napi_function) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "saveNpy requires a callback function");
  }

  char *path = ExtractUTF8String(env, args[0]);
  if (path == NULL || path[0] == '\0') {
    free(path);
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "saveNpy requires a non-empty file path");
  }

  mlx_array contig = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  int cs = mlx_contiguous(&contig, arr, false, g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);
  if (!CheckMLXStatus(env, cs, "MLX_ERR_IO")) {
    free(path);
    if (contig.ctx != NULL) mlx_array_free(contig);
    return NULL;
  }

  NpyIOWork *w = (NpyIOWork *)calloc(1, sizeof(NpyIOWork));
  if (w == NULL) {
    free(path);
    mlx_array_free(contig);
    return ThrowMLXError(env, "MLX_ERR_IO", "Out of memory allocating NpyIOWork");
  }

  w->path = path;
  w->arr = contig;
  w->is_save = true;
  napi_create_reference(env, args[2], 1, &w->cb_ref);

  napi_value res_name;
  napi_create_string_utf8(env, "mlx-array:saveNpy", NAPI_AUTO_LENGTH, &res_name);
  if (napi_create_async_work(env, NULL, res_name, Execute_NpyIO, Complete_NpyIO, w, &w->work) != napi_ok ||
      napi_queue_async_work(env, w->work) != napi_ok) {
    mlx_array_free(w->arr);
    free(w->path);
    napi_delete_reference(env, w->cb_ref);
    if (w->work != NULL) napi_delete_async_work(env, w->work);
    free(w);
    return ThrowMLXError(env, "MLX_ERR_IO", "Failed to schedule saveNpy async work");
  }

  napi_value undef;
  napi_get_undefined(env, &undef);
  return undef;
}

static napi_value Export_LoadNpy(napi_env env, napi_callback_info info) {
  napi_value args[2];
  if (!GetArgs(env, info, 2, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  napi_valuetype cb_type;
  if (napi_typeof(env, args[1], &cb_type) != napi_ok || cb_type != napi_function) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "loadNpy requires a callback function");
  }

  char *path = ExtractUTF8String(env, args[0]);
  if (path == NULL || path[0] == '\0') {
    free(path);
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "loadNpy requires a non-empty file path");
  }

  NpyIOWork *w = (NpyIOWork *)calloc(1, sizeof(NpyIOWork));
  if (w == NULL) {
    free(path);
    return ThrowMLXError(env, "MLX_ERR_IO", "Out of memory allocating NpyIOWork");
  }

  w->path = path;
  w->arr = mlx_array_new();
  w->is_save = false;
  napi_create_reference(env, args[1], 1, &w->cb_ref);

  napi_value res_name;
  napi_create_string_utf8(env, "mlx-array:loadNpy", NAPI_AUTO_LENGTH, &res_name);
  if (napi_create_async_work(env, NULL, res_name, Execute_NpyIO, Complete_NpyIO, w, &w->work) != napi_ok ||
      napi_queue_async_work(env, w->work) != napi_ok) {
    free(w->path);
    napi_delete_reference(env, w->cb_ref);
    if (w->work != NULL) napi_delete_async_work(env, w->work);
    free(w);
    return ThrowMLXError(env, "MLX_ERR_IO", "Failed to schedule loadNpy async work");
  }

  napi_value undef;
  napi_get_undefined(env, &undef);
  return undef;
}

typedef struct {
  napi_async_work work;
  napi_ref cb_ref;
  char *path;
  mlx_map_string_to_array tensors_map;
  mlx_map_string_to_string meta_map;
  mlx_vector_array eval_vec;
  bool is_save;
  bool ok;
  char err[1024];
} SafetensorsIOWork;

static void Execute_SafetensorsIO(napi_env env, void *data) {
  (void)env;
  SafetensorsIOWork *w = (SafetensorsIOWork *)data;
  w->err[0] = '\0';

  if (w->is_save) {
    int es = EvalVectorSafe(w->eval_vec, w->err, sizeof(w->err));
    if (es != 0) {
      w->ok = false;
      return;
    }
    ResetMLXError();
    pthread_mutex_lock(&g_eval_mutex);
    int ss = mlx_save_safetensors(w->path, w->tensors_map, w->meta_map);
    bool save_err = (ss != 0 || tls_has_error);
    if (save_err) {
      snprintf(w->err, sizeof(w->err), "%s", tls_mlx_error[0] ? tls_mlx_error : "Failed to save .safetensors file");
      ResetMLXError();
    }
    pthread_mutex_unlock(&g_eval_mutex);
    if (save_err) {
      w->ok = false;
      return;
    }
    w->ok = true;
  } else {
    w->tensors_map = mlx_map_string_to_array_new();
    w->meta_map = mlx_map_string_to_string_new();
    ResetMLXError();
    pthread_mutex_lock(&g_eval_mutex);
    int ls = mlx_load_safetensors(&w->tensors_map, &w->meta_map, w->path, g_cpu_stream);
    bool load_err = (ls != 0 || tls_has_error);
    if (load_err) {
      snprintf(w->err, sizeof(w->err), "%s", tls_mlx_error[0] ? tls_mlx_error : "Failed to load .safetensors file");
      ResetMLXError();
    }
    pthread_mutex_unlock(&g_eval_mutex);
    if (load_err) {
      w->ok = false;
      return;
    }

    // Materialize every loaded tensor off-thread so ParallelFileReader closes its fd immediately!
    mlx_vector_array vec = mlx_vector_array_new();
    mlx_map_string_to_array_iterator it = mlx_map_string_to_array_iterator_new(w->tensors_map);
    while (true) {
      const char *key = NULL;
      mlx_array val = mlx_array_new();
      int step = mlx_map_string_to_array_iterator_next(&key, &val, it);
      if (step == 2) break;
      if (step != 0) {
        if (val.ctx != NULL) mlx_array_free(val);
        mlx_map_string_to_array_iterator_free(it);
        mlx_vector_array_free(vec);
        snprintf(w->err, sizeof(w->err), "Failed iterating loaded safetensors map");
        ResetMLXError();
        w->ok = false;
        return;
      }
      mlx_vector_array_append_value(vec, val);
      mlx_array_free(val);
    }
    mlx_map_string_to_array_iterator_free(it);

    if (mlx_vector_array_size(vec) > 0) {
      int es = EvalVectorSafe(vec, w->err, sizeof(w->err));
      mlx_vector_array_free(vec);
      if (es != 0) {
        w->ok = false;
        return;
      }
    } else {
      mlx_vector_array_free(vec);
    }
    w->ok = true;
  }
}

static void Complete_SafetensorsIO(napi_env env, napi_status status, void *data) {
  SafetensorsIOWork *w = (SafetensorsIOWork *)data;
  free(w->path);
  if (w->eval_vec.ctx != NULL) mlx_vector_array_free(w->eval_vec);

  napi_value cb, global, argv[2];
  napi_get_global(env, &global);
  napi_get_reference_value(env, w->cb_ref, &cb);
  napi_get_null(env, &argv[0]);
  napi_get_null(env, &argv[1]);

  if (status == napi_ok && w->ok) {
    if (!w->is_save) {
      napi_value tensors_obj, meta_obj, bundle_obj;
      napi_create_object(env, &tensors_obj);
      napi_create_object(env, &meta_obj);

      mlx_map_string_to_array_iterator t_it = mlx_map_string_to_array_iterator_new(w->tensors_map);
      while (true) {
        const char *key = NULL;
        mlx_array val = mlx_array_new();
        int step = mlx_map_string_to_array_iterator_next(&key, &val, t_it);
        if (step != 0) {
          if (val.ctx != NULL) mlx_array_free(val);
          break;
        }
        napi_value wrapped = WrapMLXArray(env, val);
        if (wrapped != NULL) {
          napi_set_named_property(env, tensors_obj, key, wrapped);
        }
      }
      mlx_map_string_to_array_iterator_free(t_it);

      mlx_map_string_to_string_iterator m_it = mlx_map_string_to_string_iterator_new(w->meta_map);
      while (true) {
        const char *key = NULL;
        const char *val = NULL;
        int step = mlx_map_string_to_string_iterator_next(&key, &val, m_it);
        if (step != 0) break;
        SetObjectString(env, meta_obj, key, val);
      }
      mlx_map_string_to_string_iterator_free(m_it);

      napi_create_object(env, &bundle_obj);
      napi_set_named_property(env, bundle_obj, "tensors", tensors_obj);
      napi_set_named_property(env, bundle_obj, "metadata", meta_obj);
      argv[1] = bundle_obj;
    }
  } else {
    napi_value code_val, msg_val;
    napi_create_string_utf8(env, "MLX_ERR_IO", NAPI_AUTO_LENGTH, &code_val);
    const char *msg = w->err[0] != '\0' ? w->err : "Safetensors I/O operation failed";
    napi_create_string_utf8(env, msg, NAPI_AUTO_LENGTH, &msg_val);
    napi_create_error(env, code_val, msg_val, &argv[0]);
  }

  if (w->tensors_map.ctx != NULL) mlx_map_string_to_array_free(w->tensors_map);
  if (w->meta_map.ctx != NULL) mlx_map_string_to_string_free(w->meta_map);

  napi_call_function(env, global, cb, w->is_save ? 1 : 2, argv, NULL);
  napi_delete_reference(env, w->cb_ref);
  napi_delete_async_work(env, w->work);
  free(w);
}

static napi_value Export_SaveSafetensors(napi_env env, napi_callback_info info) {
  napi_value args[6];
  if (!GetArgs(env, info, 6, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  napi_valuetype cb_type;
  if (napi_typeof(env, args[5], &cb_type) != napi_ok || cb_type != napi_function) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "saveSafetensors requires a callback function");
  }

  bool is_keys_arr = false, is_handles_arr = false, is_mkeys_arr = false, is_mvals_arr = false;
  napi_is_array(env, args[1], &is_keys_arr);
  napi_is_array(env, args[2], &is_handles_arr);
  napi_is_array(env, args[3], &is_mkeys_arr);
  napi_is_array(env, args[4], &is_mvals_arr);
  if (!is_keys_arr || !is_handles_arr || !is_mkeys_arr || !is_mvals_arr) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "saveSafetensors expects key/handle/metadata arrays");
  }

  uint32_t num_tensors = 0, num_handles = 0, num_mkeys = 0, num_mvals = 0;
  napi_get_array_length(env, args[1], &num_tensors);
  napi_get_array_length(env, args[2], &num_handles);
  napi_get_array_length(env, args[3], &num_mkeys);
  napi_get_array_length(env, args[4], &num_mvals);

  if (num_tensors == 0 || num_tensors != num_handles || num_mkeys != num_mvals) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "saveSafetensors requires at least one tensor and matching key/value arrays");
  }

  char *path = ExtractUTF8String(env, args[0]);
  if (path == NULL || path[0] == '\0') {
    free(path);
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "saveSafetensors requires a non-empty file path");
  }

  mlx_map_string_to_array tensors_map = mlx_map_string_to_array_new();
  mlx_map_string_to_string meta_map = mlx_map_string_to_string_new();
  mlx_vector_array eval_vec = mlx_vector_array_new();

  for (uint32_t i = 0; i < num_tensors; i++) {
    napi_value k_val, h_val;
    napi_get_element(env, args[1], i, &k_val);
    napi_get_element(env, args[2], i, &h_val);

    char *k_str = ExtractUTF8String(env, k_val);
    mlx_array arr;
    if (k_str == NULL || k_str[0] == '\0' || !ExtractMLXArray(env, h_val, &arr)) {
      if (k_str != NULL && k_str[0] == '\0') {
        ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Tensor key cannot be empty");
      } else if (k_str == NULL) {
        ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Tensor key must be a string");
      }
      free(k_str);
      free(path);
      mlx_map_string_to_array_free(tensors_map);
      mlx_map_string_to_string_free(meta_map);
      mlx_vector_array_free(eval_vec);
      return NULL;
    }

    mlx_array contig = mlx_array_new();
    pthread_mutex_lock(&g_eval_mutex);
    int cs = mlx_contiguous(&contig, arr, false, g_gpu_stream);
    pthread_mutex_unlock(&g_eval_mutex);
    if (!CheckMLXStatus(env, cs, "MLX_ERR_IO")) {
      free(k_str);
      free(path);
      if (contig.ctx != NULL) mlx_array_free(contig);
      mlx_map_string_to_array_free(tensors_map);
      mlx_map_string_to_string_free(meta_map);
      mlx_vector_array_free(eval_vec);
      return NULL;
    }

    mlx_map_string_to_array_insert(tensors_map, k_str, contig);
    mlx_vector_array_append_value(eval_vec, contig);
    mlx_array_free(contig);
    free(k_str);
  }

  for (uint32_t i = 0; i < num_mkeys; i++) {
    napi_value mk_val, mv_val;
    napi_get_element(env, args[3], i, &mk_val);
    napi_get_element(env, args[4], i, &mv_val);

    char *mk_str = ExtractUTF8String(env, mk_val);
    char *mv_str = ExtractUTF8String(env, mv_val);
    if (mk_str == NULL || mv_str == NULL) {
      free(mk_str);
      free(mv_str);
      free(path);
      mlx_map_string_to_array_free(tensors_map);
      mlx_map_string_to_string_free(meta_map);
      mlx_vector_array_free(eval_vec);
      return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Safetensors metadata keys and values must be strings");
    }
    mlx_map_string_to_string_insert(meta_map, mk_str, mv_str);
    free(mk_str);
    free(mv_str);
  }

  SafetensorsIOWork *w = (SafetensorsIOWork *)calloc(1, sizeof(SafetensorsIOWork));
  if (w == NULL) {
    free(path);
    mlx_map_string_to_array_free(tensors_map);
    mlx_map_string_to_string_free(meta_map);
    mlx_vector_array_free(eval_vec);
    return ThrowMLXError(env, "MLX_ERR_IO", "Out of memory allocating SafetensorsIOWork");
  }

  w->path = path;
  w->tensors_map = tensors_map;
  w->meta_map = meta_map;
  w->eval_vec = eval_vec;
  w->is_save = true;
  napi_create_reference(env, args[5], 1, &w->cb_ref);

  napi_value res_name;
  napi_create_string_utf8(env, "mlx-array:saveSafetensors", NAPI_AUTO_LENGTH, &res_name);
  if (napi_create_async_work(env, NULL, res_name, Execute_SafetensorsIO, Complete_SafetensorsIO, w, &w->work) != napi_ok ||
      napi_queue_async_work(env, w->work) != napi_ok) {
    mlx_map_string_to_array_free(w->tensors_map);
    mlx_map_string_to_string_free(w->meta_map);
    mlx_vector_array_free(w->eval_vec);
    free(w->path);
    napi_delete_reference(env, w->cb_ref);
    if (w->work != NULL) napi_delete_async_work(env, w->work);
    free(w);
    return ThrowMLXError(env, "MLX_ERR_IO", "Failed to schedule saveSafetensors async work");
  }

  napi_value undef;
  napi_get_undefined(env, &undef);
  return undef;
}

static napi_value Export_LoadSafetensors(napi_env env, napi_callback_info info) {
  napi_value args[2];
  if (!GetArgs(env, info, 2, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  napi_valuetype cb_type;
  if (napi_typeof(env, args[1], &cb_type) != napi_ok || cb_type != napi_function) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "loadSafetensors requires a callback function");
  }

  char *path = ExtractUTF8String(env, args[0]);
  if (path == NULL || path[0] == '\0') {
    free(path);
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "loadSafetensors requires a non-empty file path");
  }

  SafetensorsIOWork *w = (SafetensorsIOWork *)calloc(1, sizeof(SafetensorsIOWork));
  if (w == NULL) {
    free(path);
    return ThrowMLXError(env, "MLX_ERR_IO", "Out of memory allocating SafetensorsIOWork");
  }

  w->path = path;
  w->is_save = false;
  napi_create_reference(env, args[1], 1, &w->cb_ref);

  napi_value res_name;
  napi_create_string_utf8(env, "mlx-array:loadSafetensors", NAPI_AUTO_LENGTH, &res_name);
  if (napi_create_async_work(env, NULL, res_name, Execute_SafetensorsIO, Complete_SafetensorsIO, w, &w->work) != napi_ok ||
      napi_queue_async_work(env, w->work) != napi_ok) {
    free(w->path);
    napi_delete_reference(env, w->cb_ref);
    if (w->work != NULL) napi_delete_async_work(env, w->work);
    free(w);
    return ThrowMLXError(env, "MLX_ERR_IO", "Failed to schedule loadSafetensors async work");
  }

  napi_value undef;
  napi_get_undefined(env, &undef);
  return undef;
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
    MLX_METHOD("eye", Export_Eye),

    MLX_METHOD("evalSync", Export_EvalSync),
    MLX_METHOD("evalAsync", Export_EvalAsync),
    MLX_METHOD("astype", Export_Astype),
    MLX_METHOD("toTypedArray", Export_ToTypedArray),

    MLX_METHOD("reshape", Export_Reshape),
    MLX_METHOD("flatten", Export_Flatten),
    MLX_METHOD("squeeze", Export_Squeeze),
    MLX_METHOD("expandDims", Export_ExpandDims),
    MLX_METHOD("transpose", Export_Transpose),
    MLX_METHOD("broadcastTo", Export_BroadcastTo),
    MLX_METHOD("contiguous", Export_Contiguous),
    MLX_METHOD("slice", Export_Slice),
    MLX_METHOD("take", Export_Take),
    MLX_METHOD("concat", Export_Concat),
    MLX_METHOD("stack", Export_Stack),
    MLX_METHOD("splitEqual", Export_SplitEqual),
    MLX_METHOD("splitSections", Export_SplitSections),

    MLX_METHOD("add", Export_Add),
    MLX_METHOD("sub", Export_Sub),
    MLX_METHOD("mul", Export_Mul),
    MLX_METHOD("div", Export_Div),
    MLX_METHOD("pow", Export_Pow),
    MLX_METHOD("minimum", Export_Minimum),
    MLX_METHOD("maximum", Export_Maximum),
    MLX_METHOD("equal", Export_Equal),
    MLX_METHOD("notEqual", Export_NotEqual),
    MLX_METHOD("less", Export_Less),
    MLX_METHOD("lessEqual", Export_LessEqual),
    MLX_METHOD("greater", Export_Greater),
    MLX_METHOD("greaterEqual", Export_GreaterEqual),

    MLX_METHOD("neg", Export_Neg),
    MLX_METHOD("abs", Export_Abs),
    MLX_METHOD("sqrt", Export_Sqrt),
    MLX_METHOD("rsqrt", Export_Rsqrt),
    MLX_METHOD("square", Export_Square),
    MLX_METHOD("exp", Export_Exp),
    MLX_METHOD("log", Export_Log),
    MLX_METHOD("sin", Export_Sin),
    MLX_METHOD("cos", Export_Cos),

    MLX_METHOD("where", Export_Where),
    MLX_METHOD("clip", Export_Clip),

    MLX_METHOD("sum", Export_Sum),
    MLX_METHOD("mean", Export_Mean),
    MLX_METHOD("min", Export_Min),
    MLX_METHOD("max", Export_Max),
    MLX_METHOD("variance", Export_Var),
    MLX_METHOD("std", Export_Std),
    MLX_METHOD("norm", Export_Norm),
    MLX_METHOD("argmax", Export_Argmax),
    MLX_METHOD("argmin", Export_Argmin),

    MLX_METHOD("matmul", Export_Matmul),
    MLX_METHOD("softmax", Export_Softmax),
    MLX_METHOD("logSoftmax", Export_LogSoftmax),
    MLX_METHOD("topK", Export_TopK),
    MLX_METHOD("allocateAlignedBuffer", Export_AllocateAlignedBuffer),
    MLX_METHOD("fromBufferZeroCopy", Export_FromBufferZeroCopy),

    MLX_METHOD("saveNpy", Export_SaveNpy),
    MLX_METHOD("loadNpy", Export_LoadNpy),
    MLX_METHOD("saveSafetensors", Export_SaveSafetensors),
    MLX_METHOD("loadSafetensors", Export_LoadSafetensors)
  };

  napi_define_properties(env, exports, sizeof(desc) / sizeof(desc[0]), desc);
  return exports;
}

NAPI_MODULE(NODE_GYP_MODULE_NAME, init)

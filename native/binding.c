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

// ============================================================================
// 1. THREAD-LOCAL MLX ERROR TRAPPING & LAZY METAL BOOTSTRAP
// ============================================================================

static _Thread_local char tls_mlx_error[1024];
static _Thread_local bool tls_has_error = false;

static pthread_once_t g_metal_once = PTHREAD_ONCE_INIT;
static size_t g_cache_limit = 0;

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
  // Point MLX directly at the colocated default.metallib next to mlx.node (no chdir!)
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

  // Read initial cache limit without evicting anything
  size_t initial_limit = 0;
  size_t dummy = 0;
  if (mlx_set_cache_limit(&initial_limit, SIZE_MAX) == 0) {
    mlx_set_cache_limit(&dummy, initial_limit);
    g_cache_limit = initial_limit;
  }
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
// 2. N-API PROPERTY HELPERS
// ============================================================================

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
// 3. MILESTONE 1 EXPORTS: DEVICE & MEMORY METRICS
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
// 4. MODULE INITIALIZATION (STRICTLY LAZY — NO METAL CALLS, NO CHDIR)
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
    MLX_METHOD("setMemoryLimit", Export_SetMemoryLimit)
  };

  napi_define_properties(env, exports, sizeof(desc) / sizeof(desc[0]), desc);
  return exports;
}

NAPI_MODULE(NODE_GYP_MODULE_NAME, init)

#ifndef MLX_CORE_BRIDGE_H
#define MLX_CORE_BRIDGE_H

#include <node_api.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "mlx/c/mlx.h"

extern bool mlx_bridge_has_metal_device(void);

#define ARRAY_RESOURCE_MAGIC 0x4D4C5841u
#define METAL_KERNEL_RESOURCE_MAGIC 0x4D4C584Bu
#define CLOSURE_RESOURCE_MAGIC 0x4D4C5843u
#define VALUE_AND_GRAD_RESOURCE_MAGIC 0x4D4C5847u

#define MLX_MAX_NDIM 64
#define MLX_MAX_HOST_BUFFER_BYTES ((size_t)4ULL * 1024ULL * 1024ULL * 1024ULL)
#define MLX_MAX_RANDOM_SPLIT 65536

typedef struct {
  uint32_t magic;
  mlx_array arr;
  bool alive;
  int64_t tracked_bytes;
} ArrayResource;

typedef struct {
  uint32_t magic;
  mlx_fast_metal_kernel kernel;
  bool alive;
  uint32_t num_inputs;
  uint32_t num_outputs;
} MetalKernelResource;

typedef struct {
  uint32_t magic;
  mlx_closure cls;
  bool alive;
} ClosureResource;

typedef struct {
  uint32_t magic;
  mlx_closure_value_and_grad vag;
  bool alive;
} ValueAndGradResource;

extern _Thread_local char tls_mlx_error[1024];
extern _Thread_local bool tls_has_error;

extern pthread_mutex_t g_eval_mutex;
extern size_t g_cache_limit;
extern mlx_stream g_gpu_stream;
extern mlx_stream g_cpu_stream;

void Bridge_OnMLXError(const char *msg, void *data);

static inline void ResetMLXError(void) {
  tls_has_error = false;
  tls_mlx_error[0] = '\0';
}

static inline void SafeFreeArray(mlx_array *arr) {
  if (arr != NULL && arr->ctx != NULL) {
    mlx_array_free(*arr);
    arr->ctx = NULL;
  }
}

typedef int (*MLXUnaryArrayOpFn)(mlx_array *res, const mlx_array a, const mlx_stream s);
typedef int (*MLXBinaryArrayOpFn)(mlx_array *res, const mlx_array a, const mlx_array b, const mlx_stream s);
typedef int (*MLXAxisUnaryOpFn)(mlx_array *res, const mlx_array a, int axis, const mlx_stream s);
typedef int (*MLXAllAxesOpFn)(mlx_array *res, const mlx_array a, const mlx_stream s);
typedef int (*MLXExplicitAxesOpFn)(mlx_array *res, const mlx_array a, const int *axes, size_t axes_num, const mlx_stream s);
typedef int (*MLXAllFlagOpFn)(mlx_array *res, const mlx_array a, bool flag, const mlx_stream s);
typedef int (*MLXAxesFlagOpFn)(mlx_array *res, const mlx_array a, const int *axes, size_t axes_num, bool flag, const mlx_stream s);

typedef struct {
  MLXUnaryArrayOpFn fn;
  bool use_cpu;
  const char *err_code;
} MLXUnaryOpSpec;

typedef struct {
  MLXBinaryArrayOpFn fn;
  bool use_cpu;
  const char *err_code;
} MLXBinaryOpSpec;

typedef struct {
  MLXUnaryArrayOpFn flat_fn;
  MLXAxisUnaryOpFn axis_fn;
  const char *err_code;
} MLXOptionalAxisOpSpec;

typedef struct {
  MLXAllAxesOpFn all_fn;
  MLXExplicitAxesOpFn axes_fn;
  const char *err_code;
} MLXOptionalAxesOpSpec;

typedef struct {
  MLXAllFlagOpFn all_fn;
  MLXAxesFlagOpFn axes_fn;
  const char *err_code;
} MLXAxesFlagOpSpec;

napi_value ThrowMLXError(napi_env env, const char *code, const char *msg);
bool CheckMLXStatus(napi_env env, int status, const char *fallback_code);
void EnsureEvalMutexReady(void);
bool EnsureMetalReady(napi_env env);

bool DestroyArrayResource(napi_env env, ArrayResource *res);
bool ExtractTypedExternal(
  napi_env env,
  napi_value val,
  uint32_t expected_magic,
  const char *err_msg,
  void **out_ptr
);
napi_value WrapMLXArray(napi_env env, mlx_array arr);
napi_value WrapArrayPairObject(napi_env env, mlx_array a, const char *key_a, mlx_array b, const char *key_b);
bool ExtractMLXArray(napi_env env, napi_value val, mlx_array *out);
bool ExtractOptionalMLXArray(napi_env env, napi_value val, mlx_array *out);
napi_value WrapVectorArrayToJS(napi_env env, mlx_vector_array vec);
bool ExtractVectorArrayFromJS(napi_env env, napi_value js_arr, mlx_vector_array *out_vec, uint32_t *out_len);

napi_value Export_DispatchedUnaryOp(napi_env env, napi_callback_info info);
napi_value Export_DispatchedBinaryOp(napi_env env, napi_callback_info info);
napi_value Export_DispatchedOptionalAxisOp(napi_env env, napi_callback_info info);
napi_value Export_DispatchedOptionalAxesOp(napi_env env, napi_callback_info info);
napi_value Export_DispatchedAxesFlagOp(napi_env env, napi_callback_info info);

bool GetArgsAndData(napi_env env, napi_callback_info info, size_t expected, napi_value *args, void **out_data);
bool GetArgs(napi_env env, napi_callback_info info, size_t expected, napi_value *args);
bool ExtractInt32Tuple(napi_env env, const napi_value *vals, size_t count, int32_t *out, const char *err_msg);
bool ExtractFiniteFloatArg(napi_env env, napi_value val, float *out, const char *err_msg);
bool ExtractOptionalInt32Axis(napi_env env, napi_value val, bool *out_has_axis, int *out_axis);
bool ExtractOptionalAxesArray(napi_env env, napi_value val, bool *out_has_axes, const int **out_axes, size_t *out_len);
bool IsSupportedMLXArrayDtype(mlx_dtype dt);
bool ExtractDtypeArg(napi_env env, napi_value val, mlx_dtype *out_dtype);
bool ExtractShapeInt32(napi_env env, napi_value val, const int **out_ptr, int *out_ndim, size_t *out_product);
bool ExtractRawInt32Array(napi_env env, napi_value val, const int **out_ptr, size_t *out_len);
bool ExtractUTF8FixedNoNul(
  napi_env env,
  napi_value val,
  bool allow_null_default,
  const char *default_str,
  bool require_non_empty,
  char *buf,
  size_t buf_size,
  const char *err_msg
);
bool ExtractUTF8HeapNoNul(
  napi_env env,
  napi_value val,
  bool allow_null_empty,
  bool require_non_empty,
  char **out_str,
  const char *err_msg
);

napi_value CastAndWrapIfNeeded(napi_env env, mlx_array arr, mlx_dtype target_dtype);
int EvalVectorSafe(const mlx_vector_array vec, char *err_buf, size_t err_buf_len);
int EvalSingleSafe(mlx_array arr, char *err_buf, size_t err_buf_len);

void SetObjectDouble(napi_env env, napi_value obj, const char *key, double val);
void SetObjectString(napi_env env, napi_value obj, const char *key, const char *val);
bool DefineOwnPropertyValue(napi_env env, napi_value obj, const char *key, napi_value val);
bool DefineOwnPropertyString(napi_env env, napi_value obj, const char *key, const char *val);

#define MLX_METHOD(name, fn) \
  { name, NULL, fn, NULL, NULL, NULL, (napi_property_attributes)(napi_writable | napi_enumerable | napi_configurable), NULL }
#define MLX_METHOD_DATA(name, fn, data) \
  { name, NULL, fn, NULL, NULL, NULL, (napi_property_attributes)(napi_writable | napi_enumerable | napi_configurable), (void *)(data) }

napi_status RegisterFastQuantExports(napi_env env, napi_value exports);
napi_status RegisterRandomExports(napi_env env, napi_value exports);
napi_status RegisterFftConvExports(napi_env env, napi_value exports);
napi_status RegisterLinalgSortExports(napi_env env, napi_value exports);
napi_status RegisterTransformsExports(napi_env env, napi_value exports);

#endif

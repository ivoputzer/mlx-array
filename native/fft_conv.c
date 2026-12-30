#include "bridge.h"

static bool ExtractFftNormArg(napi_env env, napi_value val, mlx_fft_norm *out_norm) {
  int32_t code = -1;
  if (napi_get_value_int32(env, val, &code) != napi_ok) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Expected integer FFT normalization mode code");
    return false;
  }
  switch (code) {
    case 0:
      *out_norm = MLX_FFT_NORM_BACKWARD;
      return true;
    case 1:
      *out_norm = MLX_FFT_NORM_ORTHO;
      return true;
    case 2:
      *out_norm = MLX_FFT_NORM_FORWARD;
      return true;
    default:
      ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Invalid FFT normalization mode code");
      return false;
  }
}

static bool ValidateFftAxisAndN(
    napi_env env,
    mlx_array arr,
    int32_t n,
    int32_t axis,
    int *out_norm_axis) {
  size_t ndim = mlx_array_ndim(arr);
  if (ndim < 1) {
    ThrowMLXError(env, "MLX_ERR_SHAPE_MISMATCH", "FFT operations require at least a 1D tensor");
    return false;
  }
  if (n <= 0) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "FFT length n must be a positive integer");
    return false;
  }
  int norm_axis = axis < 0 ? (int)axis + (int)ndim : (int)axis;
  if (norm_axis < 0 || norm_axis >= (int)ndim) {
    ThrowMLXError(env, "MLX_ERR_OUT_OF_BOUNDS", "FFT axis is out of bounds for tensor rank");
    return false;
  }
  *out_norm_axis = norm_axis;
  return true;
}

static bool AssertMatchingArrayShapes(napi_env env, mlx_array a, mlx_array b, const char *err_msg) {
  size_t a_ndim = mlx_array_ndim(a);
  if (a_ndim != mlx_array_ndim(b)) {
    ThrowMLXError(env, "MLX_ERR_SHAPE_MISMATCH", err_msg);
    return false;
  }
  const int *a_shape = mlx_array_shape(a);
  const int *b_shape = mlx_array_shape(b);
  for (size_t d = 0; d < a_ndim; d++) {
    if (a_shape[d] != b_shape[d]) {
      ThrowMLXError(env, "MLX_ERR_SHAPE_MISMATCH", err_msg);
      return false;
    }
  }
  return true;
}

static int BuildComplexFromPairLocked(mlx_array real_arr, mlx_array imag_arr, mlx_array *out_complex) {
  mlx_array real_c = mlx_array_new();
  mlx_array imag_c = mlx_array_new();
  mlx_array j_unit = mlx_array_new_complex(0.0f, 1.0f);
  mlx_array imag_j = mlx_array_new();

  int status = (j_unit.ctx != NULL && !tls_has_error) ? 0 : 1;
  if (status == 0) status = mlx_astype(&real_c, real_arr, MLX_COMPLEX64, g_gpu_stream);
  if (status == 0 && !tls_has_error) status = mlx_astype(&imag_c, imag_arr, MLX_COMPLEX64, g_gpu_stream);
  if (status == 0 && !tls_has_error) status = mlx_multiply(&imag_j, imag_c, j_unit, g_gpu_stream);
  if (status == 0 && !tls_has_error) status = mlx_add(out_complex, real_c, imag_j, g_gpu_stream);

  SafeFreeArray(&real_c);
  SafeFreeArray(&imag_c);
  SafeFreeArray(&j_unit);
  SafeFreeArray(&imag_j);
  return status;
}

static int SplitComplexToPairLocked(mlx_array spec, mlx_array *out_real, mlx_array *out_imag) {
  int status = mlx_real(out_real, spec, g_gpu_stream);
  if (status == 0 && !tls_has_error) {
    status = mlx_imag(out_imag, spec, g_gpu_stream);
  }
  return status;
}

// driver.rfft(a, n, axis, normCode) -> { real, imag } (both float32 MLXArray handles)
static napi_value Export_Rfft(napi_env env, napi_callback_info info) {
  napi_value args[4];
  if (!GetArgs(env, info, 4, args) || !EnsureMetalReady(env)) return NULL;

  mlx_array a;
  if (!ExtractMLXArray(env, args[0], &a)) return NULL;

  int32_t params[2] = { 0, -1 };
  if (!ExtractInt32Tuple(env, &args[1], 2, params, "rfft requires integer n and axis")) return NULL;

  mlx_fft_norm norm;
  int norm_axis = 0;
  if (!ExtractFftNormArg(env, args[3], &norm) ||
      !ValidateFftAxisAndN(env, a, params[0], params[1], &norm_axis)) {
    return NULL;
  }

  mlx_array spec = mlx_array_new();
  mlx_array real_arr = mlx_array_new();
  mlx_array imag_arr = mlx_array_new();

  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_fft_rfft(&spec, a, (int)params[0], norm_axis, norm, g_gpu_stream);
  if (status == 0 && !tls_has_error) {
    status = SplitComplexToPairLocked(spec, &real_arr, &imag_arr);
  }
  pthread_mutex_unlock(&g_eval_mutex);

  SafeFreeArray(&spec);

  if (!CheckMLXStatus(env, status, "MLX_ERR_EVAL_FAILED")) {
    SafeFreeArray(&real_arr);
    SafeFreeArray(&imag_arr);
    return NULL;
  }
  return WrapArrayPairObject(env, real_arr, "real", imag_arr, "imag");
}

// driver.rfftMagnitude(a, n, axis, normCode, power) -> float32 MLXArray handle
static napi_value Export_RfftMagnitude(napi_env env, napi_callback_info info) {
  napi_value args[5];
  if (!GetArgs(env, info, 5, args) || !EnsureMetalReady(env)) return NULL;

  mlx_array a;
  if (!ExtractMLXArray(env, args[0], &a)) return NULL;

  int32_t p[2] = { 0, -1 };
  bool power = false;
  if (!ExtractInt32Tuple(env, &args[1], 2, p, "rfftMagnitude requires integer n, axis, and boolean power") ||
      napi_get_value_bool(env, args[4], &power) != napi_ok) {
    if (!tls_has_error) {
      bool has_exc = false;
      if (napi_is_exception_pending(env, &has_exc) == napi_ok && !has_exc) {
        return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "rfftMagnitude requires integer n, axis, and boolean power");
      }
    }
    return NULL;
  }

  mlx_fft_norm norm;
  int norm_axis = 0;
  if (!ExtractFftNormArg(env, args[3], &norm) || !ValidateFftAxisAndN(env, a, p[0], p[1], &norm_axis)) {
    return NULL;
  }

  mlx_array spec = mlx_array_new(), re = mlx_array_new(), im = mlx_array_new();
  mlx_array re2 = mlx_array_new(), im2 = mlx_array_new(), out = mlx_array_new();

  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_fft_rfft(&spec, a, (int)p[0], norm_axis, norm, g_gpu_stream);
  if (status == 0 && !tls_has_error) {
    if (!power) {
      status = mlx_abs(&out, spec, g_gpu_stream);
    } else {
      status = mlx_real(&re, spec, g_gpu_stream);
      if (status == 0 && !tls_has_error) status = mlx_imag(&im, spec, g_gpu_stream);
      if (status == 0 && !tls_has_error) status = mlx_square(&re2, re, g_gpu_stream);
      if (status == 0 && !tls_has_error) status = mlx_square(&im2, im, g_gpu_stream);
      if (status == 0 && !tls_has_error) status = mlx_add(&out, re2, im2, g_gpu_stream);
    }
  }
  pthread_mutex_unlock(&g_eval_mutex);

  SafeFreeArray(&spec);
  SafeFreeArray(&re);
  SafeFreeArray(&im);
  SafeFreeArray(&re2);
  SafeFreeArray(&im2);

  if (!CheckMLXStatus(env, status, "MLX_ERR_EVAL_FAILED")) {
    SafeFreeArray(&out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

// driver.irfft(real, imag, n, axis, normCode) -> float32 MLXArray handle
static napi_value Export_Irfft(napi_env env, napi_callback_info info) {
  napi_value args[5];
  if (!GetArgs(env, info, 5, args) || !EnsureMetalReady(env)) return NULL;

  mlx_array real_arr, imag_arr;
  if (!ExtractMLXArray(env, args[0], &real_arr) ||
      !ExtractMLXArray(env, args[1], &imag_arr) ||
      !AssertMatchingArrayShapes(env, real_arr, imag_arr, "irfft real and imag tensors must have matching shapes")) {
    return NULL;
  }

  int32_t params[2] = { 0, -1 };
  if (!ExtractInt32Tuple(env, &args[2], 2, params, "irfft requires integer n and axis")) return NULL;

  mlx_fft_norm norm;
  int norm_axis = 0;
  if (!ExtractFftNormArg(env, args[4], &norm) ||
      !ValidateFftAxisAndN(env, real_arr, params[0], params[1], &norm_axis)) {
    return NULL;
  }

  mlx_array spec = mlx_array_new();
  mlx_array out = mlx_array_new();

  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = BuildComplexFromPairLocked(real_arr, imag_arr, &spec);
  if (status == 0 && !tls_has_error) {
    status = mlx_fft_irfft(&out, spec, (int)params[0], norm_axis, norm, g_gpu_stream);
  }
  pthread_mutex_unlock(&g_eval_mutex);

  SafeFreeArray(&spec);

  if (!CheckMLXStatus(env, status, "MLX_ERR_EVAL_FAILED")) {
    SafeFreeArray(&out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

typedef struct {
  bool inverse;
} Fft2DirSpec;

// Shared dispatcher for driver.fft2 and driver.ifft2:
// (real, imagOrNull, nInt32[2], axesInt32[2], normCode) -> { real, imag } (both float32 MLXArray handles)
static napi_value Export_DispatchedComplexFft2(napi_env env, napi_callback_info info) {
  napi_value args[5];
  const Fft2DirSpec *spec_dir = NULL;
  if (!GetArgsAndData(env, info, 5, args, (void **)&spec_dir) || !EnsureMetalReady(env)) return NULL;
  bool inverse = spec_dir->inverse;

  mlx_array real_arr;
  if (!ExtractMLXArray(env, args[0], &real_arr)) return NULL;

  size_t r_ndim = mlx_array_ndim(real_arr);
  if (r_ndim < 2) {
    return ThrowMLXError(env, "MLX_ERR_SHAPE_MISMATCH", "2D FFT operations require at least a 2D tensor");
  }

  mlx_array imag_arr = { NULL };
  if (!ExtractOptionalMLXArray(env, args[1], &imag_arr)) return NULL;
  if (imag_arr.ctx != NULL &&
      !AssertMatchingArrayShapes(env, real_arr, imag_arr, "2D FFT real and imag tensors must have matching shapes")) {
    return NULL;
  }

  const int *n_ptr = NULL;
  size_t n_len = 0;
  if (!ExtractRawInt32Array(env, args[2], &n_ptr, &n_len)) return NULL;
  if (n_len != 2 || n_ptr[0] <= 0 || n_ptr[1] <= 0) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "2D FFT requires an Int32Array of 2 positive transform sizes");
  }
  int n_vals[2] = { n_ptr[0], n_ptr[1] };

  const int *axes_ptr = NULL;
  size_t axes_len = 0;
  if (!ExtractRawInt32Array(env, args[3], &axes_ptr, &axes_len)) return NULL;
  if (axes_len != 2) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "2D FFT requires an Int32Array of 2 axes");
  }
  int norm_axes[2];
  for (int i = 0; i < 2; i++) {
    int ax = axes_ptr[i] < 0 ? axes_ptr[i] + (int)r_ndim : axes_ptr[i];
    if (ax < 0 || ax >= (int)r_ndim) {
      return ThrowMLXError(env, "MLX_ERR_OUT_OF_BOUNDS", "2D FFT axis is out of bounds for tensor rank");
    }
    norm_axes[i] = ax;
  }
  if (norm_axes[0] == norm_axes[1]) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "2D FFT axes must be distinct");
  }

  mlx_fft_norm norm;
  if (!ExtractFftNormArg(env, args[4], &norm)) return NULL;

  mlx_array in_complex = mlx_array_new();
  mlx_array spec = mlx_array_new();
  mlx_array out_real = mlx_array_new();
  mlx_array out_imag = mlx_array_new();

  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = 0;
  mlx_array fft_in = real_arr;

  if (imag_arr.ctx != NULL) {
    status = BuildComplexFromPairLocked(real_arr, imag_arr, &in_complex);
    fft_in = in_complex;
  }
  if (status == 0 && !tls_has_error) {
    status = inverse
      ? mlx_fft_ifft2(&spec, fft_in, n_vals, 2, norm_axes, 2, norm, g_gpu_stream)
      : mlx_fft_fft2(&spec, fft_in, n_vals, 2, norm_axes, 2, norm, g_gpu_stream);
  }
  if (status == 0 && !tls_has_error) {
    status = SplitComplexToPairLocked(spec, &out_real, &out_imag);
  }
  pthread_mutex_unlock(&g_eval_mutex);

  SafeFreeArray(&in_complex);
  SafeFreeArray(&spec);

  if (!CheckMLXStatus(env, status, "MLX_ERR_EVAL_FAILED")) {
    SafeFreeArray(&out_real);
    SafeFreeArray(&out_imag);
    return NULL;
  }
  return WrapArrayPairObject(env, out_real, "real", out_imag, "imag");
}

// driver.asStrided(a, shapeInt32, stridesInt32OrBigInt64, offset) -> MLXArray handle
static napi_value Export_AsStrided(napi_env env, napi_callback_info info) {
  napi_value args[4];
  if (!GetArgs(env, info, 4, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array a;
  if (!ExtractMLXArray(env, args[0], &a)) return NULL;

  const int *shape = NULL;
  int ndim = 0;
  size_t out_product = 0;
  if (!ExtractShapeInt32(env, args[1], &shape, &ndim, &out_product)) return NULL;

  napi_typedarray_type ta_type;
  size_t strides_len = 0;
  void *strides_data = NULL;
  size_t byte_offset = 0;
  if (napi_get_typedarray_info(env, args[2], &ta_type, &strides_len, &strides_data, NULL, &byte_offset) != napi_ok ||
      (ta_type != napi_int32_array && ta_type != napi_bigint64_array)) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "asStrided strides must be an Int32Array or BigInt64Array");
  }
  if (strides_len != (size_t)ndim) {
    return ThrowMLXError(env, "MLX_ERR_SHAPE_MISMATCH", "asStrided strides length must match shape rank");
  }

  double raw_offset = 0.0;
  if (napi_get_value_double(env, args[3], &raw_offset) != napi_ok ||
      !isfinite(raw_offset) ||
      raw_offset < 0.0 ||
      floor(raw_offset) != raw_offset ||
      raw_offset > 9007199254740991.0) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "asStrided offset must be a non-negative integer");
  }
  size_t offset = (size_t)raw_offset;

  int64_t stack_strides[16];
  int64_t *heap_strides = NULL;
  int64_t *strides_buf = stack_strides;
  if (ndim > 16) {
    heap_strides = (int64_t *)malloc(sizeof(int64_t) * (size_t)ndim);
    if (heap_strides == NULL) {
      return ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Out of memory allocating strides buffer");
    }
    strides_buf = heap_strides;
  }

  const char *raw_bytes = strides_len > 0 ? ((const char *)strides_data + byte_offset) : NULL;
  for (int i = 0; i < ndim; i++) {
    int64_t st = (ta_type == napi_bigint64_array)
      ? ((const int64_t *)raw_bytes)[i]
      : (int64_t)((const int32_t *)raw_bytes)[i];
    if (st < 0) {
      free(heap_strides);
      return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "asStrided strides must be non-negative");
    }
    strides_buf[i] = st;
  }

  // Bounds check against flattened source array size so views never read out of bounds
  size_t src_size = mlx_array_size(a);
  if (out_product > 0) {
    size_t max_idx = offset;
    for (int i = 0; i < ndim; i++) {
      size_t extent = (size_t)(shape[i] - 1);
      size_t st = (size_t)strides_buf[i];
      if (extent > 0 && st > 0) {
        if (extent > (SIZE_MAX - max_idx) / st) {
          free(heap_strides);
          return ThrowMLXError(env, "MLX_ERR_OUT_OF_BOUNDS", "asStrided view span overflows buffer bounds");
        }
        max_idx += extent * st;
      }
    }
    if (max_idx >= src_size) {
      free(heap_strides);
      return ThrowMLXError(env, "MLX_ERR_OUT_OF_BOUNDS", "asStrided view exceeds source tensor element count");
    }
  } else if (offset > src_size) {
    free(heap_strides);
    return ThrowMLXError(env, "MLX_ERR_OUT_OF_BOUNDS", "asStrided offset exceeds source tensor element count");
  }

  int dummy_shape = 0;
  int64_t dummy_stride = 0;
  mlx_array out = mlx_array_new();

  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_as_strided(
    &out,
    a,
    ndim > 0 ? shape : &dummy_shape,
    (size_t)ndim,
    ndim > 0 ? strides_buf : &dummy_stride,
    (size_t)ndim,
    offset,
    g_gpu_stream
  );
  pthread_mutex_unlock(&g_eval_mutex);

  free(heap_strides);

  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

// driver.stftPad(a, axis, padLeft, padRight, mode) -> MLXArray handle
static napi_value Export_StftPad(napi_env env, napi_callback_info info) {
  napi_value args[5];
  if (!GetArgs(env, info, 5, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array a;
  if (!ExtractMLXArray(env, args[0], &a)) return NULL;

  int32_t axis = 0;
  int32_t pad_left = 0;
  int32_t pad_right = 0;
  if (napi_get_value_int32(env, args[1], &axis) != napi_ok ||
      napi_get_value_int32(env, args[2], &pad_left) != napi_ok ||
      napi_get_value_int32(env, args[3], &pad_right) != napi_ok ||
      pad_left < 0 ||
      pad_right < 0) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "stftPad requires integer axis and non-negative pad widths");
  }

  size_t ndim = mlx_array_ndim(a);
  if (ndim < 1) {
    return ThrowMLXError(env, "MLX_ERR_SHAPE_MISMATCH", "stftPad requires at least a 1D tensor");
  }
  int norm_axis = axis < 0 ? (int)axis + (int)ndim : (int)axis;
  if (norm_axis < 0 || norm_axis >= (int)ndim) {
    return ThrowMLXError(env, "MLX_ERR_OUT_OF_BOUNDS", "stftPad axis is out of bounds");
  }

  int64_t padded_dim = (int64_t)mlx_array_dim(a, norm_axis) + (int64_t)pad_left + (int64_t)pad_right;
  if (padded_dim > (int64_t)INT_MAX) {
    return ThrowMLXError(env, "MLX_ERR_SHAPE_MISMATCH", "stftPad output dimension overflows int32");
  }

  char mode_buf[32] = { 0 };
  if (!ExtractUTF8FixedNoNul(env, args[4], false, NULL, true, mode_buf, sizeof(mode_buf), "stftPad mode must be a string")) {
    return NULL;
  }
  if (strcmp(mode_buf, "constant") != 0 &&
      strcmp(mode_buf, "reflect") != 0 &&
      strcmp(mode_buf, "symmetric") != 0 &&
      strcmp(mode_buf, "edge") != 0) {
    return ThrowMLXError(
      env,
      "MLX_ERR_INVALID_ARG",
      "stftPad mode must be \"reflect\", \"constant\", \"symmetric\", or \"edge\""
    );
  }

  int low_pad = (int)pad_left;
  int high_pad = (int)pad_right;
  mlx_array zero_val = mlx_array_new();
  mlx_array out = mlx_array_new();

  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  zero_val = mlx_array_new_float32(0.0f);
  int status = (zero_val.ctx != NULL && !tls_has_error) ? 0 : 1;
  if (status == 0) {
    status = mlx_pad(
      &out,
      a,
      &norm_axis,
      1,
      &low_pad,
      1,
      &high_pad,
      1,
      zero_val,
      mode_buf,
      g_gpu_stream
    );
  }
  pthread_mutex_unlock(&g_eval_mutex);

  if (zero_val.ctx != NULL) mlx_array_free(zero_val);

  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static bool CheckConvSpatialAxis(int in_dim, int k_dim, int pad, int dil) {
  int64_t eff_k = k_dim > 0 ? (1LL + (int64_t)dil * ((int64_t)k_dim - 1LL)) : 0LL;
  int64_t padded = (int64_t)in_dim + 2LL * (int64_t)pad;
  return eff_k > 0 && eff_k <= (int64_t)INT_MAX && padded <= (int64_t)INT_MAX && padded >= eff_k;
}

static bool CheckConvTransposeSpatialAxis(
    napi_env env,
    int in_dim,
    int k_dim,
    int stride,
    int pad,
    int dil,
    int out_pad) {
  if (in_dim <= 0 || k_dim <= 0) {
    ThrowMLXError(env, "MLX_ERR_SHAPE_MISMATCH", "convTranspose spatial/kernel dimensions must be >= 1");
    return false;
  }
  int64_t out_dim = ((int64_t)in_dim - 1LL) * (int64_t)stride - 2LL * (int64_t)pad +
                    (int64_t)dil * ((int64_t)k_dim - 1LL) + (int64_t)out_pad + 1LL;
  if (out_dim <= 0 || out_dim > (int64_t)INT_MAX) {
    ThrowMLXError(env, "MLX_ERR_SHAPE_MISMATCH", "convTranspose output dimension overflows or underflows int32");
    return false;
  }
  return true;
}

// driver.conv1d(input, weight, stride, padding, dilation, groups) -> MLXArray handle
static napi_value Export_Conv1d(napi_env env, napi_callback_info info) {
  napi_value args[6];
  if (!GetArgs(env, info, 6, args) || !EnsureMetalReady(env)) return NULL;

  mlx_array input, weight;
  int32_t p[4] = { 1, 0, 1, 1 };
  if (!ExtractMLXArray(env, args[0], &input) ||
      !ExtractMLXArray(env, args[1], &weight) ||
      !ExtractInt32Tuple(env, &args[2], 4, p, "conv1d requires integer stride, padding, dilation, and groups")) {
    return NULL;
  }
  if (p[0] <= 0 || p[1] < 0 || p[2] <= 0 || p[3] <= 0) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "conv1d requires positive stride/dilation/groups and non-negative padding");
  }
  if (mlx_array_ndim(input) == 3 && mlx_array_ndim(weight) == 3 &&
      !CheckConvSpatialAxis(mlx_array_dim(input, 1), mlx_array_dim(weight, 1), p[1], p[2])) {
    return ThrowMLXError(env, "MLX_ERR_SHAPE_MISMATCH", "conv1d spatial/kernel dimensions overflow or underflow int32");
  }

  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_conv1d(&out, input, weight, p[0], p[1], p[2], p[3], g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    SafeFreeArray(&out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

// driver.conv2d(input, weight, strideH, strideW, padH, padW, dilH, dilW, groups) -> MLXArray handle
static napi_value Export_Conv2d(napi_env env, napi_callback_info info) {
  napi_value args[9];
  if (!GetArgs(env, info, 9, args) || !EnsureMetalReady(env)) return NULL;

  mlx_array input, weight;
  int32_t p[7] = { 1, 1, 0, 0, 1, 1, 1 };
  if (!ExtractMLXArray(env, args[0], &input) ||
      !ExtractMLXArray(env, args[1], &weight) ||
      !ExtractInt32Tuple(env, &args[2], 7, p, "conv2d requires integer stride, padding, dilation, and groups")) {
    return NULL;
  }
  if (p[0] <= 0 || p[1] <= 0 || p[2] < 0 || p[3] < 0 || p[4] <= 0 || p[5] <= 0 || p[6] <= 0) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "conv2d requires positive stride/dilation/groups and non-negative padding");
  }
  if (mlx_array_ndim(input) == 4 && mlx_array_ndim(weight) == 4 &&
      (!CheckConvSpatialAxis(mlx_array_dim(input, 1), mlx_array_dim(weight, 1), p[2], p[4]) ||
       !CheckConvSpatialAxis(mlx_array_dim(input, 2), mlx_array_dim(weight, 2), p[3], p[5]))) {
    return ThrowMLXError(env, "MLX_ERR_SHAPE_MISMATCH", "conv2d spatial/kernel dimensions overflow or underflow int32");
  }

  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_conv2d(&out, input, weight, p[0], p[1], p[2], p[3], p[4], p[5], p[6], g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    SafeFreeArray(&out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

// driver.convTranspose1d(input, weight, stride, padding, dilation, outputPadding, groups) -> MLXArray handle
static napi_value Export_ConvTranspose1d(napi_env env, napi_callback_info info) {
  napi_value args[7];
  if (!GetArgs(env, info, 7, args) || !EnsureMetalReady(env)) return NULL;

  mlx_array input, weight;
  int32_t p[5] = { 1, 0, 1, 0, 1 };
  if (!ExtractMLXArray(env, args[0], &input) ||
      !ExtractMLXArray(env, args[1], &weight) ||
      !ExtractInt32Tuple(env, &args[2], 5, p, "convTranspose1d requires integer stride, padding, dilation, outputPadding, and groups")) {
    return NULL;
  }
  if (p[0] <= 0 || p[1] < 0 || p[2] <= 0 || p[3] < 0 || p[4] <= 0) {
    return ThrowMLXError(
      env,
      "MLX_ERR_INVALID_ARG",
      "convTranspose1d requires positive stride/dilation/groups and non-negative padding/outputPadding"
    );
  }
  if (mlx_array_ndim(input) == 3 && mlx_array_ndim(weight) == 3 &&
      !CheckConvTransposeSpatialAxis(env, mlx_array_dim(input, 1), mlx_array_dim(weight, 1), p[0], p[1], p[2], p[3])) {
    return NULL;
  }

  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_conv_transpose1d(&out, input, weight, p[0], p[1], p[2], p[3], p[4], g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    SafeFreeArray(&out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

// driver.convTranspose2d(input, weight, strideH, strideW, padH, padW, dilH, dilW, outPadH, outPadW, groups) -> MLXArray handle
static napi_value Export_ConvTranspose2d(napi_env env, napi_callback_info info) {
  napi_value args[11];
  if (!GetArgs(env, info, 11, args) || !EnsureMetalReady(env)) return NULL;

  mlx_array input, weight;
  int32_t p[9] = { 1, 1, 0, 0, 1, 1, 0, 0, 1 };
  if (!ExtractMLXArray(env, args[0], &input) ||
      !ExtractMLXArray(env, args[1], &weight) ||
      !ExtractInt32Tuple(env, &args[2], 9, p, "convTranspose2d requires integer stride, padding, dilation, outputPadding, and groups")) {
    return NULL;
  }
  if (p[0] <= 0 || p[1] <= 0 || p[2] < 0 || p[3] < 0 || p[4] <= 0 || p[5] <= 0 || p[6] < 0 || p[7] < 0 || p[8] <= 0) {
    return ThrowMLXError(
      env,
      "MLX_ERR_INVALID_ARG",
      "convTranspose2d requires positive stride/dilation/groups and non-negative padding/outputPadding"
    );
  }
  if (mlx_array_ndim(input) == 4 && mlx_array_ndim(weight) == 4 &&
      (!CheckConvTransposeSpatialAxis(env, mlx_array_dim(input, 1), mlx_array_dim(weight, 1), p[0], p[2], p[4], p[6]) ||
       !CheckConvTransposeSpatialAxis(env, mlx_array_dim(input, 2), mlx_array_dim(weight, 2), p[1], p[3], p[5], p[7]))) {
    return NULL;
  }

  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_conv_transpose2d(&out, input, weight, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    SafeFreeArray(&out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

napi_status RegisterFftConvExports(napi_env env, napi_value exports) {
  static const Fft2DirSpec kFft2Fwd = { false };
  static const Fft2DirSpec kFft2Inv = { true };

  napi_property_descriptor desc[] = {
    MLX_METHOD("rfft", Export_Rfft),
    MLX_METHOD("rfftMagnitude", Export_RfftMagnitude),
    MLX_METHOD("irfft", Export_Irfft),
    MLX_METHOD_DATA("fft2", Export_DispatchedComplexFft2, &kFft2Fwd),
    MLX_METHOD_DATA("ifft2", Export_DispatchedComplexFft2, &kFft2Inv),
    MLX_METHOD("asStrided", Export_AsStrided),
    MLX_METHOD("stftPad", Export_StftPad),
    MLX_METHOD("conv1d", Export_Conv1d),
    MLX_METHOD("conv2d", Export_Conv2d),
    MLX_METHOD("convTranspose1d", Export_ConvTranspose1d),
    MLX_METHOD("convTranspose2d", Export_ConvTranspose2d)
  };
  return napi_define_properties(env, exports, sizeof(desc) / sizeof(desc[0]), desc);
}

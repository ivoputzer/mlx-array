#include <node_api.h>
#include <stdbool.h>
#include <stdio.h>
#include "mlx/c/mlx.h"

extern bool mlx_bridge_has_metal_device(void);

static _Thread_local char tls_mlx_error[1024];
static _Thread_local bool tls_has_error = false;

static void Bridge_OnMLXError(const char *msg, void *data) {
  (void)data;
  tls_has_error = true;
  snprintf(tls_mlx_error, sizeof(tls_mlx_error), "%s", msg ? msg : "Unknown MLX error");
}

static napi_value init(napi_env env, napi_value exports) {
  // Override default exit(-1) error handler without touching Metal at dlopen time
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
    }
  };

  napi_define_properties(env, exports, sizeof(desc) / sizeof(desc[0]), desc);
  return exports;
}

NAPI_MODULE(NODE_GYP_MODULE_NAME, init)

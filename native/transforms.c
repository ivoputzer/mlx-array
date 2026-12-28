#include "bridge.h"

// ============================================================================
// v0.4-m1: AUTOGRAD & FUNCTION TRANSFORMS (vjp, jvp, valueAndGrad, checkpoint)
// ============================================================================

typedef struct ClosurePayload {
  napi_env env;
  pthread_t owner_thread;
  napi_ref fn_ref;
  bool env_alive;
  bool in_active_list;
  struct ClosurePayload *prev;
  struct ClosurePayload *next;
  struct ClosurePayload *deferred_next;
} ClosurePayload;

typedef struct RegisteredEnvNode {
  napi_env env;
  struct RegisteredEnvNode *next;
} RegisteredEnvNode;

static pthread_mutex_t g_closure_list_mutex = PTHREAD_MUTEX_INITIALIZER;
static ClosurePayload *g_active_closures_head = NULL;
static ClosurePayload *g_deferred_dtor_head = NULL;
static RegisteredEnvNode *g_registered_envs_head = NULL;

typedef struct {
  bool active;
  napi_env env;
  napi_ref err_ref;
} PendingJSException;

static _Thread_local PendingJSException tls_pending_js_exc = { false, NULL, NULL };

static void ClearPendingJSException(napi_env env) {
  if (tls_pending_js_exc.active) {
    if (tls_pending_js_exc.err_ref != NULL && tls_pending_js_exc.env == env) {
      napi_delete_reference(env, tls_pending_js_exc.err_ref);
    }
    tls_pending_js_exc.active = false;
    tls_pending_js_exc.env = NULL;
    tls_pending_js_exc.err_ref = NULL;
  }
}

static bool RethrowPendingJSException(napi_env env) {
  if (!tls_pending_js_exc.active) {
    return false;
  }
  napi_value err_val = NULL;
  if (tls_pending_js_exc.err_ref != NULL && tls_pending_js_exc.env == env) {
    napi_get_reference_value(env, tls_pending_js_exc.err_ref, &err_val);
    napi_delete_reference(env, tls_pending_js_exc.err_ref);
  }
  tls_pending_js_exc.active = false;
  tls_pending_js_exc.env = NULL;
  tls_pending_js_exc.err_ref = NULL;
  ResetMLXError();

  if (err_val != NULL) {
    napi_throw(env, err_val);
  } else {
    ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "JavaScript callback threw during MLX transform trace");
  }
  return true;
}

static void DrainDeferredClosurePayloads(napi_env env) {
  ClosurePayload *to_free_head = NULL;

  pthread_mutex_lock(&g_closure_list_mutex);
  ClosurePayload **curr = &g_deferred_dtor_head;
  while (*curr != NULL) {
    ClosurePayload *node = *curr;
    if (node->env == env) {
      *curr = node->deferred_next;
      node->deferred_next = to_free_head;
      to_free_head = node;
    } else {
      curr = &node->deferred_next;
    }
  }
  pthread_mutex_unlock(&g_closure_list_mutex);

  while (to_free_head != NULL) {
    ClosurePayload *next = to_free_head->deferred_next;
    if (to_free_head->env_alive && to_free_head->fn_ref != NULL) {
      napi_delete_reference(env, to_free_head->fn_ref);
      to_free_head->fn_ref = NULL;
    }
    free(to_free_head);
    to_free_head = next;
  }
}

static void OnEnvCleanupClosures(void *arg) {
  napi_env env = (napi_env)arg;

  if (tls_pending_js_exc.active && tls_pending_js_exc.env == env) {
    if (tls_pending_js_exc.err_ref != NULL) {
      napi_delete_reference(env, tls_pending_js_exc.err_ref);
    }
    tls_pending_js_exc.active = false;
    tls_pending_js_exc.env = NULL;
    tls_pending_js_exc.err_ref = NULL;
  }

  // Collect all active fn_refs for this env while env is still alive,
  // marking env_alive = false so late C++ shared_ptr destructors only free(payload).
  size_t active_count = 0;
  pthread_mutex_lock(&g_closure_list_mutex);
  for (ClosurePayload *p = g_active_closures_head; p != NULL; p = p->next) {
    if (p->env == env) {
      active_count++;
    }
  }

  napi_ref *refs_to_delete = active_count > 0
    ? (napi_ref *)malloc(sizeof(napi_ref) * active_count)
    : NULL;
  size_t ref_idx = 0;

  for (ClosurePayload *p = g_active_closures_head; p != NULL; p = p->next) {
    if (p->env == env) {
      p->env_alive = false;
      if (p->fn_ref != NULL) {
        if (refs_to_delete != NULL) {
          refs_to_delete[ref_idx++] = p->fn_ref;
        }
        p->fn_ref = NULL;
      }
    }
  }

  // Extract any deferred dtors for this env
  ClosurePayload *deferred_head = NULL;
  ClosurePayload **curr = &g_deferred_dtor_head;
  while (*curr != NULL) {
    ClosurePayload *node = *curr;
    if (node->env == env) {
      *curr = node->deferred_next;
      node->deferred_next = deferred_head;
      deferred_head = node;
    } else {
      curr = &node->deferred_next;
    }
  }

  // Remove env registration node
  RegisteredEnvNode **env_curr = &g_registered_envs_head;
  while (*env_curr != NULL) {
    RegisteredEnvNode *en = *env_curr;
    if (en->env == env) {
      *env_curr = en->next;
      free(en);
      break;
    }
    env_curr = &en->next;
  }
  pthread_mutex_unlock(&g_closure_list_mutex);

  if (refs_to_delete != NULL) {
    for (size_t i = 0; i < ref_idx; i++) {
      napi_delete_reference(env, refs_to_delete[i]);
    }
    free(refs_to_delete);
  }

  while (deferred_head != NULL) {
    ClosurePayload *next = deferred_head->deferred_next;
    if (deferred_head->fn_ref != NULL) {
      napi_delete_reference(env, deferred_head->fn_ref);
      deferred_head->fn_ref = NULL;
    }
    free(deferred_head);
    deferred_head = next;
  }
}

static void EnsureEnvCleanupRegistered(napi_env env) {
  bool need_register = false;
  pthread_mutex_lock(&g_closure_list_mutex);
  bool found = false;
  for (RegisteredEnvNode *n = g_registered_envs_head; n != NULL; n = n->next) {
    if (n->env == env) {
      found = true;
      break;
    }
  }
  if (!found) {
    RegisteredEnvNode *node = (RegisteredEnvNode *)malloc(sizeof(RegisteredEnvNode));
    if (node != NULL) {
      node->env = env;
      node->next = g_registered_envs_head;
      g_registered_envs_head = node;
      need_register = true;
    }
  }
  pthread_mutex_unlock(&g_closure_list_mutex);

  if (need_register) {
    napi_add_env_cleanup_hook(env, OnEnvCleanupClosures, (void *)env);
  }
}

static void ClosurePayload_Dtor(void *data) {
  ClosurePayload *payload = (ClosurePayload *)data;
  if (payload == NULL) return;

  bool can_delete_now = false;
  bool already_cleaned = false;

  pthread_mutex_lock(&g_closure_list_mutex);
  if (payload->in_active_list) {
    if (payload->prev != NULL) {
      payload->prev->next = payload->next;
    } else {
      g_active_closures_head = payload->next;
    }
    if (payload->next != NULL) {
      payload->next->prev = payload->prev;
    }
    payload->prev = NULL;
    payload->next = NULL;
    payload->in_active_list = false;
  }

  if (!payload->env_alive) {
    already_cleaned = true;
  } else if (pthread_equal(pthread_self(), payload->owner_thread)) {
    can_delete_now = true;
  } else {
    payload->deferred_next = g_deferred_dtor_head;
    g_deferred_dtor_head = payload;
  }
  pthread_mutex_unlock(&g_closure_list_mutex);

  if (already_cleaned) {
    free(payload);
  } else if (can_delete_now) {
    if (payload->fn_ref != NULL) {
      napi_delete_reference(payload->env, payload->fn_ref);
      payload->fn_ref = NULL;
    }
    free(payload);
  }
}

static int Trampoline_InvokeJS(
  mlx_vector_array *res,
  const mlx_vector_array input,
  void *data
) {
  ClosurePayload *payload = (ClosurePayload *)data;
  if (payload == NULL ||
      !payload->env_alive ||
      payload->fn_ref == NULL ||
      !pthread_equal(pthread_self(), payload->owner_thread)) {
    return 1;
  }

  napi_env env = payload->env;
  napi_handle_scope scope = NULL;
  if (napi_open_handle_scope(env, &scope) != napi_ok) {
    return 1;
  }

  int ret_status = 1;
  size_t in_count = mlx_vector_array_size(input);
  napi_value js_inputs = NULL;
  if (napi_create_array_with_length(env, in_count, &js_inputs) != napi_ok) {
    napi_close_handle_scope(env, scope);
    return 1;
  }

  for (size_t i = 0; i < in_count; i++) {
    mlx_array item = mlx_array_new();
    if (mlx_vector_array_get(&item, input, i) != 0 || item.ctx == NULL) {
      if (item.ctx != NULL) mlx_array_free(item);
      napi_close_handle_scope(env, scope);
      return 1;
    }
    napi_value wrapped = WrapMLXArray(env, item);
    if (wrapped == NULL) {
      bool pending = false;
      if (napi_is_exception_pending(env, &pending) == napi_ok && pending) {
        napi_value exc = NULL;
        napi_get_and_clear_last_exception(env, &exc);
        if (!tls_pending_js_exc.active && exc != NULL) {
          napi_create_reference(env, exc, 1, &tls_pending_js_exc.err_ref);
          tls_pending_js_exc.env = env;
          tls_pending_js_exc.active = true;
        }
      }
      napi_close_handle_scope(env, scope);
      return 1;
    }
    napi_set_element(env, js_inputs, (uint32_t)i, wrapped);
  }

  napi_value js_fn = NULL;
  napi_value js_undef = NULL;
  napi_get_reference_value(env, payload->fn_ref, &js_fn);
  napi_get_undefined(env, &js_undef);

  napi_value js_ret = NULL;
  napi_status call_st = napi_call_function(env, js_undef, js_fn, 1, &js_inputs, &js_ret);

  bool has_exc = false;
  if (call_st != napi_ok || (napi_is_exception_pending(env, &has_exc) == napi_ok && has_exc)) {
    napi_value exc = NULL;
    napi_get_and_clear_last_exception(env, &exc);
    if (!tls_pending_js_exc.active && exc != NULL) {
      napi_create_reference(env, exc, 1, &tls_pending_js_exc.err_ref);
      tls_pending_js_exc.env = env;
      tls_pending_js_exc.active = true;
    }
    napi_close_handle_scope(env, scope);
    return 1;
  }

  bool is_arr = false;
  uint32_t out_len = 0;
  if (napi_is_array(env, js_ret, &is_arr) != napi_ok ||
      !is_arr ||
      napi_get_array_length(env, js_ret, &out_len) != napi_ok ||
      out_len == 0) {
    ThrowMLXError(env, "MLX_ERR_INVALID_RETURN", "Transform trace callback must return a non-empty array of tensor handles");
    napi_value exc = NULL;
    napi_get_and_clear_last_exception(env, &exc);
    if (!tls_pending_js_exc.active && exc != NULL) {
      napi_create_reference(env, exc, 1, &tls_pending_js_exc.err_ref);
      tls_pending_js_exc.env = env;
      tls_pending_js_exc.active = true;
    }
    napi_close_handle_scope(env, scope);
    return 1;
  }

  // mlx-c's closure wrapper initializes `auto res = mlx_vector_array_new_();`
  // with `res->ctx == NULL`, and frees `res` after Trampoline_InvokeJS returns.
  if (res->ctx == NULL) {
    *res = mlx_vector_array_new();
    if (res->ctx == NULL) {
      for (uint32_t i = 0; i < out_len; i++) {
        napi_value elem = NULL;
        ArrayResource *ares = NULL;
        if (napi_get_element(env, js_ret, i, &elem) == napi_ok &&
            napi_get_value_external(env, elem, (void **)&ares) == napi_ok &&
            ares != NULL && ares->magic == ARRAY_RESOURCE_MAGIC && ares->alive) {
          DestroyArrayResource(env, ares);
        }
      }
      ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Failed to allocate MLX closure output vector");
      napi_value exc = NULL;
      napi_get_and_clear_last_exception(env, &exc);
      if (!tls_pending_js_exc.active && exc != NULL) {
        napi_create_reference(env, exc, 1, &tls_pending_js_exc.err_ref);
        tls_pending_js_exc.env = env;
        tls_pending_js_exc.active = true;
      }
      napi_close_handle_scope(env, scope);
      return 1;
    }
  }

  // Extract each cloned ArrayResource returned by the JS trace wrapper,
  // copy its C++ mlx::core::array into *res, and immediately destroy the temporary external!
  bool extract_ok = true;
  for (uint32_t i = 0; i < out_len; i++) {
    napi_value elem = NULL;
    napi_valuetype elem_type;
    ArrayResource *ares = NULL;
    if (napi_get_element(env, js_ret, i, &elem) != napi_ok ||
        napi_typeof(env, elem, &elem_type) != napi_ok ||
        elem_type != napi_external ||
        napi_get_value_external(env, elem, (void **)&ares) != napi_ok ||
        ares == NULL ||
        ares->magic != ARRAY_RESOURCE_MAGIC ||
        !ares->alive ||
        ares->arr.ctx == NULL) {
      extract_ok = false;
    } else if (extract_ok) {
      if (mlx_vector_array_append_value(*res, ares->arr) != 0) {
        extract_ok = false;
      }
    }
    if (ares != NULL && ares->magic == ARRAY_RESOURCE_MAGIC && ares->alive) {
      DestroyArrayResource(env, ares);
    }
  }

  if (!extract_ok) {
    ThrowMLXError(env, "MLX_ERR_INVALID_RESOURCE", "Transform trace callback returned an invalid or disposed MLXArray handle");
    napi_value exc = NULL;
    napi_get_and_clear_last_exception(env, &exc);
    if (!tls_pending_js_exc.active && exc != NULL) {
      napi_create_reference(env, exc, 1, &tls_pending_js_exc.err_ref);
      tls_pending_js_exc.env = env;
      tls_pending_js_exc.active = true;
    }
    napi_close_handle_scope(env, scope);
    return 1;
  }

  ret_status = 0;
  napi_close_handle_scope(env, scope);
  return ret_status;
}

static bool CreateMLXClosureFromJS(napi_env env, napi_value js_fn, mlx_closure *out_cls) {
  *out_cls = (mlx_closure){ NULL };

  napi_valuetype fn_type;
  if (napi_typeof(env, js_fn, &fn_type) != napi_ok || fn_type != napi_function) {
    ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Expected a JavaScript function for MLX transform closure");
    return false;
  }

  EnsureEnvCleanupRegistered(env);
  DrainDeferredClosurePayloads(env);

  ClosurePayload *payload = (ClosurePayload *)calloc(1, sizeof(ClosurePayload));
  if (payload == NULL) {
    ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Out of memory allocating ClosurePayload");
    return false;
  }

  payload->env = env;
  payload->owner_thread = pthread_self();
  payload->env_alive = true;
  payload->in_active_list = true;

  if (napi_create_reference(env, js_fn, 1, &payload->fn_ref) != napi_ok) {
    free(payload);
    ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Failed to create N-API function reference for MLX closure");
    return false;
  }

  pthread_mutex_lock(&g_closure_list_mutex);
  payload->prev = NULL;
  payload->next = g_active_closures_head;
  if (g_active_closures_head != NULL) {
    g_active_closures_head->prev = payload;
  }
  g_active_closures_head = payload;
  pthread_mutex_unlock(&g_closure_list_mutex);

  mlx_closure cls = mlx_closure_new_func_payload(Trampoline_InvokeJS, payload, ClosurePayload_Dtor);
  if (cls.ctx == NULL || tls_has_error) {
    // Note: if mlx_closure_new_func_payload failed after constructing shared_ptr, dtor already ran;
    // check whether payload is still in active list before cleaning up.
    bool still_listed = false;
    pthread_mutex_lock(&g_closure_list_mutex);
    for (ClosurePayload *p = g_active_closures_head; p != NULL; p = p->next) {
      if (p == payload) {
        still_listed = true;
        break;
      }
    }
    pthread_mutex_unlock(&g_closure_list_mutex);
    if (still_listed) {
      ClosurePayload_Dtor(payload);
    }
    CheckMLXStatus(env, 1, "MLX_ERR_EVAL_FAILED");
    return false;
  }

  *out_cls = cls;
  return true;
}

// ============================================================================
// CLOSURE & VALUE-AND-GRAD RESOURCE DESTRUCTORS
// ============================================================================

static bool DestroyClosureResource(ClosureResource *res) {
  if (res != NULL && res->magic == CLOSURE_RESOURCE_MAGIC && res->alive) {
    if (res->cls.ctx != NULL) {
      mlx_closure_free(res->cls);
      res->cls.ctx = NULL;
    }
    res->alive = false;
    return true;
  }
  return false;
}

static void GC_FinalizeClosureResource(napi_env env, void *finalize_data, void *finalize_hint) {
  (void)finalize_hint;
  ClosureResource *res = (ClosureResource *)finalize_data;
  DestroyClosureResource(res);
  free(res);
  DrainDeferredClosurePayloads(env);
}

static bool ExtractClosureResource(napi_env env, napi_value val, ClosureResource **out_res) {
  napi_valuetype type;
  if (napi_typeof(env, val, &type) != napi_ok || type != napi_external) {
    ThrowMLXError(env, "MLX_ERR_INVALID_RESOURCE", "Expected a native ClosureResource handle");
    return false;
  }
  ClosureResource *res = NULL;
  if (napi_get_value_external(env, val, (void **)&res) != napi_ok ||
      res == NULL ||
      res->magic != CLOSURE_RESOURCE_MAGIC) {
    ThrowMLXError(env, "MLX_ERR_INVALID_RESOURCE", "Invalid native ClosureResource handle");
    return false;
  }
  if (!res->alive || res->cls.ctx == NULL) {
    ThrowMLXError(env, "MLX_ERR_DISPOSED", "Cannot invoke a disposed MLX transform closure");
    return false;
  }
  *out_res = res;
  return true;
}

static bool DestroyValueAndGradResource(ValueAndGradResource *res) {
  if (res != NULL && res->magic == VALUE_AND_GRAD_RESOURCE_MAGIC && res->alive) {
    if (res->vag.ctx != NULL) {
      mlx_closure_value_and_grad_free(res->vag);
      res->vag.ctx = NULL;
    }
    res->alive = false;
    return true;
  }
  return false;
}

static void GC_FinalizeValueAndGradResource(napi_env env, void *finalize_data, void *finalize_hint) {
  (void)finalize_hint;
  ValueAndGradResource *res = (ValueAndGradResource *)finalize_data;
  DestroyValueAndGradResource(res);
  free(res);
  DrainDeferredClosurePayloads(env);
}

static bool ExtractValueAndGradResource(napi_env env, napi_value val, ValueAndGradResource **out_res) {
  napi_valuetype type;
  if (napi_typeof(env, val, &type) != napi_ok || type != napi_external) {
    ThrowMLXError(env, "MLX_ERR_INVALID_RESOURCE", "Expected a native ValueAndGradResource handle");
    return false;
  }
  ValueAndGradResource *res = NULL;
  if (napi_get_value_external(env, val, (void **)&res) != napi_ok ||
      res == NULL ||
      res->magic != VALUE_AND_GRAD_RESOURCE_MAGIC) {
    ThrowMLXError(env, "MLX_ERR_INVALID_RESOURCE", "Invalid native ValueAndGradResource handle");
    return false;
  }
  if (!res->alive || res->vag.ctx == NULL) {
    ThrowMLXError(env, "MLX_ERR_DISPOSED", "Cannot invoke a disposed valueAndGrad/grad function");
    return false;
  }
  *out_res = res;
  return true;
}

// ============================================================================
// EXPORTS: stopGradient, cloneArrayRef, vjp, jvp, valueAndGrad, checkpoint
// ============================================================================

static napi_value Export_StopGradient(napi_env env, napi_callback_info info) {
  napi_value args[1];
  if (!GetArgs(env, info, 1, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;

  mlx_array a;
  if (!ExtractMLXArray(env, args[0], &a)) return NULL;

  mlx_array out = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_stop_gradient(&out, a, g_gpu_stream);
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, "MLX_ERR_EVAL_FAILED")) {
    if (out.ctx != NULL) mlx_array_free(out);
    return NULL;
  }
  return WrapMLXArray(env, out);
}

static napi_value Export_CloneArrayRef(napi_env env, napi_callback_info info) {
  napi_value args[1];
  if (!GetArgs(env, info, 1, args)) return NULL;

  mlx_array src;
  if (!ExtractMLXArray(env, args[0], &src)) return NULL;

  mlx_array cloned = mlx_array_new();
  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_array_set(&cloned, src);
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, "MLX_ERR_EVAL_FAILED")) {
    if (cloned.ctx != NULL) mlx_array_free(cloned);
    return NULL;
  }
  return WrapMLXArray(env, cloned);
}

static napi_value RunJacobianProduct(napi_env env, napi_callback_info info, bool is_jvp) {
  const char *vec_key = is_jvp ? "jvps" : "vjps";
  const char *op_name = is_jvp ? "jvp" : "vjp";

  napi_value args[3];
  if (!GetArgs(env, info, 3, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;
  DrainDeferredClosurePayloads(env);

  mlx_closure cls = { NULL };
  if (!CreateMLXClosureFromJS(env, args[0], &cls)) return NULL;

  mlx_vector_array primals_vec = { NULL };
  uint32_t primals_len = 0;
  if (!ExtractVectorArrayFromJS(env, args[1], &primals_vec, &primals_len)) {
    mlx_closure_free(cls);
    return NULL;
  }
  if (primals_len == 0) {
    if (primals_vec.ctx != NULL) mlx_vector_array_free(primals_vec);
    mlx_closure_free(cls);
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Autograd transform requires at least one primal tensor");
  }

  mlx_vector_array vecs = { NULL };
  uint32_t vecs_len = 0;
  if (!ExtractVectorArrayFromJS(env, args[2], &vecs, &vecs_len)) {
    mlx_vector_array_free(primals_vec);
    mlx_closure_free(cls);
    return NULL;
  }
  if (vecs_len == 0) {
    if (vecs.ctx != NULL) mlx_vector_array_free(vecs);
    mlx_vector_array_free(primals_vec);
    mlx_closure_free(cls);
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "Autograd transform requires at least one tangent/cotangent tensor");
  }

  mlx_vector_array res_outs = mlx_vector_array_new();
  mlx_vector_array res_grads = mlx_vector_array_new();

  ClearPendingJSException(env);
  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = is_jvp
    ? mlx_jvp(&res_outs, &res_grads, cls, primals_vec, vecs)
    : mlx_vjp(&res_outs, &res_grads, cls, primals_vec, vecs);
  pthread_mutex_unlock(&g_eval_mutex);

  mlx_vector_array_free(primals_vec);
  mlx_vector_array_free(vecs);
  mlx_closure_free(cls);
  DrainDeferredClosurePayloads(env);

  if (RethrowPendingJSException(env)) {
    if (res_outs.ctx != NULL) mlx_vector_array_free(res_outs);
    if (res_grads.ctx != NULL) mlx_vector_array_free(res_grads);
    return NULL;
  }

  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    if (res_outs.ctx != NULL) mlx_vector_array_free(res_outs);
    if (res_grads.ctx != NULL) mlx_vector_array_free(res_grads);
    return NULL;
  }

  napi_value js_outs = WrapVectorArrayToJS(env, res_outs);
  if (js_outs == NULL) {
    if (res_grads.ctx != NULL) mlx_vector_array_free(res_grads);
    return NULL;
  }
  napi_value js_grads = WrapVectorArrayToJS(env, res_grads);
  if (js_grads == NULL) {
    return NULL;
  }

  napi_value out_obj;
  if (napi_create_object(env, &out_obj) != napi_ok ||
      napi_set_named_property(env, out_obj, "outputs", js_outs) != napi_ok ||
      napi_set_named_property(env, out_obj, vec_key, js_grads) != napi_ok) {
    char msg[64];
    snprintf(msg, sizeof(msg), "Failed to construct %s result object", op_name);
    return ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", msg);
  }
  return out_obj;
}

static napi_value Export_Vjp(napi_env env, napi_callback_info info) {
  return RunJacobianProduct(env, info, false);
}

static napi_value Export_Jvp(napi_env env, napi_callback_info info) {
  return RunJacobianProduct(env, info, true);
}

static napi_value Export_ValueAndGradNew(napi_env env, napi_callback_info info) {
  napi_value args[2];
  if (!GetArgs(env, info, 2, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;
  DrainDeferredClosurePayloads(env);

  const int *argnums = NULL;
  size_t argnums_len = 0;
  if (!ExtractRawInt32Array(env, args[1], &argnums, &argnums_len)) return NULL;
  if (argnums_len == 0) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "valueAndGrad argnums must contain at least one argument index");
  }

  mlx_closure fn_cls = { NULL };
  if (!CreateMLXClosureFromJS(env, args[0], &fn_cls)) return NULL;

  mlx_closure_value_and_grad vag = mlx_closure_value_and_grad_new();
  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_value_and_grad(&vag, fn_cls, argnums, argnums_len);
  pthread_mutex_unlock(&g_eval_mutex);

  mlx_closure_free(fn_cls);

  if (!CheckMLXStatus(env, status, "MLX_ERR_INVALID_ARG") || vag.ctx == NULL) {
    if (vag.ctx != NULL) mlx_closure_value_and_grad_free(vag);
    return NULL;
  }

  ValueAndGradResource *res = (ValueAndGradResource *)malloc(sizeof(ValueAndGradResource));
  if (res == NULL) {
    mlx_closure_value_and_grad_free(vag);
    return ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Out of memory allocating ValueAndGradResource");
  }

  res->magic = VALUE_AND_GRAD_RESOURCE_MAGIC;
  res->vag = vag;
  res->alive = true;

  napi_value ext = NULL;
  if (napi_create_external(env, res, GC_FinalizeValueAndGradResource, NULL, &ext) != napi_ok) {
    DestroyValueAndGradResource(res);
    free(res);
    return ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Failed to wrap ValueAndGradResource external");
  }
  return ext;
}

static napi_value Export_ValueAndGradApply(napi_env env, napi_callback_info info) {
  napi_value args[2];
  if (!GetArgs(env, info, 2, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;
  DrainDeferredClosurePayloads(env);

  ValueAndGradResource *vres = NULL;
  if (!ExtractValueAndGradResource(env, args[0], &vres)) return NULL;

  mlx_vector_array inputs_vec = { NULL };
  uint32_t inputs_len = 0;
  if (!ExtractVectorArrayFromJS(env, args[1], &inputs_vec, &inputs_len)) return NULL;
  if (inputs_len == 0) {
    if (inputs_vec.ctx != NULL) mlx_vector_array_free(inputs_vec);
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "valueAndGrad requires at least one input tensor");
  }

  // TOCTOU defense: re-verify ValueAndGradResource remained alive across JS array element getters!
  if (vres->magic != VALUE_AND_GRAD_RESOURCE_MAGIC || !vres->alive || vres->vag.ctx == NULL) {
    mlx_vector_array_free(inputs_vec);
    return ThrowMLXError(env, "MLX_ERR_DISPOSED", "Cannot invoke a disposed valueAndGrad/grad function");
  }

  mlx_vector_array res_vals = mlx_vector_array_new();
  mlx_vector_array res_grads = mlx_vector_array_new();

  ClearPendingJSException(env);
  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_closure_value_and_grad_apply(&res_vals, &res_grads, vres->vag, inputs_vec);
  pthread_mutex_unlock(&g_eval_mutex);

  mlx_vector_array_free(inputs_vec);
  DrainDeferredClosurePayloads(env);

  if (RethrowPendingJSException(env)) {
    if (res_vals.ctx != NULL) mlx_vector_array_free(res_vals);
    if (res_grads.ctx != NULL) mlx_vector_array_free(res_grads);
    return NULL;
  }

  if (!CheckMLXStatus(env, status, "MLX_ERR_SHAPE_MISMATCH")) {
    if (res_vals.ctx != NULL) mlx_vector_array_free(res_vals);
    if (res_grads.ctx != NULL) mlx_vector_array_free(res_grads);
    return NULL;
  }

  napi_value js_vals = WrapVectorArrayToJS(env, res_vals);
  if (js_vals == NULL) {
    if (res_grads.ctx != NULL) mlx_vector_array_free(res_grads);
    return NULL;
  }
  napi_value js_grads = WrapVectorArrayToJS(env, res_grads);
  if (js_grads == NULL) {
    return NULL;
  }

  napi_value out_obj;
  if (napi_create_object(env, &out_obj) != napi_ok ||
      napi_set_named_property(env, out_obj, "values", js_vals) != napi_ok ||
      napi_set_named_property(env, out_obj, "grads", js_grads) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Failed to construct valueAndGrad result object");
  }
  return out_obj;
}

static napi_value Export_FreeValueAndGrad(napi_env env, napi_callback_info info) {
  napi_value args[1];
  if (!GetArgs(env, info, 1, args)) return NULL;

  napi_valuetype type;
  if (napi_typeof(env, args[0], &type) != napi_ok || type != napi_external) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_RESOURCE", "Expected a native ValueAndGradResource handle");
  }
  ValueAndGradResource *res = NULL;
  if (napi_get_value_external(env, args[0], (void **)&res) != napi_ok ||
      res == NULL ||
      res->magic != VALUE_AND_GRAD_RESOURCE_MAGIC) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_RESOURCE", "Invalid native ValueAndGradResource handle");
  }

  bool freed = DestroyValueAndGradResource(res);
  DrainDeferredClosurePayloads(env);

  napi_value out;
  napi_get_boolean(env, freed, &out);
  return out;
}

static napi_value Export_CheckpointNew(napi_env env, napi_callback_info info) {
  napi_value args[1];
  if (!GetArgs(env, info, 1, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;
  DrainDeferredClosurePayloads(env);

  mlx_closure fn_cls = { NULL };
  if (!CreateMLXClosureFromJS(env, args[0], &fn_cls)) return NULL;

  mlx_closure ckpt_cls = mlx_closure_new();
  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_checkpoint(&ckpt_cls, fn_cls);
  pthread_mutex_unlock(&g_eval_mutex);

  mlx_closure_free(fn_cls);

  if (!CheckMLXStatus(env, status, "MLX_ERR_INVALID_ARG") || ckpt_cls.ctx == NULL) {
    if (ckpt_cls.ctx != NULL) mlx_closure_free(ckpt_cls);
    return NULL;
  }

  ClosureResource *res = (ClosureResource *)malloc(sizeof(ClosureResource));
  if (res == NULL) {
    mlx_closure_free(ckpt_cls);
    return ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Out of memory allocating ClosureResource");
  }

  res->magic = CLOSURE_RESOURCE_MAGIC;
  res->cls = ckpt_cls;
  res->alive = true;

  napi_value ext = NULL;
  if (napi_create_external(env, res, GC_FinalizeClosureResource, NULL, &ext) != napi_ok) {
    DestroyClosureResource(res);
    free(res);
    return ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Failed to wrap ClosureResource external");
  }
  return ext;
}

static napi_value Export_ClosureApply(napi_env env, napi_callback_info info) {
  napi_value args[2];
  if (!GetArgs(env, info, 2, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;
  DrainDeferredClosurePayloads(env);

  ClosureResource *cres = NULL;
  if (!ExtractClosureResource(env, args[0], &cres)) return NULL;

  mlx_vector_array inputs_vec = { NULL };
  uint32_t inputs_len = 0;
  if (!ExtractVectorArrayFromJS(env, args[1], &inputs_vec, &inputs_len)) return NULL;
  if (inputs_len == 0 && inputs_vec.ctx == NULL) {
    inputs_vec = mlx_vector_array_new();
    if (inputs_vec.ctx == NULL) {
      return ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Failed to allocate empty closure input vector");
    }
  }

  // TOCTOU defense: re-verify ClosureResource remained alive across JS array element getters!
  if (cres->magic != CLOSURE_RESOURCE_MAGIC || !cres->alive || cres->cls.ctx == NULL) {
    mlx_vector_array_free(inputs_vec);
    return ThrowMLXError(env, "MLX_ERR_DISPOSED", "Cannot invoke a disposed MLX transform closure");
  }

  mlx_vector_array res_outs = mlx_vector_array_new();

  ClearPendingJSException(env);
  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_closure_apply(&res_outs, cres->cls, inputs_vec);
  pthread_mutex_unlock(&g_eval_mutex);

  mlx_vector_array_free(inputs_vec);
  DrainDeferredClosurePayloads(env);

  if (RethrowPendingJSException(env)) {
    if (res_outs.ctx != NULL) mlx_vector_array_free(res_outs);
    return NULL;
  }

  if (!CheckMLXStatus(env, status, "MLX_ERR_EVAL_FAILED")) {
    if (res_outs.ctx != NULL) mlx_vector_array_free(res_outs);
    return NULL;
  }

  return WrapVectorArrayToJS(env, res_outs);
}

static napi_value Export_FreeClosure(napi_env env, napi_callback_info info) {
  napi_value args[1];
  if (!GetArgs(env, info, 1, args)) return NULL;

  napi_valuetype type;
  if (napi_typeof(env, args[0], &type) != napi_ok || type != napi_external) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_RESOURCE", "Expected a native ClosureResource handle");
  }
  ClosureResource *res = NULL;
  if (napi_get_value_external(env, args[0], (void **)&res) != napi_ok ||
      res == NULL ||
      res->magic != CLOSURE_RESOURCE_MAGIC) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_RESOURCE", "Invalid native ClosureResource handle");
  }

  bool freed = DestroyClosureResource(res);
  DrainDeferredClosurePayloads(env);

  napi_value out;
  napi_get_boolean(env, freed, &out);
  return out;
}

// ============================================================================
// v0.4-m2: GRAPH COMPILATION (compile, enableCompile, disableCompile, setCompileMode)
// ============================================================================

static napi_value Export_CompileNew(napi_env env, napi_callback_info info) {
  napi_value args[2];
  if (!GetArgs(env, info, 2, args)) return NULL;
  if (!EnsureMetalReady(env)) return NULL;
  DrainDeferredClosurePayloads(env);

  bool shapeless = false;
  napi_valuetype bool_type;
  if (napi_typeof(env, args[1], &bool_type) != napi_ok ||
      bool_type != napi_boolean ||
      napi_get_value_bool(env, args[1], &shapeless) != napi_ok) {
    return ThrowMLXError(env, "MLX_ERR_INVALID_ARG", "compileNew expects a boolean shapeless flag");
  }

  mlx_closure fn_cls = { NULL };
  if (!CreateMLXClosureFromJS(env, args[0], &fn_cls)) return NULL;

  mlx_closure compiled_cls = mlx_closure_new();
  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_compile(&compiled_cls, fn_cls, shapeless);
  pthread_mutex_unlock(&g_eval_mutex);

  mlx_closure_free(fn_cls);

  if (!CheckMLXStatus(env, status, "MLX_ERR_INVALID_ARG") || compiled_cls.ctx == NULL) {
    if (compiled_cls.ctx != NULL) mlx_closure_free(compiled_cls);
    return NULL;
  }

  ClosureResource *res = (ClosureResource *)malloc(sizeof(ClosureResource));
  if (res == NULL) {
    mlx_closure_free(compiled_cls);
    return ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Out of memory allocating ClosureResource for compile");
  }

  res->magic = CLOSURE_RESOURCE_MAGIC;
  res->cls = compiled_cls;
  res->alive = true;

  napi_value ext = NULL;
  if (napi_create_external(env, res, GC_FinalizeClosureResource, NULL, &ext) != napi_ok) {
    DestroyClosureResource(res);
    free(res);
    return ThrowMLXError(env, "MLX_ERR_EVAL_FAILED", "Failed to wrap compiled ClosureResource external");
  }
  return ext;
}

static napi_value Export_EnableCompile(napi_env env, napi_callback_info info) {
  (void)info;
  EnsureEvalMutexReady();

  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_enable_compile();
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, "MLX_ERR_EVAL_FAILED")) return NULL;

  napi_value undef;
  napi_get_undefined(env, &undef);
  return undef;
}

static napi_value Export_DisableCompile(napi_env env, napi_callback_info info) {
  (void)info;
  EnsureEvalMutexReady();

  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_disable_compile();
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, "MLX_ERR_EVAL_FAILED")) return NULL;

  napi_value undef;
  napi_get_undefined(env, &undef);
  return undef;
}

static napi_value Export_SetCompileMode(napi_env env, napi_callback_info info) {
  napi_value args[1];
  if (!GetArgs(env, info, 1, args)) return NULL;
  EnsureEvalMutexReady();

  napi_valuetype arg_type;
  double num_val = 0.0;
  int32_t mode_code = -1;
  if (napi_typeof(env, args[0], &arg_type) != napi_ok ||
      arg_type != napi_number ||
      napi_get_value_double(env, args[0], &num_val) != napi_ok ||
      !isfinite(num_val) ||
      floor(num_val) != num_val ||
      napi_get_value_int32(env, args[0], &mode_code) != napi_ok ||
      mode_code < (int32_t)MLX_COMPILE_MODE_DISABLED ||
      mode_code > (int32_t)MLX_COMPILE_MODE_ENABLED) {
    return ThrowMLXError(
      env,
      "MLX_ERR_INVALID_ARG",
      "setCompileMode expects an integer mode code in [0..3]"
    );
  }

  pthread_mutex_lock(&g_eval_mutex);
  ResetMLXError();
  int status = mlx_set_compile_mode((mlx_compile_mode)mode_code);
  pthread_mutex_unlock(&g_eval_mutex);

  if (!CheckMLXStatus(env, status, "MLX_ERR_EVAL_FAILED")) return NULL;

  napi_value undef;
  napi_get_undefined(env, &undef);
  return undef;
}

napi_status RegisterTransformsExports(napi_env env, napi_value exports) {
  napi_property_descriptor desc[] = {
    MLX_METHOD("stopGradient", Export_StopGradient),
    MLX_METHOD("cloneArrayRef", Export_CloneArrayRef),
    MLX_METHOD("vjp", Export_Vjp),
    MLX_METHOD("jvp", Export_Jvp),
    MLX_METHOD("valueAndGradNew", Export_ValueAndGradNew),
    MLX_METHOD("valueAndGradApply", Export_ValueAndGradApply),
    MLX_METHOD("freeValueAndGrad", Export_FreeValueAndGrad),
    MLX_METHOD("checkpointNew", Export_CheckpointNew),
    MLX_METHOD("closureApply", Export_ClosureApply),
    MLX_METHOD("freeClosure", Export_FreeClosure),
    MLX_METHOD("compileNew", Export_CompileNew),
    MLX_METHOD("enableCompile", Export_EnableCompile),
    MLX_METHOD("disableCompile", Export_DisableCompile),
    MLX_METHOD("setCompileMode", Export_SetCompileMode)
  };
  return napi_define_properties(env, exports, sizeof(desc) / sizeof(desc[0]), desc);
}

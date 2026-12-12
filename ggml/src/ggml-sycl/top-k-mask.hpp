#pragma once

#include "common.hpp"

void ggml_sycl_op_top_k_mask(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

// internal op "ggml_internal_top_k_rows", see ggml_compute_forward_top_k_rows in ggml-cpu/ops.cpp
void ggml_sycl_op_top_k_rows(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

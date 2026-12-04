#pragma once

#include "core/build_features.h"
#include "runtime/engine/instance.h"
#include "runtime/engine/context_cache/context_cost.h"
#include "models/qwen3_5/runtime_types.h"
#if NINFER_MODEL_QWEN4_EXP
#    include "models/qwen4_exp/runtime_types.h"
#endif
#if NINFER_MODEL_GLM5NEXT
#    include "models/glm5next/runtime_types.h"
#endif
#if NINFER_MODEL_INKLING2
#    include "models/inkling2/runtime_types.h"
#endif

#include <variant>

namespace ninfer::runtime {

[[nodiscard]] SessionEpoch next_session_epoch() noexcept;

[[nodiscard]] EngineOptions normalize_engine_options(EngineOptions options);

// Finite architecture dispatch ends at Engine startup; inner execution remains statically typed.
// The alternatives are the architectures compiled into this build (NINFER_MODELS).
using ActiveModel = std::variant<std::unique_ptr<InferenceInstance<models::qwen3_5::RuntimeTypes>>
#if NINFER_MODEL_QWEN4_EXP
                                 ,
                                 std::unique_ptr<InferenceInstance<models::qwen4_exp::RuntimeTypes>>
#endif
#if NINFER_MODEL_GLM5NEXT
                                 ,
                                 std::unique_ptr<InferenceInstance<models::glm5next::RuntimeTypes>>
#endif
#if NINFER_MODEL_INKLING2
                                 ,
                                 std::unique_ptr<InferenceInstance<models::inkling2::RuntimeTypes>>
#endif
                                 >;

struct ConstructedModel {
    ActiveModel instance;
    LoadSummary load;
    ContextMachineCostModel context_cost;
};

[[nodiscard]] ConstructedModel construct_model(EngineOptions&);

} // namespace ninfer::runtime

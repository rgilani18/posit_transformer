#include "gpt_model.h"
#include "loss.h"
#include "numeric_types.h"
#include "optimizer.h"

#include <iostream>
#include <vector>

namespace {

bool all_finite(const std::vector<Posit16_Type>& values) {
    for (const Posit16_Type& value : values) {
        if (!numeric_utils::is_finite(value)) {
            return false;
        }
    }
    return true;
}

} // namespace

int main() {
    const Posit16_Type one(1.0);
    const Posit16_Type small(0.0001);
    const Posit16_Type lhs[] = {one, one, one};
    const Posit16_Type rhs[] = {one, small, -one};

    const Posit16_Type rounded =
        sum_of_products<Posit16_Type, false>(lhs, 1, rhs, 1, 3);
    const Posit16_Type quire =
        sum_of_products<Posit16_Type, true>(lhs, 1, rhs, 1, 3);
    if (rounded != Posit16_Type(0) || quire != small) {
        std::cerr << "Quire dot-product cancellation check failed.\n";
        return 1;
    }

    GPTModel<Posit16_Type, true> model(
        16, 4, 1, 2, 4, 8, 42, 0.02, 1e-5, true, true, 0.0
    );
    const std::vector<std::size_t> tokens = {1, 2, 3};
    const std::vector<std::size_t> targets = {2, 3, 4};
    GPTCache<Posit16_Type> cache;
    const Tensor<Posit16_Type> logits =
        model.forward_with_cache(tokens, cache, true);
    const CrossEntropyResult<Posit16_Type> loss =
        cross_entropy_loss(logits, targets, true);
    if (!numeric_utils::is_finite(loss.loss)) {
        std::cerr << "Quire model produced a non-finite loss.\n";
        return 1;
    }

    GPTGrads<Posit16_Type> grads = model.create_grads();
    model.backward(cache, loss.d_logits, grads);
    bool gradients_finite = true;
    model.for_each_param_group(
        grads,
        [&gradients_finite](
            std::vector<Posit16_Type>&,
            std::vector<Posit16_Type>& gradient,
            bool
        ) {
            gradients_finite =
                gradients_finite && all_finite(gradient);
        }
    );
    if (!gradients_finite) {
        std::cerr << "Quire model produced non-finite gradients.\n";
        return 1;
    }

    AdamW<Posit16_Type> optimizer;
    optimizer.init_state(model, grads);
    const OptimizerStepStats stats = optimizer.step(model, grads);
    if (stats.non_finite_grads != 0 || stats.non_finite_params != 0) {
        std::cerr << "Quire model optimizer smoke test failed.\n";
        return 1;
    }

    std::cout << "Posit16 quire dot-product and model smoke tests passed.\n";
    return 0;
}

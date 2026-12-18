#include "fast_math.h"
#include "gpt_model.h"
#include "linear.h"
#include "loss.h"
#include "numeric_types.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {

bool posit_same_bits(const Posit16_Type& lhs, const Posit16_Type& rhs) {
    return (lhs.bits().to_ull() & 0xFFFFu) == (rhs.bits().to_ull() & 0xFFFFu);
}

bool check_posit16_lut_exactness() {
    for (std::uint32_t bits = 0; bits < 65536u; ++bits) {
        Posit16_Type x;
        x.setbits(static_cast<std::uint64_t>(bits));

        using std::exp;
        using std::log;
        using std::sqrt;
        using std::tanh;

        if (!posit_same_bits(fast_math::exp(x), exp(x))) {
            std::cerr << "Posit16 exp LUT mismatch at bits=" << bits << "\n";
            return false;
        }
        if (!posit_same_bits(fast_math::log(x), log(x))) {
            std::cerr << "Posit16 log LUT mismatch at bits=" << bits << "\n";
            return false;
        }
        if (!posit_same_bits(fast_math::tanh(x), tanh(x))) {
            std::cerr << "Posit16 tanh LUT mismatch at bits=" << bits << "\n";
            return false;
        }
        if (!posit_same_bits(fast_math::sqrt(x), sqrt(x))) {
            std::cerr << "Posit16 sqrt LUT mismatch at bits=" << bits << "\n";
            return false;
        }
    }
    return true;
}

template <typename T>
bool check_linear_backward_exactness(const std::string& label) {
    constexpr std::size_t seq_len = 5;
    constexpr std::size_t in_features = 19;
    constexpr std::size_t out_features = 23;

    Linear<T> linear(in_features, out_features, 77, 0.05);
    Tensor<T> input({seq_len, in_features});
    Tensor<T> d_output({seq_len, out_features});
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = T(static_cast<int>(i % 11) - 5) / T(8);
    }
    for (std::size_t i = 0; i < d_output.size(); ++i) {
        d_output[i] = T(static_cast<int>(i % 13) - 6) / T(16);
    }

    // Seed non-zero existing gradients to validate accumulate=true addition order.
    Tensor<T> d_weights({in_features, out_features});
    std::vector<T> d_bias(out_features);
    for (std::size_t i = 0; i < d_weights.size(); ++i) {
        d_weights[i] = T(static_cast<int>(i % 7) - 3) / T(32);
    }
    for (std::size_t j = 0; j < out_features; ++j) {
        d_bias[j] = T(static_cast<int>(j % 5) - 2) / T(16);
    }

    Tensor<T> expected_d_weights = d_weights;
    std::vector<T> expected_d_bias = d_bias;
    for (std::size_t i = 0; i < seq_len; ++i) {
        for (std::size_t j = 0; j < out_features; ++j) {
            expected_d_bias[j] += d_output[i * out_features + j];
        }
    }
    for (std::size_t k = 0; k < in_features; ++k) {
        for (std::size_t j = 0; j < out_features; ++j) {
            T acc = T(0);
            for (std::size_t i = 0; i < seq_len; ++i) {
                acc += input[i * in_features + k] * d_output[i * out_features + j];
            }
            expected_d_weights[k * out_features + j] += acc;
        }
    }
    Tensor<T> expected_d_input({seq_len, in_features}, T(0));
    for (std::size_t i = 0; i < seq_len; ++i) {
        for (std::size_t k = 0; k < in_features; ++k) {
            T acc = T(0);
            for (std::size_t j = 0; j < out_features; ++j) {
                acc += d_output[i * out_features + j] *
                       linear.weights()[k * out_features + j];
            }
            expected_d_input[i * in_features + k] = acc;
        }
    }

    const Tensor<T> d_input =
        linear.backward(input, d_output, d_weights, d_bias, true);

    for (std::size_t i = 0; i < d_input.size(); ++i) {
        if (d_input[i] != expected_d_input[i]) {
            std::cerr << label << " Linear backward d_input mismatch at " << i << "\n";
            return false;
        }
    }
    for (std::size_t i = 0; i < d_weights.size(); ++i) {
        if (d_weights[i] != expected_d_weights[i]) {
            std::cerr << label << " Linear backward d_weights mismatch at " << i << "\n";
            return false;
        }
    }
    for (std::size_t j = 0; j < out_features; ++j) {
        if (d_bias[j] != expected_d_bias[j]) {
            std::cerr << label << " Linear backward d_bias mismatch at " << j << "\n";
            return false;
        }
    }
    return true;
}

template <typename T>
bool check_tied_output_exactness(const std::string& label) {
    constexpr std::size_t vocab_size = 19;
    constexpr std::size_t max_seq_len = 6;
    constexpr std::size_t n_layers = 1;
    constexpr std::size_t n_heads = 2;
    constexpr std::size_t d_model = 14;
    constexpr std::size_t d_ff = 28;

    GPTModel<T> model(
        vocab_size, max_seq_len, n_layers, n_heads, d_model, d_ff,
        42, 0.02, 1e-5, true, true, 0.0
    );

    const std::vector<std::size_t> tokens = {1, 5, 11, 3, 17};
    const std::vector<std::size_t> targets = {5, 11, 3, 17, 2};
    GPTCache<T> cache;
    const Tensor<T> logits = model.forward_with_cache(tokens, cache, false);

    // Reference un-tiled tied output logits
    const Tensor<T>& tok_w = model.embeddings().token_embedding().weights();
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        for (std::size_t v = 0; v < vocab_size; ++v) {
            T expected = T(0);
            for (std::size_t d = 0; d < d_model; ++d) {
                expected = expected +
                    cache.pre_logits_hidden[t * d_model + d] * tok_w[v * d_model + d];
            }
            if (logits[t * vocab_size + v] != expected) {
                std::cerr << label << " Tied output forward mismatch at ("
                          << t << ", " << v << ")\n";
                return false;
            }
        }
    }

    const CrossEntropyResult<T> ce = cross_entropy_loss(logits, targets, true);
    GPTGrads<T> grads = model.create_grads();
    // Seed non-zero grads to verify accumulate=true order on d_token_weights
    for (std::size_t i = 0; i < grads.embeddings.d_token_weights.size(); ++i) {
        grads.embeddings.d_token_weights[i] = T(static_cast<int>(i % 7) - 3) / T(64);
    }
    const Tensor<T> initial_d_tok = grads.embeddings.d_token_weights;
    model.backward(cache, ce.d_logits, grads, true);

    // For tokens not present in input `tokens`, TokenEmbedding::backward adds 0,
    // so d_token_weights equals initial_d_tok + sum_t d_logits[t, v] * hidden[t, d].
    for (std::size_t v = 0; v < vocab_size; ++v) {
        bool in_inputs = false;
        for (std::size_t tok : tokens) {
            if (tok == v) {
                in_inputs = true;
                break;
            }
        }
        if (in_inputs) {
            continue;
        }
        for (std::size_t d = 0; d < d_model; ++d) {
            T expected = initial_d_tok[v * d_model + d];
            for (std::size_t t = 0; t < tokens.size(); ++t) {
                expected += ce.d_logits[t * vocab_size + v] *
                            cache.pre_logits_hidden[t * d_model + d];
            }
            if (grads.embeddings.d_token_weights[v * d_model + d] != expected) {
                std::cerr << label << " Tied output backward d_tok mismatch at ("
                          << v << ", " << d << ")\n";
                return false;
            }
        }
    }

    for (const T& val : grads.embeddings.d_token_weights.data()) {
        if (!numeric_utils::is_finite(val)) {
            std::cerr << label << " Non-finite tied d_token_weights\n";
            return false;
        }
    }
    return true;
}

} // namespace

int main() {
    if (!check_posit16_lut_exactness()) {
        return 1;
    }
    if (!check_linear_backward_exactness<double>("double") ||
        !check_linear_backward_exactness<FP16_Type>("FP16") ||
        !check_linear_backward_exactness<Posit16_Type>("Posit16")) {
        return 1;
    }
    if (!check_tied_output_exactness<double>("double") ||
        !check_tied_output_exactness<FP16_Type>("FP16") ||
        !check_tied_output_exactness<Posit16_Type>("Posit16")) {
        return 1;
    }

    std::cout << "All Posit16 LUT, Linear backward tiling, and Tied output equivalence checks PASSED.\n";
    return 0;
}

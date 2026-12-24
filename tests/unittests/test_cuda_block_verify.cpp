#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include "engine/framework/core/backend.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

// ggml_block_verify on CUDA: the same answers as the CPU's double precision on rows of the size BreezeTTS checks, and on
// small rows, where every sequence's chance can be written down, sequences drawn with it come as often as they should.

namespace {
struct Rounds {  // `count` rounds of `guesses` guesses over rows of n columns
    int64_t n, guesses, count;
    std::vector<float> real, believed, keep, number;
    std::vector<int32_t> guess;

    Rounds(int64_t n, int64_t guesses, int64_t count)
        : n(n), guesses(guesses), count(count), real(n * (guesses + 1) * count), believed(n * guesses * count),
          keep(guesses * count), number(count), guess(guesses * count) {}
};

struct Checker {  // one graph of `count` checks, run again for every batch of rounds
    ggml_backend_t backend;
    ggml_context * ctx;
    ggml_gallocr_t alloc;
    ggml_cgraph * graph;
    ggml_tensor * real, * believed = nullptr, * keep = nullptr, * guess = nullptr, * number, * out;

    Checker(ggml_backend_t backend, const Rounds & r)
        : backend(backend), ctx(ggml_init({(16 * r.count + 64) * ggml_tensor_overhead() + ggml_graph_overhead_custom(16 * r.count, false), nullptr, true})) {
        const auto input = [&](ggml_type type, int64_t a, int64_t b) {
            auto * t = ggml_new_tensor_3d(ctx, type, a, b, r.count);
            ggml_set_input(t);
            ggml_set_output(t);
            return t;
        };
        const auto of = [&](ggml_tensor * t, int64_t i) {
            return t ? ggml_view_2d(ctx, t, t->ne[0], t->ne[1], t->nb[1], i * t->nb[2]) : nullptr;
        };
        real = input(GGML_TYPE_F32, r.n, r.guesses + 1);
        number = input(GGML_TYPE_F32, 1, 1);
        out = input(GGML_TYPE_I32, 2, 1);
        if (r.guesses > 0) {
            believed = input(GGML_TYPE_F32, r.n, r.guesses);
            keep = input(GGML_TYPE_F32, r.guesses, 1);
            guess = input(GGML_TYPE_I32, r.guesses, 1);
        }
        graph = ggml_new_graph_custom(ctx, 16 * r.count, false);
        for (int64_t i = 0; i < r.count; ++i) {
            auto * verdict = ggml_block_verify(ctx, of(real, i), of(number, i), of(believed, i), of(guess, i), of(keep, i));
            ggml_build_forward_expand(graph, ggml_cpy(ctx, verdict, ggml_view_1d(ctx, out, 2, i * out->nb[2])));
        }
        alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        if (!ggml_gallocr_alloc_graph(alloc, graph)) throw std::runtime_error("graph allocation failed");
    }

    ~Checker() {
        const auto clear = reinterpret_cast<void (*)(ggml_backend_t, ggml_cgraph *)>(ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(ggml_backend_get_device(backend)), "ggml_backend_cuda_clear_graph"));
        if (clear) clear(backend, graph);
        ggml_gallocr_free(alloc);
        ggml_free(ctx);
    }

    std::vector<int32_t> run(const Rounds & r) {
        ggml_backend_tensor_set(real, r.real.data(), 0, ggml_nbytes(real));
        ggml_backend_tensor_set(number, r.number.data(), 0, ggml_nbytes(number));
        if (r.guesses > 0) {
            ggml_backend_tensor_set(believed, r.believed.data(), 0, ggml_nbytes(believed));
            ggml_backend_tensor_set(keep, r.keep.data(), 0, ggml_nbytes(keep));
            ggml_backend_tensor_set(guess, r.guess.data(), 0, ggml_nbytes(guess));
        }
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) throw std::runtime_error("graph failed");
        std::vector<int32_t> verdicts(2 * r.count);
        ggml_backend_tensor_get(out, verdicts.data(), 0, ggml_nbytes(out));
        return verdicts;
    }
};

std::mt19937_64 rng(20);
float uniform() { return static_cast<float>(rng() >> 40) * 0x1p-24F; }

void chances(float * row, int64_t n, int64_t columns, const float * near) {  // `columns` of n get one, `near` another row's or none
    std::vector<int64_t> order(n);
    for (int64_t i = 0; i < n; ++i) order[i] = i;
    std::vector<double> score(n);
    for (int64_t i = 0; i < n; ++i) score[i] = 2.0 * std::log(uniform() + 1e-6) + (near && near[i] > 0 ? 3.0 + std::log(near[i]) : -6.0);
    std::partial_sort(order.begin(), order.begin() + columns, order.end(), [&](int64_t a, int64_t b) { return score[a] > score[b]; });
    double whole = 0.0;
    for (int64_t i = 0; i < columns; ++i) whole += std::exp(score[order[i]]);
    std::fill(row, row + n, 0.0F);
    for (int64_t i = 0; i < columns; ++i) row[order[i]] = static_cast<float>(std::exp(score[order[i]]) / whole);
}

int32_t draw(const float * row, int64_t n) {
    double whole = 0.0, sum = 0.0;
    for (int64_t i = 0; i < n; ++i) whole += row[i];
    const double bar = whole * uniform();
    int32_t drawn = 0;
    for (int64_t i = 0; i < n && sum <= bar; ++i) {
        if (row[i] > 0) {
            sum += row[i];
            drawn = static_cast<int32_t>(i);
        }
    }
    return drawn;
}

void same_as_cpu(ggml_backend_t cuda, ggml_backend_t cpu) {
    for (int64_t guesses = 0; guesses < 8; ++guesses) {
        Rounds r(2048, guesses, 256);
        for (int64_t i = 0; i < r.count; ++i) {
            for (int64_t k = 0; k <= guesses; ++k) {
                float * real = r.real.data() + (i * (guesses + 1) + k) * r.n;
                chances(real, r.n, 50, nullptr);
                if (k < guesses) {
                    float * believed = r.believed.data() + (i * guesses + k) * r.n;
                    chances(believed, r.n, 50, real);
                    r.guess[i * guesses + k] = draw(believed, r.n);
                    r.keep[i * guesses + k] = uniform();
                }
            }
            r.number[i] = uniform();
        }
        const auto got = Checker(cuda, r).run(r), want = Checker(cpu, r).run(r);
        std::vector<int> kept(guesses + 1);
        for (int64_t i = 0; i < r.count; ++i) {
            ++kept.at(want[2 * i]);
            if (got[2 * i] != want[2 * i] || got[2 * i + 1] != want[2 * i + 1]) {
                std::cerr << guesses << " guesses, round " << i << ": CUDA keeps " << got[2 * i] << " and draws " << got[2 * i + 1]
                          << ", the CPU " << want[2 * i] << " and " << want[2 * i + 1] << '\n';
                throw std::runtime_error("CUDA and CPU differ");
            }
        }
        std::cout << guesses << " guesses, 2048 columns: 256 rounds the same as the CPU's, kept 0 to " << guesses << ":";
        for (const int k : kept) std::cout << ' ' << k;
        std::cout << '\n';
    }
}

void law(ggml_backend_t cuda, int64_t n, int64_t guesses, int batches) {
    // Each place's chances after every sequence before it.
    std::vector<std::vector<float>> real(guesses + 1), believed(guesses);
    int64_t before = 1;
    for (int64_t k = 0; k <= guesses; ++k, before *= n) {
        real[k].resize(before * n);
        for (int64_t s = 0; s < before; ++s) chances(&real[k][s * n], n, n - 1, nullptr);
        if (k < guesses) {
            believed[k].resize(before * n);
            for (int64_t s = 0; s < before; ++s) chances(&believed[k][s * n], n, n - 1, &real[k][s * n]);
        }
    }
    Rounds r(n, guesses, 512);
    Checker checker(cuda, r);
    std::vector<int64_t> seen(before);
    for (int batch = 0; batch < batches; ++batch) {
        for (int64_t i = 0; i < r.count; ++i) {
            int64_t s = 0;
            for (int64_t k = 0; k <= guesses; ++k) {
                std::copy_n(&real[k][s * n], n, &r.real[(i * (guesses + 1) + k) * n]);
                if (k < guesses) {
                    std::copy_n(&believed[k][s * n], n, &r.believed[(i * guesses + k) * n]);
                    r.guess[i * guesses + k] = draw(&believed[k][s * n], n);
                    r.keep[i * guesses + k] = uniform();
                    s = s * n + r.guess[i * guesses + k];
                }
            }
            r.number[i] = uniform();
        }
        const auto verdicts = checker.run(r);
        for (int64_t i = 0; i < r.count; ++i) {
            int64_t s = 0;
            for (int64_t k = 0; k <= guesses; ++k) {
                const int64_t kept = verdicts[2 * i];
                s = s * n + (k < kept ? r.guess[i * guesses + k] : k == kept ? verdicts[2 * i + 1] : draw(&real[k][s * n], n));
            }
            ++seen[s];
        }
    }
    double chi2 = 0.0;
    int64_t cells = 0;
    for (int64_t all = 0; all < before; ++all) {
        double chance = 1.0;
        int64_t under = before;
        for (int64_t k = 0; k <= guesses; ++k) {
            under /= n;
            chance *= real[k][all / under];
        }
        const double want = chance * static_cast<double>(r.count) * batches;
        if (want == 0.0) {
            if (seen[all] != 0) throw std::runtime_error("a sequence without a chance came up");
        } else {
            chi2 += (seen[all] - want) * (seen[all] - want) / want;
            ++cells;
        }
    }
    const double free = static_cast<double>(cells - 1);
    const double z = (chi2 - free) / std::sqrt(2.0 * free);
    std::cout << guesses << " guesses, " << n << " columns: " << r.count * batches << " sequences over " << cells
              << " cells, chi2 " << chi2 << ", z " << z << '\n';
    if (z > 5.0) throw std::runtime_error("sequences don't come as often as they should");
}
}

int main() {
    engine::core::ensure_backends_loaded();
    auto reg = ggml_backend_reg_by_name("CUDA");
    if (!reg || ggml_backend_reg_dev_count(reg) == 0) return 77;
    auto cuda = ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr);
    auto cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!cuda || !cpu) return 1;
    int code = 0;
    try {
        same_as_cpu(cuda, cpu);
        law(cuda, 6, 1, 400);
        law(cuda, 4, 2, 800);
        law(cuda, 3, 3, 800);
        std::cout << "PASS: ggml_block_verify on CUDA\n";
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        code = 1;
    }
    ggml_backend_free(cpu);
    ggml_backend_free(cuda);
    return code;
}

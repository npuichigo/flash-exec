#include "flash/models/qwen3/options.hpp"
#include <cassert>
#include <stdexcept>
#include <string_view>

using namespace flash;
using namespace flash::qwen;

template <class F> void rejects(F run) {
    try {
        run();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid option accepted");
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--invalid") {
        rejects([] { Options::from_environment(); });
        return 0;
    }
    Options local;
    auto env = Options::from_environment();
    assert(env.path == Path::raw && !env.graphs && env.trace && !env.copy_stream);
    assert(env.backend == Backend::nvexec && env.kv_tokens == 4096);
    assert(env.lookahead_layers == 6 && local.lookahead_layers == 0);
    assert(env.prepare_mixed && !local.prepare_mixed);
    assert(env.suffix && !local.suffix);
    assert(env.attention == Attention::fa3 && env.fa3_min == 16 && env.prefill_sms == 0);
    assert(local.path == Path::sender && local.graphs && !local.trace && local.copy_stream);
    assert(local.backend == Backend::custom && !local.kv_tokens && !local.prefill_sms);
    constexpr Limits limits{4, 32, 4};
    local.validate(limits);
    rejects([&] { Options{.suffix = true, .prefill_sms = 0}.validate(limits); });
    rejects([&] { Options{.backend = Backend::nvexec, .suffix = true}.validate(limits); });
    rejects([&] { Options{.attention = Attention::contiguous, .suffix = true}.validate(limits); });
    rejects([&] { Options{.suffix = true}.validate({4, 32, 4, 2, {0.7f}}); });
    rejects([&] { Options{.lookahead_layers = -1}.validate(limits); });
    for (auto bad : {Options{.graphs = false, .prepare_mixed = true},
                     Options{.buckets = false, .prepare_mixed = true},
                     Options{.prepare_mixed = true, .separate = false},
                     Options{.prepare_mixed = true, .tune_gemm = true},
                     Options{.prepare_mixed = true, .prefill_sms = 0},
                     Options{.attention = Attention::contiguous, .prepare_mixed = true},
                     Options{.attention = Attention::fa3, .prepare_mixed = true}})
        rejects([&] { bad.validate(limits); });
    rejects([&] { local.validate({1025, 2, 1025}); });
    rejects([&] { local.validate({1, 40961, 1}); });
    rejects([&] { local.validate({1, 2, 16385}); });
    for (auto bad :
         {Options{.kv_tokens = -1}, Options{.sharing = 3}, Options{.mma = 3}, Options{.fa3_min = 16},
          Options{.xqa_min = -1}, Options{.attention = Attention::fa3, .fa3_min = 16, .xqa_min = 32},
          Options{.attention = Attention::contiguous, .kv_tokens = 512}, Options{.prefill_sms = -1},
          Options{.fixed_partition = true}})
        rejects([&] { bad.validate(limits); });
}

#include "flash/models/qwen3/options.hpp"
#include <charconv>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

namespace flash::qwen {
namespace {
bool flag(const char* name, bool fallback) {
    const char* value = std::getenv(name);
    if (!value) return fallback;
    if (std::string_view(value) == "1") return true;
    if (std::string_view(value) == "0") return false;
    throw std::invalid_argument(std::string(name) + " must be 0 or 1");
}

std::optional<int> number(const char* name) {
    const char* value = std::getenv(name);
    if (!value) return {};
    int n;
    const char* end = value + std::char_traits<char>::length(value);
    auto [p, error] = std::from_chars(value, end, n);
    if (error != std::errc{} || p != end || n < 0)
        throw std::invalid_argument(std::string(name) + " must be a nonnegative integer");
    return n;
}
} // namespace

Path path_from_env() {
    const char* value = std::getenv("FLASH_OPS");
    if (!value || std::string_view(value) == "sender") return Path::sender;
    if (std::string_view(value) == "raw") return Path::raw;
    throw std::invalid_argument("FLASH_OPS must be raw or sender");
}

Options Options::from_environment() {
    Options o;
    o.path = path_from_env();
    if (auto* value = std::getenv("FLASH_BACKEND")) {
        std::string_view name(value);
        if (name == "nvexec")
            o.backend = Backend::nvexec;
        else if (name != "custom")
            throw std::invalid_argument("FLASH_BACKEND must be custom or nvexec");
    }
    if (auto* value = std::getenv("FLASH_ATTENTION")) {
        std::string_view name(value);
        if (name == "flashinfer")
            o.attention = Attention::flashinfer;
        else if (name == "fa3")
            o.attention = Attention::fa3;
        else if (name == "contiguous")
            o.attention = Attention::contiguous;
        else if (name != "auto")
            throw std::invalid_argument("unknown FLASH_ATTENTION provider");
    }
    if (auto* value = std::getenv("FLASH_PRIORITY")) {
        std::string_view name(value);
        if (name == "high")
            o.high_priority = true;
        else if (name != "default" && name != "normal")
            throw std::invalid_argument("FLASH_PRIORITY must be default or high");
    }
    o.graphs = flag("FLASH_GRAPHS", o.graphs);
    o.fast = flag("FLASH_FAST", o.fast);
    o.trace = flag("FLASH_TRACE", o.trace);
    o.copy_stream = flag("FLASH_COPY_STREAM", o.copy_stream);
    o.lookahead_layers = number("FLASH_LOOKAHEAD_LAYERS").value_or(o.lookahead_layers);
    o.kv_tokens = number("FLASH_KV_TOKENS");
    o.buckets = flag("FLASH_BUCKETS", o.buckets);
    o.prepare_mixed = flag("FLASH_PREPARE_MIXED", o.prepare_mixed);
    o.pack = flag("FLASH_PACK", o.pack);
    o.separate = flag("FLASH_SEPARATE", o.separate);
    o.sharing = number("FLASH_GQA").value_or(o.sharing);
    o.mma = number("FLASH_MMA").value_or(o.mma);
    o.fa3_min = number("FLASH_FA3_DECODE").value_or(o.fa3_min);
    o.xqa_min = number("FLASH_XQA").value_or(o.xqa_min);
    o.tune_gemm = flag("FLASH_TUNE_GEMM", o.tune_gemm);
    o.suffix = flag("FLASH_SUFFIX", o.suffix);
    o.prefill_sms = number("FLASH_PHASE_SMS");
    o.fixed_partition = flag("FLASH_PHASE_FIXED", o.fixed_partition);
    o.full_prefill = flag("FLASH_FULL_PREFILL", o.full_prefill);
    return o;
}

void Options::validate(Limits l) const {
    l.validate();
    if (lookahead_layers < 0) throw std::invalid_argument("negative lookahead layer count");
    if (l.slots > 1024 || l.context > 40960 || l.rows > 16384)
        throw std::invalid_argument("Qwen3 supports up to 1024 slots, context 40960 and 16384 rows");
    if (sharing != 1 && sharing != 2 && sharing != 4)
        throw std::invalid_argument("FLASH_GQA must be 1, 2 or 4");
    if (mma < 0 || mma > 2) throw std::invalid_argument("FLASH_MMA must be 0, 1 or 2");
    if (fa3_min < 0 || (fa3_min && attention != Attention::fa3))
        throw std::invalid_argument("FLASH_FA3_DECODE requires fa3 and a nonnegative threshold");
    if (xqa_min < 0 || (xqa_min && fa3_min))
        throw std::invalid_argument(
            "FLASH_XQA requires a nonnegative threshold and FLASH_FA3_DECODE=0");
    if (kv_tokens.value_or(0) < 0 || prefill_sms.value_or(0) < 0)
        throw std::invalid_argument("negative KV or prefill SM budget");
    if (high_priority && (backend == Backend::nvexec || prefill_sms))
        throw std::invalid_argument("high priority requires a single custom stream");
    if (fixed_partition && !prefill_sms.value_or(0))
        throw std::invalid_argument("a fixed partition requires a positive prefill SM budget");
    if (full_prefill && fixed_partition)
        throw std::invalid_argument("a fixed partition cannot use full-device prefill");
    if (suffix && (l.sampling.temperature != 0 || prefill_sms || backend != Backend::custom ||
                   attention == Attention::contiguous))
        throw std::invalid_argument(
            "suffix verification requires greedy paged decode on one custom compute stream");
    if (prepare_mixed && (!graphs || !buckets || !separate || prefill_sms || tune_gemm ||
                          attention == Attention::contiguous || attention == Attention::fa3))
        throw std::invalid_argument(
            "mixed preparation requires FlashInfer, bucketed graphs, separate decode rows, "
            "one compute lane and GEMM tuning off");
#ifndef FLASH_NVEXEC
    if (backend == Backend::nvexec)
        throw std::invalid_argument("nvexec requires FLASH_EXEC_ENABLE_NVEXEC");
#endif
#ifndef FLASH_HOPPER
    if (attention == Attention::flashinfer || attention == Attention::fa3 || prepare_mixed ||
        tune_gemm || prefill_sms || full_prefill || suffix)
        throw std::invalid_argument("this option requires FLASH_EXEC_BACKEND=hopper");
#endif
#ifndef FLASH_FA3
    if (attention == Attention::fa3)
        throw std::invalid_argument("FA3 attention requires a build with FlashAttention");
#endif
#ifndef FLASH_XQA
    if (xqa_min) throw std::invalid_argument("set FLASH_EXEC_XQA_GROUP to 2 or 4 in a Hopper build");
#endif
#ifdef FLASH_HOPPER
    if (attention != Attention::contiguous) return;
#endif
    if (kv_tokens || xqa_min || mma || sharing != 4 || !buckets || !pack || !separate)
        throw std::invalid_argument("paged KV options require FlashInfer or FA3 attention");
}
} // namespace flash::qwen

#pragma once
#include "pipeline.hpp"
#include <array>
#include <cmath>

namespace flash::qwen25_omni {
constexpr int samples_per_code = 480;
constexpr int fade = 2 * samples_per_code;

struct Timings {
    double first_text, text_done, talk_start, first_code, codes_done, render_start, first_audio, done;
    int text_tokens, speech_codes, chunks;
};

struct Crossfade {
    std::array<float, fade> previous{};
    std::span<float> operator()(Window w, std::span<float> pcm) {
        // Withhold 40 ms at each seam, then blend it with the next window.
        // The sample count stays exactly proportional to the number of codes.
        int begin = (w.first - w.begin) * samples_per_code;
        int end = (w.last - w.begin) * samples_per_code;
        if (end > int(pcm.size()) || (w.first && begin < fade) || end <= begin)
            throw std::runtime_error("invalid Omni audio window");
        if (w.first) {
            begin -= fade;
            for (int i = 0; i < fade; ++i)
                pcm[begin + i] = std::lerp(previous[i], pcm[begin + i], float(i + 1) / fade);
        }
        if (!w.final) {
            end -= fade;
            std::copy_n(pcm.data() + end, fade, previous.data());
        }
        return pcm.subspan(begin, end - begin);
    }
};
} // namespace flash::qwen25_omni

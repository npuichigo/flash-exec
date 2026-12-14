#pragma once

// Normal builds use NVIDIA stdexec. The explicit offline test build exercises
// the same operation states directly, without implementing sender algorithms.
#ifndef FLASH_DIRECT
#include <stdexec/execution.hpp>
namespace flash {
namespace ex = stdexec;
}
#else
#include <utility>
namespace flash::ex {
template <class S, class R> auto connect(S&& s, R r) {
    return std::forward<S>(s).connect(std::move(r));
}
template <class Op> void start(Op& op) noexcept {
    op.start();
}
template <class R, class T> void set_value(R&& r, T&& x) noexcept {
    std::move(r).set_value(std::forward<T>(x));
}
template <class R, class E> void set_error(R&& r, E e) noexcept {
    std::move(r).set_error(std::move(e));
}
template <class R> void set_stopped(R&& r) noexcept {
    std::move(r).set_stopped();
}
} // namespace flash::ex
#endif

#pragma once
#include <utility>

namespace flash::ops {
// A lazy sequence of submissions to one ordered stream. The backend owns
// the stream and buffers. Calling the sequence never waits for the device.
template <class F> struct DeviceOp {
    F enqueue;
    template <class... Args> void operator()(Args&... args) const { enqueue(args...); }
};

template <class A, class B> auto operator|(DeviceOp<A> a, DeviceOp<B> b) {
    return DeviceOp{[a = std::move(a), b = std::move(b)](auto&... args) {
        a(args...);
        b(args...);
    }};
}

// Keep one typed layer body regardless of the model's layer count.
template <class F> auto repeat(int count, DeviceOp<F> layer) {
    return DeviceOp{[count, layer = std::move(layer)](auto& context) {
        for (int i = 0; i < count; ++i)
            layer(context, i);
    }};
}

struct Inline {
    template <class F> void operator()(DeviceOp<F> op) const { op(); }
};
} // namespace flash::ops

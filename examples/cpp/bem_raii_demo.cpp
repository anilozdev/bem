// bem_raii_demo.cpp — C++17 integration example for the bem-ffi C ABI.
//
// Demonstrates the header-only RAII wrapper in bem_raii.hpp: GEMV and
// GEMM through owning std::vector storage, plus a short chained
// computation (one deterministic MLP neuron: dot -> +bias -> tanh)
// with exact hex bit-pattern verification. Exits non-zero on the
// first mismatch.
//
// Build & run (from the repository root, after
// `cargo build --release -p bem-ffi`):
//   Linux:   g++ -std=c++17 -Wall -Wextra -Werror -Icrates/bem-ffi/include \
//              examples/cpp/bem_raii_demo.cpp -Ltarget/release -lbem \
//              -Wl,-rpath,$PWD/target/release -o /tmp/bem_raii_demo && /tmp/bem_raii_demo
//   macOS:   clang++ -std=c++17 -Wall -Wextra -Werror -Icrates/bem-ffi/include \
//              examples/cpp/bem_raii_demo.cpp -Ltarget/release -lbem \
//              -Wl,-rpath,$PWD/target/release -o /tmp/bem_raii_demo && /tmp/bem_raii_demo
//   Windows: see docs/FFI_INTEGRATION.md (cl /std:c++17 + bem.dll.lib).

#include "bem.h"
#include "bem_raii.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

std::uint32_t f32_bits(float x) {
    std::uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

int failures = 0;

void check_u32(const char *label, std::uint32_t got, std::uint32_t want) {
    const bool ok = got == want;
    std::printf("%-26s got=%08x want=%08x %s\n", label, got, want,
                ok ? "OK" : "FAIL");
    if (!ok) {
        ++failures;
    }
}

} // namespace

int main() {
    using bem_demo::FloatVector;

    check_u32("abi_version", bem_abi_version(), 1u);

    // GEMV: [1..6] (3x2) * [0.5, -1] = [-1.5, -2.5, -3.5].
    const FloatVector a(std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    const FloatVector x(std::vector<float>{0.5f, -1.0f});
    const FloatVector y = a.gemv(x.span(), 3, 2);
    check_u32("gemv[0]", f32_bits(y.values().at(0)), 0xbfc00000u);
    check_u32("gemv[1]", f32_bits(y.values().at(1)), 0xc0200000u);
    check_u32("gemv[2]", f32_bits(y.values().at(2)), 0xc0600000u);

    // GEMM: 2x3 @ 3x2 integers (exact in binary32).
    const FloatVector b(std::vector<float>{7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f});
    const FloatVector c = a.gemm(b.span(), 2, 3, 2);
    check_u32("gemm[0]", f32_bits(c.values().at(0)), 0x42680000u); // 58
    check_u32("gemm[1]", f32_bits(c.values().at(1)), 0x42800000u); // 64
    check_u32("gemm[2]", f32_bits(c.values().at(2)), 0x430b0000u); // 139
    check_u32("gemm[3]", f32_bits(c.values().at(3)), 0x431a0000u); // 154

    // Chained deterministic neuron: tanh(dot(w, x) + bias), computed
    // step by step through the C ABI (matches bem_deterministic_layer_f32).
    const FloatVector w(std::vector<float>{0.5f, -1.25f, 2.0f, 0.125f});
    const FloatVector in(std::vector<float>{1.5f, 0.25f, -0.75f, 2.5f});
    const float acc = w.dot(in.span());
    const float chained = bem_tanh_f32(acc + 0.125f);
    const float direct = bem_deterministic_layer_f32(
        w.span().data(), in.span().data(), w.span().size(), 0.125f);
    check_u32("chained_neuron", f32_bits(chained), 0xbf0dfa3fu);
    check_u32("chained_vs_direct", f32_bits(chained), f32_bits(direct));

    if (failures == 0) {
        std::printf("PASS: all C++ example checks bit-identical\n");
        return 0;
    }
    std::printf("FAIL: %d check(s) failed\n", failures);
    return 1;
}

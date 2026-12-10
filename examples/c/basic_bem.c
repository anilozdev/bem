/*
 * basic_bem.c — C99 integration example for the bem-ffi C ABI.
 *
 * Demonstrates dot products (StrictSep and StrictFma), GEMM, and
 * elementary functions (sin/exp/tanh/erf, plus a 1e30-scale sin),
 * printing and verifying exact IEEE-754 bit patterns. Exits
 * non-zero if any result differs from the recorded deterministic
 * expectation (the same values are produced on every OS/CPU).
 *
 * Build & run (from the repository root, after
 * `cargo build --release -p bem-ffi`):
 *   Linux:   gcc -std=c99 -Wall -Wextra -Werror -Icrates/bem-ffi/include \
 *              examples/c/basic_bem.c -Ltarget/release -lbem \
 *              -Wl,-rpath,$PWD/target/release -o /tmp/basic_bem && /tmp/basic_bem
 *   macOS:   clang -std=c99 -Wall -Wextra -Werror -Icrates/bem-ffi/include \
 *              examples/c/basic_bem.c -Ltarget/release -lbem \
 *              -Wl,-rpath,$PWD/target/release -o /tmp/basic_bem && /tmp/basic_bem
 *   Windows: see docs/FFI_INTEGRATION.md (cl + bem.dll.lib, bem.dll on PATH).
 */

#include "bem.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

static uint32_t f32_bits(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static uint64_t f64_bits(double x) {
    uint64_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static float f32_from_bits(uint32_t u) {
    float x;
    memcpy(&x, &u, sizeof(x));
    return x;
}

static int failures = 0;

static void check_u32(const char *label, uint32_t got, uint32_t want) {
    int ok = got == want;
    printf("%-26s got=%08x want=%08x %s\n", label, got, want, ok ? "OK" : "FAIL");
    if (!ok) {
        failures++;
    }
}

static void check_u64(const char *label, uint64_t got, uint64_t want) {
    int ok = got == want;
    printf("%-26s got=%016llx want=%016llx %s\n", label,
           (unsigned long long)got, (unsigned long long)want, ok ? "OK" : "FAIL");
    if (!ok) {
        failures++;
    }
}

static void check_int(const char *label, int32_t got, int32_t want) {
    int ok = got == want;
    printf("%-26s got=%d want=%d %s\n", label, (int)got, (int)want, ok ? "OK" : "FAIL");
    if (!ok) {
        failures++;
    }
}

int main(void) {
    check_u32("abi_version", bem_abi_version(), 1u);

    /* Dot products: inputs built from raw bits so the example is
     * independent of decimal-to-float parsing. StrictSep and
     * StrictFma genuinely differ (by 2 ULP) on this vector. */
    const uint32_t a_bits[5] = {0x3fbfd7b3u, 0x40046f2cu, 0xc0390fe4u,
                                0x3fdcfba7u, 0xbf4d8a68u};
    const uint32_t b_bits[5] = {0x3ef135b8u, 0xc03c838fu, 0xc02e0e8au,
                                0xbff50dc8u, 0x402eca01u};
    float a[5];
    float b[5];
    size_t i;
    for (i = 0; i < 5; i++) {
        a[i] = f32_from_bits(a_bits[i]);
        b[i] = f32_from_bits(b_bits[i]);
    }
    check_u32("dot_f32_strictsep",
              f32_bits(bem_dot_f32(a, b, 5, BEM_MODE_STRICT_SEP)), 0xc04177fau);
    check_u32("dot_f32_strictfma",
              f32_bits(bem_dot_f32(a, b, 5, BEM_MODE_STRICT_FMA)), 0xc04177f8u);

    const double a64[5] = {1.5, -2.25, 0.5, 3.0, -0.75};
    const double b64[5] = {2.0, 1.5, -4.0, 0.25, 2.5};
    check_u64("dot_f64_strictsep",
              f64_bits(bem_dot_f64(a64, b64, 5, BEM_MODE_STRICT_SEP)),
              0xc00c000000000000ull);

    /* GEMM: 2x3 @ 3x2, small integers (exact in binary32). */
    const float ga[6] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const float gb[6] = {7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f};
    float gout[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    check_int("gemm_status",
              bem_gemm_f32(ga, gb, 2, 3, 2, BEM_MODE_STRICT_SEP, gout), BEM_OK);
    check_u32("gemm[0]", f32_bits(gout[0]), 0x42680000u); /* 58.0  */
    check_u32("gemm[1]", f32_bits(gout[1]), 0x42800000u); /* 64.0  */
    check_u32("gemm[2]", f32_bits(gout[2]), 0x430b0000u); /* 139.0 */
    check_u32("gemm[3]", f32_bits(gout[3]), 0x431a0000u); /* 154.0 */

    /* Invalid mode: status 1, output left untouched. */
    gout[0] = 42.0f;
    check_int("gemm_bad_mode_status",
              bem_gemm_f32(ga, gb, 2, 3, 2, 99u, gout), BEM_ERR_INVALID);
    check_u32("gemm_out_untouched", f32_bits(gout[0]), f32_bits(42.0f));

    /* Elementary functions. */
    check_u32("sin_f32(1)", f32_bits(bem_sin_f32(1.0f)), 0x3f576aa4u);
    check_u32("exp_f32(1)", f32_bits(bem_exp_f32(1.0f)), 0x402df854u);
    check_u32("tanh_f32(0.5)", f32_bits(bem_tanh_f32(0.5f)), 0x3eec9a9fu);
    check_u32("erf_f32(1)", f32_bits(bem_erf_f32(1.0f)), 0x3f57bb3du);
    check_u64("sin_f64(1e30)", f64_bits(bem_sin_f64(1e30)), 0x3f831c608f107767ull);

    if (failures == 0) {
        printf("PASS: all C example checks bit-identical\n");
        return 0;
    }
    printf("FAIL: %d check(s) failed\n", failures);
    return 1;
}

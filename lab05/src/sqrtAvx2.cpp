#include "sqrtKernels.h"
#include <immintrin.h>

void sqrtAvx2(int n, float initialGuess, float values[], float output[]) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 three = _mm256_set1_ps(3.0f);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 threshold = _mm256_set1_ps(1e-5f);
    const __m256 sign = _mm256_set1_ps(-0.0f);

    const int vectorEnd = n - n % 8;
    for (int i = 0; i < vectorEnd; i += 8) {
        const __m256 x = _mm256_loadu_ps(values + i);
        __m256 guess = _mm256_set1_ps(initialGuess);
        for (;;) {
            const __m256 square = _mm256_mul_ps(guess, guess);
            const __m256 residual = _mm256_fmsub_ps(square, x, one);
            const __m256 error = _mm256_andnot_ps(sign, residual);
            const __m256 active = _mm256_cmp_ps(error, threshold, _CMP_GT_OQ);
            if (_mm256_movemask_ps(active) == 0) {
                break;
            }

            const __m256 xgg = _mm256_mul_ps(_mm256_mul_ps(x, guess), guess);
            const __m256 diff = _mm256_fnmadd_ps(xgg, guess, _mm256_mul_ps(three, guess));
            const __m256 next = _mm256_mul_ps(diff, half);
            // Preserve the result in lanes that have already converged.
            guess = _mm256_blendv_ps(guess, next, active);
        }
        _mm256_storeu_ps(output + i, _mm256_mul_ps(x, guess));
    }

    if (vectorEnd < n) {
        sqrtSerial(n - vectorEnd, initialGuess, values + vectorEnd, output + vectorEnd);
    }
}

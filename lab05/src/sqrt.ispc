static const float kThreshold = 0.00001f;

static inline void sqrt_range(uniform int begin, uniform int end,
                              uniform float initialGuess, uniform float values[],
                              uniform float output[]) {
    foreach (i = begin ... end) {
        float x = values[i];
        float guess = initialGuess;
        float error = abs(guess * guess * x - 1.f);
        while (error > kThreshold) {
            guess = (3.f * guess - x * guess * guess * guess) * 0.5f;
            error = abs(guess * guess * x - 1.f);
        }
        output[i] = x * guess;
    }
}

export void sqrt_ispc(uniform int N, uniform float initialGuess,
                      uniform float values[], uniform float output[]) {
    sqrt_range(0, N, initialGuess, values, output);
}

task void sqrt_ispc_task(uniform int N, uniform float initialGuess,
                         uniform float values[], uniform float output[]) {
    // Adjacent tasks cover [0, N), including a short final SIMD group.
    uniform int id = (uniform int) taskIndex;
    uniform int chunk = N / (uniform int) taskCount;
    uniform int extra = N % (uniform int) taskCount;
    uniform int begin = id * chunk + min(id, extra);
    uniform int end = begin + chunk + (id < extra ? 1 : 0);
    sqrt_range(begin, end, initialGuess, values, output);
}

export void sqrt_ispc_withtasks(uniform int N, uniform float initialGuess,
                                uniform float values[], uniform float output[]) {
    if (N > 0) {
        launch[min(N, 64)] sqrt_ispc_task(N, initialGuess, values, output);
    }
}

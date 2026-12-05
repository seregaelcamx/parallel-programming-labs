#include "CycleTimer.h"
#include "sqrtKernels.h"
#include "sqrt_ispc.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr float initialGuess = 1.0f;
constexpr float tolerance = 1e-4f;
constexpr unsigned seed = 1;
constexpr int maxN = std::numeric_limits<int>::max() / static_cast<int>(sizeof(float));

struct Options {
    std::string input = "random";
    int n = 20'000'000;
    int repeat = 3;
    bool csv = false;
};

int positiveInt(const std::string& text, const std::string& option) {
    int value = 0;
    const char* end = text.data() + text.size();
    const auto parsed = std::from_chars(text.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end || value < 1) {
        throw std::invalid_argument("Expected a positive integer for " + option);
    }
    return value;
}

Options parseArgs(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help") {
            std::cout << "Usage: ./sqrt [--case random|best|worst] [--size N] "
                         "[--repeat R] [--csv]\n";
            std::exit(0);
        }
        if (arg == "--csv") {
            options.csv = true;
        } else if (arg == "--case" && i + 1 < argc) {
            options.input = argv[++i];
        } else if (arg == "--size" && i + 1 < argc) {
            options.n = positiveInt(argv[++i], arg);
        } else if (arg == "--repeat" && i + 1 < argc) {
            options.repeat = positiveInt(argv[++i], arg);
        } else {
            throw std::invalid_argument("Unknown or incomplete option: " + arg);
        }
    }
    if (options.input != "random" && options.input != "best" && options.input != "worst") {
        throw std::invalid_argument("Expected --case random, best or worst");
    }
    if (options.n > maxN) {
        throw std::invalid_argument("--size exceeds the 32-bit ISPC byte-offset range");
    }
    return options;
}

void fillInput(std::vector<float>& values, const std::string& input) {
    const float hard = std::nextafter(3.0f, 0.0f);
    if (input == "random") {
        std::srand(seed);
        for (float& x : values) {
            x = 0.001f + 2.998f * static_cast<float>(std::rand()) / RAND_MAX;
        }
    } else if (input == "best") {
        std::fill(values.begin(), values.end(), hard);
    } else {
        std::fill(values.begin(), values.end(), 1.0f);
        for (std::size_t i = 0; i < values.size(); i += 8) {
            values[i] = hard;
        }
    }
}

using Kernel = void (*)(int, float, float*, float*);
struct Method {
    const char* name;
    Kernel run;
};
struct Measurement {
    double minMs;
    double meanMs;
    double maxError;
};

double verify(const Method& method, const std::vector<float>& output,
              const std::vector<float>& gold) {
    double maxError = 0.0;
    for (std::size_t i = 0; i < output.size(); ++i) {
        const double error = std::abs(static_cast<double>(output[i]) - gold[i]);
        if (!std::isfinite(error) || error > tolerance) {
            throw std::runtime_error(std::string(method.name) + " verification failed at i="
                                     + std::to_string(i) + ", got " + std::to_string(output[i])
                                     + ", expected " + std::to_string(gold[i]));
        }
        maxError = std::max(maxError, error);
    }
    return maxError;
}

Measurement measure(const Method& method, const Options& options,
                    std::vector<float>& values, std::vector<float>& output,
                    const std::vector<float>& gold) {
    std::fill(output.begin(), output.end(), std::numeric_limits<float>::quiet_NaN());
    method.run(options.n, initialGuess, values.data(), output.data());
    const double warmupError = verify(method, output, gold);

    double minMs = std::numeric_limits<double>::infinity();
    double totalMs = 0.0;
    for (int i = 0; i < options.repeat; ++i) {
        const double start = CycleTimer::currentSeconds();
        method.run(options.n, initialGuess, values.data(), output.data());
        const double ms = (CycleTimer::currentSeconds() - start) * 1000.0;
        minMs = std::min(minMs, ms);
        totalMs += ms;
    }
    return {minMs, totalMs / options.repeat, std::max(warmupError, verify(method, output, gold))};
}

void run(const Options& options) {
    std::vector<float> values(options.n), output(options.n), gold(options.n);
    fillInput(values, options.input);
    std::transform(values.begin(), values.end(), gold.begin(),
                   [](float value) { return std::sqrt(value); });

    const std::array<Method, 4> methods = {{{"serial", sqrtSerial}, {"ispc", ispc::sqrt_ispc},
        {"tasks", ispc::sqrt_ispc_withtasks}, {"avx2", sqrtAvx2}}};
    std::array<Measurement, 4> results;
    for (std::size_t i = 0; i < methods.size(); ++i) {
        results[i] = measure(methods[i], options, values, output, gold);
    }

    const auto& [serial, simd, tasks, avx2] = results;
    const double sSimd = serial.minMs / simd.minMs;
    const double sCores = simd.minMs / tasks.minMs;
    const double sTotal = serial.minMs / tasks.minMs;
    const double vsIspc = simd.minMs / avx2.minMs;
    std::cout << std::setprecision(9);
    if (options.csv) {
        std::cout << "case,n,repeat,seed,task_count";
        for (const auto& method : methods) {
            std::cout << ',' << method.name << "_min_ms," << method.name << "_mean_ms,"
                      << method.name << "_max_abs_error";
        }
        std::cout << ",s_simd,s_cores,s_total,ispc_over_avx2,verification\n"
                  << options.input << ',' << options.n << ',' << options.repeat << ','
                  << seed << ',' << std::min(64, options.n);
        for (const auto& r : results) {
            std::cout << ',' << r.minMs << ',' << r.meanMs << ',' << r.maxError;
        }
        std::cout << ',' << sSimd << ',' << sCores << ',' << sTotal << ',' << vsIspc << ",OK\n";
    } else {
        std::cout << "case=" << options.input << "  N=" << options.n << "  repeats="
                  << options.repeat << "  tasks=" << std::min(64, options.n) << '\n';
        std::cout << "method\tmin_ms\tmean_ms\tmax_abs_error\n";
        for (std::size_t i = 0; i < methods.size(); ++i) {
            const auto& r = results[i];
            std::cout << methods[i].name << '\t' << r.minMs << '\t' << r.meanMs << '\t'
                      << r.maxError << '\n';
        }
        std::cout << std::fixed << std::setprecision(2)
                  << "SIMD (serial/ispc): " << sSimd << "x\n"
                  << "Multicore (ispc/tasks): " << sCores << "x\n"
                  << "Total (serial/tasks): " << sTotal << "x\n"
                  << "Manual AVX2 vs ISPC (ispc/avx2): " << vsIspc << "x\n"
                  << "Verification: OK\n";
    }
}
}

int main(int argc, char** argv) {
    try {
        run(parseArgs(argc, argv));
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

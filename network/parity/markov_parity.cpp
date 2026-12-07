
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

constexpr int N = 300;
constexpr double DELAY_REFERENCE_MS = 50.0;
constexpr double NOISE_SD = 0.012;

using Distribution = std::array<double, N>;

struct Observation {
    double delay_ms;
    double expiry;
};

double normal_cdf(double x) {
    return 0.5 * std::erfc(
        -x / std::sqrt(2.0)
    );
}

double bin_center(int i) {
    return (static_cast<double>(i) + 0.5) / N;
}

void normalize(Distribution& p) {
    double total = std::accumulate(
        p.begin(), p.end(), 0.0
    );

    if (!std::isfinite(total) || total <= 0.0) {
        throw std::runtime_error(
            "Invalid probability distribution"
        );
    }

    for (double& value : p) {
        value /= total;
    }
}

Distribution predict_next(
    const Distribution& current,
    const Observation& observation
) {
    const std::array<double, 3> motion = {
        0.15, 0.35, 0.55
    };

    const std::array<double, 3> weights = {
        0.25, 0.50, 0.25
    };

    const double delay = std::min(
        observation.delay_ms / DELAY_REFERENCE_MS,
        1.0
    );

    const double expiry = observation.expiry;

    Distribution output{};

    for (int k = 0; k < 3; ++k) {
        Distribution conditional{};

        for (int i = 0; i < N; ++i) {
            const double center = bin_center(i);

            const double stimulus =
                0.018 * motion[k]
                + 0.002 * delay
                + 0.004 * expiry
                + 0.002 * motion[k] * expiry;

            const double recovery =
                0.004 + 0.002 * center;

            const double mean =
                center + stimulus - recovery;

            // Build row i of the clipped Gaussian
            // transition kernel using its CDF.
            Distribution row{};

            double previous_cdf = 0.0;

            for (int j = 0; j < N; ++j) {
                double next_cdf;

                if (j == N - 1) {
                    // Include all probability above
                    // the upper burden boundary.
                    next_cdf = 1.0;
                } else {
                    const double right_edge =
                        static_cast<double>(j + 1) / N;

                    next_cdf = normal_cdf(
                        (right_edge - mean) / NOISE_SD
                    );
                }

                row[j] = std::max(
                    next_cdf - previous_cdf,
                    0.0
                );

                previous_cdf = next_cdf;
            }

            normalize(row);

            for (int j = 0; j < N; ++j) {
                conditional[j] += current[i] * row[j];
            }
        }

        normalize(conditional);

        for (int j = 0; j < N; ++j) {
            output[j] += weights[k] * conditional[j];
        }
    }

    normalize(output);

    return output;
}

double sum_range(
    const Distribution& p,
    int start,
    int end
) {
    double result = 0.0;

    for (int i = start; i < end; ++i) {
        result += p[i];
    }

    return result;
}

void print_result(
    int step,
    const Distribution& p
) {
    const double comfortable = sum_range(p, 0, 100);
    const double mild = sum_range(p, 100, 200);
    const double high = sum_range(p, 200, 300);

    std::cout
        << step << ","
        << comfortable << ","
        << mild << ","
        << high << ","
        << p[49] << ","
        << p[149] << ","
        << p[199] << ","
        << p[249]
        << "\n";
}

int main() {
    std::cout << std::setprecision(17);

    Distribution belief{};

    // Public nontrivial initial distribution
    // from Rand's fixture specification.
    belief[49] = 0.1;
    belief[149] = 0.2;
    belief[199] = 0.3;
    belief[249] = 0.4;

    normalize(belief);

    // First window matches the integration guide.
    // Second window exercises delay clipping.
    const std::array<Observation, 2> windows = {{
        {20.0, 0.30},
        {60.0, 0.08}
    }};

    std::cout
        << "step,comfortable,mild,high,"
        << "bin49,bin149,bin199,bin249\n";

    for (int t = 0; t < 2; ++t) {
        belief = predict_next(belief, windows[t]);
        print_result(t + 1, belief);
    }

    return 0;
}

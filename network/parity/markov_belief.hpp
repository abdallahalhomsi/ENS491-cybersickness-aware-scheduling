
#ifndef ENS491_MARKOV_BELIEF_HPP
#define ENS491_MARKOV_BELIEF_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace ens491 {

constexpr int BINS = 300;
using Distribution = std::array<double, BINS>;

struct RiskEstimate {
    double comfortable;
    double mild;
    double high;
};

struct NetworkObservation {
    double delay_ms;
    double expiry_ratio;
};

class MarkovBelief {
public:
    explicit MarkovBelief(
        double delay_reference_ms = 50.0
    ) : reference_ms_(delay_reference_ms) {
        validate_reference();

        belief_.fill(0.0);
        belief_[49] = 1.0;
    }

    MarkovBelief(
        double delay_reference_ms,
        const Distribution& initial
    ) : reference_ms_(delay_reference_ms),
        belief_(initial) {

        validate_reference();
        validate_and_normalize(belief_);
    }

    RiskEstimate update(
        const NetworkObservation& observation
    ) {
        validate_observation(observation);

        const double delay = std::min(
            observation.delay_ms / reference_ms_,
            1.0
        );

        const double expiry =
            observation.expiry_ratio;

        constexpr std::array<double, 3> motions = {
            0.15, 0.35, 0.55
        };

        constexpr std::array<double, 3> weights = {
            0.25, 0.50, 0.25
        };

        Distribution next{};
        next.fill(0.0);

        for (int k = 0; k < 3; ++k) {
            Distribution conditional{};
            conditional.fill(0.0);

            const double motion = motions[k];

            for (int i = 0; i < BINS; ++i) {
                const double center =
                    (static_cast<double>(i) + 0.5)
                    / BINS;

                // Same illustrative dynamics as
                // src/markov/public_parameters.py
                const double stimulus =
                    0.018 * motion
                    + 0.002 * delay
                    + 0.004 * expiry
                    + 0.002 * motion * expiry;

                const double recovery =
                    0.004 + 0.002 * center;

                const double mean =
                    center + stimulus - recovery;

                constexpr double sigma = 0.012;

                Distribution row{};
                double previous_cdf = 0.0;

                for (int j = 0; j < BINS; ++j) {
                    double next_cdf;

                    if (j == BINS - 1) {
                        next_cdf = 1.0;
                    } else {
                        const double right_edge =
                            static_cast<double>(j + 1)
                            / BINS;

                        next_cdf = normal_cdf(
                            (right_edge - mean) / sigma
                        );
                    }

                    row[j] = std::max(
                        next_cdf - previous_cdf,
                        0.0
                    );

                    previous_cdf = next_cdf;
                }

                validate_and_normalize(row);

                for (int j = 0; j < BINS; ++j) {
                    conditional[j] +=
                        belief_[i] * row[j];
                }
            }

            validate_and_normalize(conditional);

            for (int j = 0; j < BINS; ++j) {
                next[j] += weights[k] *
                           conditional[j];
            }
        }

        validate_and_normalize(next);
        belief_ = next;

        return estimate();
    }

    RiskEstimate estimate() const {
        return {
            sum_range(0, 100),
            sum_range(100, 200),
            sum_range(200, 300)
        };
    }

    double risk() const {
        return estimate().high;
    }

    const Distribution& distribution() const {
        return belief_;
    }

private:
    double reference_ms_;
    Distribution belief_{};

    void validate_reference() const {
        if (!std::isfinite(reference_ms_) ||
            reference_ms_ <= 0.0) {
            throw std::invalid_argument(
                "Invalid delay reference"
            );
        }
    }

    static void validate_observation(
        const NetworkObservation& observation
    ) {
        if (!std::isfinite(observation.delay_ms) ||
            observation.delay_ms < 0.0) {
            throw std::invalid_argument(
                "Invalid network delay"
            );
        }

        if (!std::isfinite(observation.expiry_ratio) ||
            observation.expiry_ratio < 0.0 ||
            observation.expiry_ratio > 1.0) {
            throw std::invalid_argument(
                "Invalid expiry ratio"
            );
        }
    }

    static double normal_cdf(double x) {
        return 0.5 * std::erfc(
            -x / std::sqrt(2.0)
        );
    }

    static void validate_and_normalize(
        Distribution& values
    ) {
        double total = 0.0;

        for (double value : values) {
            if (!std::isfinite(value) || value < 0.0) {
                throw std::runtime_error(
                    "Invalid probability value"
                );
            }
            total += value;
        }

        if (!std::isfinite(total) ||
            total <= 0.0) {
            throw std::runtime_error(
                "Invalid probability mass"
            );
        }

        for (double& value : values) {
            value /= total;
        }
    }

    double sum_range(
        int start,
        int end
    ) const {
        double total = 0.0;

        for (int i = start; i < end; ++i) {
            total += belief_[i];
        }

        return total;
    }
};

} // namespace ens491

#endif

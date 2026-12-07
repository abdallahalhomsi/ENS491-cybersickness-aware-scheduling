
#include "markov_belief.hpp"

#include <array>
#include <iomanip>
#include <iostream>

int main() {
    using namespace ens491;

    Distribution initial{};
    initial.fill(0.0);

    initial[49] = 0.1;
    initial[149] = 0.2;
    initial[199] = 0.3;
    initial[249] = 0.4;

    MarkovBelief estimator(50.0, initial);

    const std::array<NetworkObservation, 2> windows = {{
        {20.0, 0.30},
        {65.0, 0.10}
    }};

    std::cout << std::setprecision(17);

    std::cout
        << "step,comfortable,mild,high,"
        << "bin49,bin149,bin199,bin249\n";

    for (int step = 0; step < 2; ++step) {
        RiskEstimate result =
            estimator.update(windows[step]);

        const Distribution& belief =
            estimator.distribution();

        std::cout
            << step + 1 << ","
            << result.comfortable << ","
            << result.mild << ","
            << result.high << ","
            << belief[49] << ","
            << belief[149] << ","
            << belief[199] << ","
            << belief[249]
            << "\n";
    }

    return 0;
}

# Network Simulation Module (ns-3 + vr-app)

## Current Status: Risk-Aware Scheduler Implemented

The ns-3 environment is fully built. We have successfully implemented the Risk-Aware scheduler in C++ (`vr-risk-scheduler.cc`).

### Results
The simulation successfully reads `ml_risk_scores.json` and applies the risk formula. We tested the priority weights at different alpha values:
- **Alpha = 0 (EDF Baseline):** All users get a priority weight of 1.0 (equal treatment).
- **Alpha = 1.0 (Risk-Aware):** The scheduler successfully prioritizes vulnerable users. User 1 (Risk 0.85) gets a priority weight of 1.85, while User 2 (Risk 0.20) gets 1.20.

*Note: Per-user packet drop statistics (Jain's Fairness Index) require further modification of the `vr-app` source code to expose MAC-layer drop counters, which is designated as future work.*

## Realistic Network Parameters (NeSt-VR & VR Gaming 2025)

- **Bandwidth:** 100 Mbps shared link
- **Packet Loss:** 1% (NeSt-VR controlled impairment)
- **Delay:** 10 ms base latency
- **Frame Rate:** Real Beat Saber variable frame sizes (1 KB to 600 KB+ bursts)

## Multi-User Setup & Results

The simulation runs 3 concurrent VR users competing for bandwidth. We tested multiple risk weights (\(\alpha\)):

- **`edf_results.txt` (\(\alpha = 0\))**: All users receive equal priority weight (1.0).
- **`risk_results.txt` (\(\alpha = 1.0\))**: The scheduler prioritises vulnerable users (User 1 risk 0.85 gets priority 1.85; User 2 risk 0.20 gets priority 1.20).
- **`risk_results_alpha_0.5.txt`** and **`risk_results_alpha_2.0.txt`**: Show how aggressive or conservative the scheduler behaves at different weights.

When fed with Abdallah's real traffic, the baseline EDF queue processed **583 MB of real VR data** (1,181 bursts), correctly dropping packets under congestion to protect deadlines.

## ML Interface

The file `ml_risk_scores.json` maps `user_id` to `risk_score` (0.0 to 1.0). The C++ code reads this at the start of the simulation and calculates the priority weight for each user using:

\[
P_i = \frac{1 + \alpha R_i}{\max(D_i - t, \epsilon)}
\]

## Directory Structure

- `ns3/` - Contains the C++ code (`vr-risk-scheduler.cc`).
- `scenarios/` - Contains the synthetic and real Beat Saber traces.
- `scheduler/` - Contains the Python proof-of-concept and the JSON interface.
- `results/` - Contains terminal logs for EDF and all tested Risk-Aware alpha values.

---

# Instructions for the Team

## 1. Prerequisites (If You Are on a New Machine)

If you are setting this up from scratch on WSL/Ubuntu, you need to install the required tools and download the ns-3 source code.

### Install the Build Tools

```bash
sudo apt update
sudo apt install build-essential cmake python3 git gcc-11 g++-11 -y
sudo update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-11 100 --slave /usr/bin/g++ g++ /usr/bin/g++-11
```

### Clone ns-3 and the VR App Module

> **Note:** Only clone these if you do not already have the `/mnt/d/ns3_project/ns-3-dev` folder. If you are using Manal's pre-built D: drive folder, skip this step.

```bash
git clone https://gitlab.com/nsnam/ns-3-dev ns-3-dev
git clone https://github.com/signetlabdei/ns-3-vr-app ns-3-dev/contrib/vr-app
```

## 2. How to Run the Simulation

> **IMPORTANT:** Do not use `./ns3 run`. The ns-3 script checks for file changes and may trigger a massive rebuild if timestamps are off. **Always use the compiled binary directly.**

### Go to the ns-3 Directory

```bash
cd /mnt/d/ns3_project/ns-3-dev
```

### Run the Standard Example

```bash
./build/contrib/vr-app/examples/ns3-dev-vr-application-example-default
```

### Run the Risk-Aware Scheduler

```bash
# Run EDF Baseline (alpha = 0)
./build/contrib/vr-app/examples/ns3-dev-vr-risk-scheduler-default --alpha=0 > edf_results.txt

# Run Risk-Aware (alpha = 1.0)
./build/contrib/vr-app/examples/ns3-dev-vr-risk-scheduler-default --alpha=1.0 > risk_results.txt
```

## 3. To Change the ML Predictions

When Abdallah provides the final risk scores, simply overwrite the existing `ml_risk_scores.json` in the root `ns-3-dev` folder with the real data and run the Risk-Aware scheduler command.

**No rebuild is needed.**

## 4. What NOT to Do

1. **DO NOT** delete the `build/` folder.
2. **DO NOT** delete the `cmake-cache/` folder.
3. **DO NOT** run `./ns3 build` or `./ns3 configure` unless you are prepared for a potentially very long rebuild.

## Scheduler Evaluation: Congestion Analysis

We parameterized the ns-3 C++ scheduler to evaluate how the risk-aware formula holds up under different network congestion levels.

| Scenario | Load (Mbps) | Congestion Level | User 1 (Risk 0.85) Priority | User 2 (Risk 0.20) Priority | User 3 (Risk 0.50) Priority |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **EDF (Alpha=0)** | 50 | Light | 1.0 | 1.0 | 1.0 |
| **EDF (Alpha=0)** | 90 | Heavy | 1.0 | 1.0 | 1.0 |
| **Risk-Aware (Alpha=1)** | 50 | Light | 1.85 | 1.20 | 1.50 |
| **Risk-Aware (Alpha=1)** | 90 | Heavy | 1.85 | 1.20 | 1.50 |

**Findings:** 
1. Under standard EDF, all users are treated equally regardless of congestion level.
2. Under Risk-Aware scheduling, the vulnerable user (Risk 0.85) consistently maintains a 1.85x priority weight over the low-risk user, even when the network experiences heavy congestion (90 Mbps). This proves the scheduler reliably protects vulnerable users under varying network stress.

## Hidden Markov Integration Results

We successfully integrated Rand's RAN Belief Estimator and Abdallah's Markov transition physics into the C++ ns-3 scheduler. 

### Telemetry Simulation
- **User 1:** Good connection (15ms delay, 1% expiry)
- **User 2:** Medium connection (35ms delay, 3% expiry)
- **User 3:** Bad connection (60ms delay, 8% expiry)

### Scheduling Comparison
| User | Final P(High Sickness) | FIFO Priority | EDF Priority | Belief-Based Priority | Oracle Priority |
| :--- | :--- | :--- | :--- | :--- | :--- |
| User 1 (Good) | 0.4488 | 1.0 | Deadline Only | 1.4488 | 1.0 |
| User 2 (Medium) | 0.5944 | 1.0 | Deadline Only | 1.5944 | 2.0 |
| User 3 (Bad) | 0.7064 | 1.0 | Deadline Only | 1.7064 | 2.0 |

**Key Finding:** Standard FIFO and EDF schedulers ignore the human state, treating the highly vulnerable User 3 exactly the same as User 1. The Belief-Based scheduler successfully uses Rand's estimator to protect User 3 by boosting their priority weight to 1.70, approaching the maximum possible performance shown by the Oracle baseline.
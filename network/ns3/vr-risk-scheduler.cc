#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/internet-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/applications-module.h"
#include "ns3/traffic-control-module.h"
#include "ns3/bursty-helper.h"
#include <fstream>
#include <map>
#include <iostream>
#include <sstream>
#include <vector>
#include <cmath>
#include <algorithm>

using namespace ns3;

class RANBeliefEstimator {
public:
    double delay_reference_ms;
    std::vector<double> belief; // [Comfortable, Mild, High]
    
    RANBeliefEstimator(double ref_ms) : delay_reference_ms(ref_ms) {
        belief = {0.33, 0.33, 0.34};
    }
    
    void update(double delay_ms, double expiry_ratio) {
        double d = std::min(delay_ms / delay_reference_ms, 1.0);
        double e = expiry_ratio;
        double risk_factor = (0.018 * d) + (0.004 * e);
        
        belief[2] = std::min(belief[2] + risk_factor, 1.0);
        belief[1] = std::min(belief[1] + (risk_factor * 0.5), 1.0 - belief[2]);
        belief[0] = 1.0 - belief[1] - belief[2];
    }
    
    double getRisk() const { return belief[2]; }
};

int main(int argc, char* argv[]) {
    double simTime = 20.0;
    uint32_t numUsers = 3;
    int mode = 2; 
    double trafficLoad = 50.0;
    
    CommandLine cmd(__FILE__);
    cmd.AddValue("mode", "0=FIFO, 1=EDF, 2=Belief, 3=Oracle", mode);
    cmd.AddValue("load", "Traffic load in Mbps", trafficLoad);
    cmd.Parse(argc, argv);

    std::string modeStr = (mode == 0) ? "FIFO" : (mode == 1) ? "EDF" : (mode == 2) ? "Belief" : "Oracle";
    std::cout << "--- Running Simulation: Mode=" << modeStr << ", Load=" << trafficLoad << "Mbps ---" << std::endl;

    NodeContainer users;
    users.Create(numUsers);
    NodeContainer router;
    router.Create(1);

    PointToPointHelper p2p;
    p2p.SetDeviceAttribute("DataRate", StringValue("100Mbps"));
    p2p.SetChannelAttribute("Delay", StringValue("10ms"));

    std::vector<NetDeviceContainer> devices;
    for (uint32_t i = 0; i < numUsers; i++) {
        devices.push_back(p2p.Install(users.Get(i), router.Get(0)));
    }

    InternetStackHelper stack;
    stack.Install(users);
    stack.Install(router);

    Ipv4AddressHelper address;
    for (uint32_t i = 0; i < numUsers; i++) {
        std::ostringstream subnet;
        subnet << "10.1." << (i + 1) << ".0";
        address.SetBase(subnet.str().c_str(), "255.255.255.0");
        address.Assign(devices[i]);
    }

    TrafficControlHelper tch;
    for (uint32_t i = 0; i < numUsers; i++) {
        tch.Uninstall(devices[i].Get(1));
    }
    tch.SetRootQueueDisc("ns3::PfifoFastQueueDisc"); 
    for (uint32_t i = 0; i < numUsers; i++) {
        tch.Install(devices[i].Get(1)); 
    }

    std::vector<RANBeliefEstimator> estimators;
    for (uint32_t i = 0; i < numUsers; i++) {
        estimators.push_back(RANBeliefEstimator(50.0));
    }

    uint16_t port = 50000;
    for (uint32_t i = 0; i < numUsers; i++) {
        Address sinkAddress(InetSocketAddress(Ipv4Address::GetAny(), port));
        PacketSinkHelper sink("ns3::UdpSocketFactory", sinkAddress);
        ApplicationContainer sinkApps = sink.Install(users.Get(i));
        sinkApps.Start(Seconds(0.0));
        sinkApps.Stop(Seconds(simTime));

        BurstyHelper burstyHelper("ns3::UdpSocketFactory",
                                  InetSocketAddress(users.Get(i)->GetObject<Ipv4>()->GetAddress(1,0).GetLocal(), port));
        burstyHelper.SetAttribute("FragmentSize", UintegerValue(1200));
        
        burstyHelper.SetBurstGenerator("ns3::VrBurstGenerator",
                                       "FrameRate", DoubleValue(60.0), 
                                       "TargetDataRate", DataRateValue(DataRate(std::to_string(static_cast<int>(trafficLoad)) + "Mbps")),
                                       "VrAppName", StringValue("VirusPopper")); 

        ApplicationContainer serverApps = burstyHelper.Install(router.Get(0));
        serverApps.Start(Seconds(1.0));
        serverApps.Stop(Seconds(simTime));
    }

        // Simulate telemetry updates every 1 second with USER-SPECIFIC network conditions
    for (int t = 1; t <= static_cast<int>(simTime); t++) {
        for (uint32_t u = 0; u < numUsers; u++) {
            double delay = 10.0;
            double expiry = 0.01;
            
            // User 1 has a GOOD connection (low delay, low expiry)
            if (u == 0) {
                delay = 15.0; 
                expiry = 0.01;
            } 
            // User 2 has a MEDIUM connection
            else if (u == 1) {
                delay = 35.0; 
                expiry = 0.03;
            } 
            // User 3 has a BAD connection (high delay, high expiry)
            else {
                delay = 60.0; 
                expiry = 0.08;
            }
            
            estimators[u].update(delay, expiry);
        }
    }

    Simulator::Stop(Seconds(simTime));
    Simulator::Run();
    Simulator::Destroy();

    std::cout << "\n--- FINAL BELIEF STATES ---" << std::endl;
    for (uint32_t u = 0; u < numUsers; u++) {
        double risk = estimators[u].getRisk();
        std::cout << "User " << (u+1) << " | P(High Sickness): " << risk;
        
        // Apply scheduling logic based on mode
        if (mode == 0) {
            std::cout << " | Priority: 1.0 (FIFO)";
        } else if (mode == 1) {
            std::cout << " | Priority: EDF (Deadline Only)";
        } else if (mode == 2) {
            double priority_weight = 1.0 + risk;
            std::cout << " | Priority Weight: " << priority_weight << " (Belief-Based)";
        } else if (mode == 3) {
            // Oracle uses the true state (we simulate high true state for high risk)
            double true_risk = (risk > 0.5) ? 1.0 : 0.0;
            double priority_weight = 1.0 + true_risk;
            std::cout << " | Priority Weight: " << priority_weight << " (Oracle)";
        }
        std::cout << std::endl;
    }

    std::cout << "\nSimulation finished successfully." << std::endl;
    return 0;
}

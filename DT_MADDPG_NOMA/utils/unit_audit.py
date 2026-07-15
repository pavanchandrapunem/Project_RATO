from configs.config import (
    TASK_CPU_CYCLES_PER_BIT, ASSUMED_SLA_DEADLINES_S,
    UE_CPU_FREQ_MAX_HZ, EDGE_CPU_FREQ_MAX_HZ, CLOUD_CPU_FREQ_HZ,
    BANDWIDTH_HZ, EDGE_CLOUD_RATE_BPS
)


def _latencies(task_mb, destination, cpu_freq_hz, upload_rate_bps):
    task_bytes = task_mb * 1e6
    task_bits = task_bytes * 8.0
    cycles = task_bits * TASK_CPU_CYCLES_PER_BIT
    upload_latency = 0.0 if destination == "local" else task_bits / upload_rate_bps
    execution_latency = cycles / cpu_freq_hz
    backhaul_latency = task_bits / EDGE_CLOUD_RATE_BPS if destination == "cloud" else 0.0
    total_latency = execution_latency if destination == "local" else (
        upload_latency + backhaul_latency + execution_latency
    )
    deadline = ASSUMED_SLA_DEADLINES_S[int(task_mb)]
    return {
        "task_bits": task_bits,
        "required_cpu_cycles": cycles,
        "cpu_frequency_hz": cpu_freq_hz,
        "upload_rate_bps": 0.0 if destination == "local" else upload_rate_bps,
        "upload_latency_s": upload_latency,
        "execution_latency_s": execution_latency,
        "backhaul_latency_s": backhaul_latency,
        "total_latency_s": total_latency,
        "sla_deadline_s": deadline,
        "sla_success": total_latency <= deadline,
    }


def print_unit_audit():
    print("\n  UNIT AUDIT")
    print("  ---------")
    print("  MB to bytes: task_MB * 1e6")
    print("  bytes to bits: bytes * 8")
    print(f"  CPU cycles: bits * {TASK_CPU_CYCLES_PER_BIT} cycles/bit")
    print("  CPU frequency: Hz = cycles/second")
    print("  Transmission rate: bits/second")
    print("  Upload latency: bits / bits_per_second")
    print("  Execution latency: CPU cycles / Hz")
    print("  Edge-cloud latency: task bits / EDGE_CLOUD_RATE_BPS")
    print("  SLA deadline: seconds from ASSUMED_SLA_DEADLINES_S")
    print("  Energy: joules = watts * seconds or capacitance/efficiency model terms")
    print("  Power: watts")
    print("  Representative upload rate for audit: "
          f"{BANDWIDTH_HZ/1e6:.1f} Mbps wireless, "
          f"{EDGE_CLOUD_RATE_BPS/1e6:.1f} Mbps edge-cloud")

    cases = [
        ("local", UE_CPU_FREQ_MAX_HZ, BANDWIDTH_HZ),
        ("associated_edge", EDGE_CPU_FREQ_MAX_HZ, BANDWIDTH_HZ),
        ("collaborative_edge", EDGE_CPU_FREQ_MAX_HZ * 0.75, BANDWIDTH_HZ),
        ("cloud", CLOUD_CPU_FREQ_HZ, BANDWIDTH_HZ),
    ]
    for task_mb in (30, 60):
        print(f"\n  Traced calculations for {task_mb} MB task")
        for destination, cpu_freq, upload_rate in cases:
            vals = _latencies(task_mb, destination, cpu_freq, upload_rate)
            print(f"    {destination}:")
            for key, value in vals.items():
                print(f"      {key}: {value}")

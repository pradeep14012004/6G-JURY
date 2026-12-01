"""
modules/policy_engine.py
Deterministic policy decisions for routine and safety-critical cases.
LLM reasoning is reserved for high-escalation, congested, ambiguous cases,
with a per-device cooldown to prevent repeated calls on every MQTT message.
"""
import time
import numpy as np
from config import (
    QOS_PROFILES, LLM_ESC_THRESHOLD, ANOMALY_SCORE_THRESHOLD,
    ISOLATE_RECOVER_SEC, NETWORK_CAPACITY_MBPS, LLM_COOLDOWN_SEC,
)

LLM_THRESHOLD = LLM_ESC_THRESHOLD
ANOMALY_THRESH = ANOMALY_SCORE_THRESHOLD

_isolated: dict[str, float] = {}
_last_llm_invocation: dict[str, float] = {}


def reset_state() -> None:
    """Reset in-memory policy state (useful for tests and fresh simulations)."""
    _isolated.clear()
    _last_llm_invocation.clear()


def evaluate(
    device_id: str,
    device_type: str,
    priority: int,
    bandwidth: float,
    latency: float,
    predicted_bw: float,
    anomaly_score: float,
    esc_score: float,
    congested: bool,
    total_usage: float,
    network_capacity: float = NETWORK_CAPACITY_MBPS,
    anomaly_detected: bool | None = None,
    emergency: bool = False,
) -> dict:
    profile = QOS_PROFILES.get(device_type, QOS_PROFILES["ICU Monitoring"])
    capacity = network_capacity or NETWORK_CAPACITY_MBPS
    utilization = total_usage / capacity
    is_anomaly = (
        anomaly_detected
        if anomaly_detected is not None
        else anomaly_score > ANOMALY_THRESH
    )

    action = "NO_ACTION"
    severity = "LOW"
    reason = "Normal operation"
    invoke_llm = False
    allocation = {
        "allocated_bandwidth": profile["bandwidth_mbps"],
        "allocated_latency": profile["latency_ms"],
        "priority": profile["priority"],
    }

    # Auto-recovery remains deterministic; it never requires LLM reasoning.
    if device_id in _isolated and not is_anomaly:
        elapsed = time.monotonic() - _isolated[device_id]
        if elapsed > ISOLATE_RECOVER_SEC:
            del _isolated[device_id]
            return {
                "action": "RECOVER_DEVICE",
                "severity": "LOW",
                "reason": f"{device_id} anomaly cleared — restoring normal allocation",
                "invoke_llm": False,
                "allocation": allocation,
            }

    # Emergency handling is deterministic and immediate. LLM latency must not
    # sit in the safety-critical path.
    if emergency or (device_type == "Emergency Ambulance" and bandwidth > 20):
        action = "RESERVE_CAPACITY"
        severity = "CRITICAL"
        reason = "Emergency telemetry — reserving critical capacity using local safety policy"
        allocation = {
            "allocated_bandwidth": 100.0,
            "allocated_latency": 2.0,
            "priority": "Critical",
        }

    # Rule 2: Surgery traffic rising.
    elif device_type == "Remote Surgery" and predicted_bw > bandwidth * 1.15:
        action = "RESERVE_CAPACITY"
        severity = "HIGH"
        reason = f"Surgery traffic rising to {predicted_bw:.1f} Mbps — pre-allocating"
        allocation = {
            "allocated_bandwidth": min(predicted_bw * 1.2, 150.0),
            "allocated_latency": 1.0,
            "priority": "Critical",
        }

    # Rule 3: ICU latency spike.
    elif device_type == "ICU Monitoring" and latency > 5:
        action = "INCREASE_PRIORITY"
        severity = "HIGH"
        reason = f"ICU latency {latency:.1f}ms exceeds 5ms threshold"
        allocation = {
            "allocated_bandwidth": 80.0,
            "allocated_latency": 5.0,
            "priority": "High",
        }

    # Rule 4: Congestion — protect critical traffic by throttling wearables.
    elif congested and device_type == "Wearable Devices":
        action = "THROTTLE"
        severity = "MEDIUM"
        reason = f"Network at {utilization * 100:.0f}% — throttling wearables"
        allocation = {
            "allocated_bandwidth": min(bandwidth * 0.3, 3.0),
            "allocated_latency": 40.0,
            "priority": "Low",
        }

    # Rule 5: Anomaly response is local and deterministic. Detection alone
    # never triggers an LLM request.
    elif is_anomaly:
        _isolated[device_id] = time.monotonic()
        action = "ISOLATE_DEVICE"
        severity = "CRITICAL"
        reason = (
            f"Isolation Forest flagged {device_id} "
            f"(severity={anomaly_score:.3f}) — isolating locally"
        )
        allocation = {
            "allocated_bandwidth": max(profile["bandwidth_mbps"] * 0.2, 1.0),
            "allocated_latency": profile["latency_ms"] * 2,
            "priority": "Low",
        }

    # Selective reasoning: only a high escalation score under congestion and
    # elevated priority is eligible. Normal traffic, ordinary congestion,
    # minor anomalies, and emergency safety actions stay on local policies.
    llm_candidate = (
        not emergency
        and esc_score > LLM_THRESHOLD
        and congested
        and priority >= 6
    )
    now = time.monotonic()
    last_call = _last_llm_invocation.get(device_id, float("-inf"))
    cooldown_elapsed = now - last_call >= LLM_COOLDOWN_SEC

    if llm_candidate and cooldown_elapsed:
        invoke_llm = True
        _last_llm_invocation[device_id] = now
        action = "LLM_ESCALATION"
        severity = "CRITICAL"
        reason = (
            f"High escalation score ({esc_score:.3f}) with congestion "
            f"({utilization * 100:.0f}%) and priority {priority} — "
            "selective LLM reasoning requested"
        )
    elif llm_candidate:
        reason += " — LLM cooldown active; retaining deterministic policy"

    return {
        "action": action,
        "severity": severity,
        "reason": reason,
        "invoke_llm": invoke_llm,
        "allocation": allocation,
    }

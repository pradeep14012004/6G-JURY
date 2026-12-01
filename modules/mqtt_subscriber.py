"""
Closed-loop MQTT subscriber.
Flow: telemetry → LSTM → IsolationForest → PolicyEngine → NetworkManager → control command → device
"""
import json
import threading
import time
from typing import Optional
import joblib
import numpy as np
import paho.mqtt.client as mqtt
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from modules.sim_state          import sim_state
from modules.confidence         import normalise_error, escalation_score
from modules.anomaly_detector   import get_anomaly_score, get_anomaly_label
from modules.predictor          import predict_next
from modules.llm                import invoke_llm_with_status
from modules.resource_allocator import allocate_resources
from modules import policy_engine, network_manager
from modules.storage            import (
    init_db, save_telemetry, save_prediction,
    save_anomaly, save_action, save_llm_call,
)
from modules.preprocessing      import FEATURE_COLS
from config import (
    MQTT_BROKER, MQTT_PORT, MQTT_DEVICE_TOPIC,
    SCALER_PATH, SEQ_LEN, DEFAULT_THRESHOLD,
)

BROKER   = MQTT_BROKER
PORT     = MQTT_PORT
TOPIC    = MQTT_DEVICE_TOPIC

_lstm = None
_iso  = None
_tau  = DEFAULT_THRESHOLD
_traffic_scaler: Optional[MinMaxScaler] = None
_feature_scaler: Optional[MinMaxScaler] = None

REQUIRED = {"device_id", "device_type", "bandwidth", "latency", "packet_loss", "signal_strength"}


def _build_feature_vector(history: list[dict]) -> np.ndarray:
    """Construct the same 17 features used during Isolation Forest training."""
    bw = np.array([s["bandwidth"] for s in history], dtype=float)
    lat = np.array([s["latency"] for s in history], dtype=float)
    pl = np.array([s["packet_loss"] for s in history], dtype=float)

    now = time.localtime()
    traffic = bw
    latency = lat[-1]
    packet_loss = pl[-1]
    bandwidth = bw[-1] * 0.8
    reliability = float(np.clip(100 - packet_loss * 10, 90, 100))
    jitter = latency * 0.1
    hour = float(now.tm_hour)
    day_of_week = float(now.tm_wday)
    is_peak = float(8 <= now.tm_hour <= 20)
    roll6_mean = float(traffic[-6:].mean())
    roll6_std = float(traffic[-6:].std(ddof=1)) if len(traffic) >= 2 else 0.0
    roll12_mean = float(traffic[-12:].mean())
    roll12_std = float(traffic[-12:].std(ddof=1)) if len(traffic) >= 2 else 0.0
    roll24_mean = float(traffic[-24:].mean())
    roll24_std = float(traffic[-24:].std(ddof=1)) if len(traffic) >= 2 else 0.0
    diff1 = float(traffic[-1] - traffic[-2]) if len(traffic) >= 2 else 0.0
    diff2 = (
        float((traffic[-1] - traffic[-2]) - (traffic[-2] - traffic[-3]))
        if len(traffic) >= 3 else 0.0
    )
    return np.array([
        traffic[-1], latency, bandwidth, packet_loss, reliability, jitter,
        hour, day_of_week, is_peak,
        roll6_mean, roll6_std, roll12_mean, roll12_std,
        roll24_mean, roll24_std, diff1, diff2,
    ], dtype=float)


def _process(telemetry: dict):
    did   = telemetry["device_id"]
    dtype = telemetry["device_type"]
    bw    = telemetry["bandwidth"]

    sim_state.update(telemetry)
    save_telemetry(telemetry)

    # Update network manager usage
    network_manager.update_usage(dtype, bw, device_id=did)

    history = sim_state.get_history(did)
    if _iso is None:
        raise RuntimeError("Isolation Forest has not been loaded; start the subscriber first")
    if _feature_scaler is None:
        raise RuntimeError("Isolation Forest feature scaler not loaded")
    x_feat = _build_feature_vector(history)
    x_scaled = _feature_scaler.transform(
        pd.DataFrame([x_feat], columns=FEATURE_COLS)
    )[0]
    a_score = get_anomaly_score(_iso, x_scaled)
    a_label = get_anomaly_label(_iso, x_scaled)
    print(
        f"[ANOMALY TEST] {did} | "
        f"score={a_score:.4f} | "
        f"label={'ANOMALY' if a_label else 'NORMAL'}"
    )

    if len(history) < SEQ_LEN:
        sim_state.update({
            **telemetry,
            "predicted_bw": bw,
            "anomaly_score": round(a_score, 4),
            "anomaly_detected": bool(a_label),
            "escalation_score": 0.0,
            "llm_needed": False,
            "llm_response": None,
            "congested": False,
            "total_network_usage": 0.0,
        })
        if a_label:
            save_anomaly(did, a_score, 0.0)
            sim_state.add_event(f"🔴 ANOMALY {did} (score={a_score:.3f})")
        return

    # ── LSTM prediction ────────────────────────────────────────────────────
    bw_window = np.array([s["bandwidth"] for s in history], dtype=float)
    if _traffic_scaler is None:
        raise RuntimeError("Traffic scaler has not been loaded; start the subscriber first")
    predicted = predict_next(_lstm, bw_window, _traffic_scaler)
    save_prediction(did, predicted, bw)

    norm_err = normalise_error(bw, predicted)
    qos_risk = float(np.clip(telemetry["packet_loss"] * 10, 0, 1))
    esc      = escalation_score(norm_err, a_score, qos_risk)

    if a_label:
        save_anomaly(did, a_score, esc)

    # ── Policy Engine ──────────────────────────────────────────────────────
    congested   = network_manager.is_congested()
    total_usage = network_manager.get_total_usage()

    policy = policy_engine.evaluate(
        device_id=did, device_type=dtype,
        priority=telemetry["priority"],
        bandwidth=bw, latency=telemetry["latency"],
        predicted_bw=predicted,
        anomaly_score=a_score, esc_score=esc,
        congested=congested, total_usage=total_usage,
        anomaly_detected=bool(a_label),
    )
    print(
        f"[POLICY TEST] {did} | "
        f"action={policy['action']} | "
        f"invoke_llm={policy['invoke_llm']}"
    )

    # Explicit emergency escalation for live MQTT telemetry
    emergency = telemetry.get("status") == "EMERGENCY"
    if emergency:
        policy["invoke_llm"] = True
        policy["action"] = "LLM_ESCALATION"
        policy["severity"] = "CRITICAL"
        policy["reason"] = "Live ambulance emergency — Groq reasoning required"

    # ── LLM — only for exceptional cases ──────────────────────────────────
    llm_response = None
    allocation   = policy["allocation"]

    if policy["invoke_llm"]:
        context = {
            "device_type": dtype, "traffic_mbps": bw,
            "predicted_mbps": predicted, "pred_error": norm_err,
            "confidence": float(np.exp(-norm_err)),
            "anomaly_score": a_score, "escalation_score": esc,
            "latency_ms": telemetry["latency"], "bandwidth_mbps": bw,
            "reliability": float(np.clip(1 - telemetry["packet_loss"] * 10, 0, 1) * 100),
            "current_slice": dtype, "qos_score": float(np.clip(1 - qos_risk, 0, 1)),
            "emergency": telemetry["status"] == "EMERGENCY",
        }
        try:
            llm_response, llm_success, llm_error = invoke_llm_with_status(context)

            if llm_success:
                print(f"[GROQ SUCCESS] {did} | {llm_response}")
            else:
                print(f"[GROQ FALLBACK] {did} | {llm_error}")
            allocation   = {
                "allocated_bandwidth": llm_response.get("bandwidth", allocation["allocated_bandwidth"]),
                "allocated_latency":   llm_response.get("latency",   allocation["allocated_latency"]),
                "priority":            llm_response.get("priority",  allocation["priority"]),
            }
            save_llm_call(did, llm_response)
            sim_state.add_event(
                f"🤖 LLM {did} → {llm_response.get('slice','?')} "
                f"BW={allocation['allocated_bandwidth']:.0f}Mbps | {llm_response.get('reason','')}"
            )
        except Exception as e:
            sim_state.add_event(f"⚠️ LLM failed {did}: {e}")

    # ── Send control command back to device ───────────────────────────────
    if policy["action"] not in ("NO_ACTION",):
        network_manager.apply_allocation(did, dtype, allocation, policy["reason"])
        save_action(did, policy["action"], policy["severity"], policy["reason"])
        icon = "🔴" if policy["severity"] == "CRITICAL" else "⚡" if policy["severity"] == "HIGH" else "🟡"
        sim_state.add_event(f"{icon} {policy['action']} on {did} — {policy['reason']}")

    # ── Store enriched state ───────────────────────────────────────────────
    sim_state.update({
        **telemetry,
        "predicted_bw":        round(predicted, 3),
        "anomaly_score":       round(a_score, 4),
        "escalation_score":    round(esc, 4),
        "anomaly_detected":    bool(a_label),
        "llm_needed":          policy["invoke_llm"],
        "llm_response":        llm_response,
        "allocated_bandwidth": allocation["allocated_bandwidth"],
        "allocated_latency":   allocation["allocated_latency"],
        "policy_action":       policy["action"],
        "congested":           congested,
        "total_network_usage": round(total_usage, 1),
    })

    if a_label:
        sim_state.add_event(f"🔴 ANOMALY {did} (score={a_score:.3f})")
    elif esc > _tau and not policy["invoke_llm"]:
        sim_state.add_event(f"⚡ Escalation {did} (esc={esc:.3f})")


def _on_message(client, userdata, msg):
    try:
        data = json.loads(msg.payload.decode())
        if REQUIRED.issubset(data.keys()):
            _process(data)
    except Exception as e:
        print(f"[SUBSCRIBER] Error: {e}")


def start(lstm_model, iso_clf, tau: float = DEFAULT_THRESHOLD):
    global _lstm, _iso, _tau, _traffic_scaler, _feature_scaler
    _lstm, _iso, _tau = lstm_model, iso_clf, tau
    _traffic_scaler = joblib.load(SCALER_PATH)
    _feature_scaler = joblib.load(SCALER_PATH)
    init_db()

    def _run():
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        client.on_message = _on_message
        try:
            client.connect(BROKER, PORT)
            client.subscribe(TOPIC)
            client.loop_forever()
        except Exception as e:
            print(f"[SUBSCRIBER] Could not connect: {e}")

    threading.Thread(target=_run, daemon=True).start()
    print("[SUBSCRIBER] Closed-loop backend started")

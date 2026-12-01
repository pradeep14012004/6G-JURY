# 6G Adaptive Escalation Framework for Healthcare Network Slicing

An AI-driven research prototype for intent-aware healthcare network slicing. The framework combines traffic forecasting, anomaly detection, QoS-aware policy decisions, selective LLM reasoning, and MQTT-based device control.

## Overview

Healthcare workloads have different networking requirements. Remote surgery and emergency ambulance traffic need low latency and high priority, while routine monitoring and wearable telemetry have different resource profiles.

This prototype uses local ML and policy logic for routine conditions and invokes a Groq-hosted LLM for selected exceptional conditions. The recommendation is converted into an allocation/control decision and displayed through a Streamlit dashboard.

> **Research-prototype scope:** the project uses synthetic data and simulated devices. It is not a production 5G/6G controller and has not been validated on a live hospital network or telecom testbed.

## End-to-end architecture

```text
Healthcare IoT device simulator
            |
            v
       MQTT broker
            |
            v
      MQTT subscriber
            |
      +-----+----------------+
      |                      |
      v                      v
 LSTM traffic forecast   Isolation Forest
      |                      |
      +----------+-----------+
                 |
                 v
       Confidence / QoS / policy
                 |
        +--------+---------+
        |                  |
        v                  v
   Local policy       Selective Groq LLM
        |                  |
        +--------+---------+
                 |
                 v
       Resource / network manager
                 |
                 v
       MQTT device control + state
                 |
                 v
        Streamlit / Plotly UI
```

## Main capabilities

- **Traffic forecasting:** LSTM-based next-step traffic prediction using a rolling telemetry history.
- **Anomaly detection:** Isolation Forest classification and anomaly scoring.
- **Adaptive escalation:** routine traffic, ordinary congestion, minor anomalies, and emergency safety actions are handled by deterministic local policies. Groq reasoning is requested only when the escalation score is high under congestion and elevated priority; calls are rate-limited per device.
- **Structured LLM response:** Groq is called through its OpenAI-compatible API and asked for a JSON slice recommendation.
- **Fallback behavior:** a deterministic rule-based recommendation is returned when the LLM call or response parsing fails.
- **QoS-aware allocation:** recommendations include slice, bandwidth, latency, priority, and a reason.
- **Closed-loop simulation:** MQTT telemetry flows from virtual devices to the subscriber; allocation/control commands are sent back to devices.
- **Monitoring dashboard:** Streamlit and Plotly views expose traffic, predictions, anomaly flags, escalation, allocation, and network utilization.

## Healthcare device/workload profiles

The simulator and policy layer include these workload categories:

| Workload | Intended network characteristic |
|---|---|
| Remote Surgery | Very low latency and critical priority |
| ICU Monitoring | High-priority continuous monitoring |
| Emergency Ambulance | Critical, low-latency emergency communication |
| Wearable Devices | Lower-priority distributed telemetry |

The configured network capacity is **500 Mbps** and the congestion ratio is **0.85** (425 Mbps threshold). These are simulation configuration values, not measured 6G network limits.

## LLM response format

The Groq integration requests a JSON object with this shape:

```json
{
  "slice": "URLLC",
  "bandwidth": 200,
  "latency": 8,
  "priority": "Critical",
  "reason": "Short justification for the recommendation."
}
```

The response shown above is an illustrative schema example, not a fixed output. Actual recommendations depend on the telemetry context and model response.

The application includes a status-returning integration function that distinguishes a successful Groq response from a rule-based fallback. A valid API-key format alone does not prove API access; the external request must succeed.

## Dataset and evaluation

The research prototype uses a synthetic healthcare-network dataset. Earlier project evaluation reported:

- **92.7–96.8% traffic prediction accuracy** across evaluated load scenarios.
- **Approximately 5–10% LLM invocation** in the reported selective-escalation experiments.

These are previously reported experimental results, not guaranteed live-demo measurements. Reproduce the experiment and document its split, metric definition, and run configuration before using the numbers as formal benchmark claims. Synthetic data must not be described as real hospital or carrier traffic.

## Technology stack

- Python
- TensorFlow / Keras
- Scikit-learn
- NumPy / Pandas
- Streamlit / Plotly
- MQTT / Paho MQTT / Mosquitto
- Groq API (OpenAI-compatible client)
- pytest

## Repository structure

```text
6G-JURY/
├── app.py
├── config.py
├── requirements.txt
├── modules/
│   ├── anomaly_detector.py
│   ├── confidence.py
│   ├── escalation.py
│   ├── llm.py
│   ├── mqtt_subscriber.py
│   ├── network_manager.py
│   ├── policy_engine.py
│   ├── predictor.py
│   ├── preprocessing.py
│   ├── resource_allocator.py
│   ├── sim_state.py
│   └── storage.py
├── simulator/
├── tests/
├── models/
└── data/
```

Some model/data artifacts may be generated locally or supplied separately; check the repository contents and project setup before running the application.

## Setup

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/pradeep14012004/6G-JURY.git
cd 6G-JURY

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

### 2. Configure Groq

Create a local `.env` file in the repository root:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
```

Keep `.env` private. Never commit API keys, tokens, or other credentials. The application can use its rule-based fallback when Groq is unavailable.

### 3. Start Mosquitto

In Terminal 1:

```bash
mosquitto -v
```

If a broker is already listening on the configured host/port, use that instance rather than starting another one.

### 4. Start the healthcare device simulator

In Terminal 2:

```bash
python -m simulator.publisher
```

### 5. Start the dashboard

In Terminal 3:

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`). The Control Centre starts the MQTT subscriber when the required models are available.

### Optional: inspect MQTT telemetry

In another terminal:

```bash
mosquitto_sub -h localhost -p 1883 -t 'hospital/device/#' -v
```

## Run tests

```bash
python -m pytest -v
```

Use the test result from the current checkout when reporting test status; test counts can change as the project evolves.

## Demonstration checklist

1. Confirm the MQTT broker is listening.
2. Start the simulator and inspect messages on `hospital/device/#`.
3. Start Streamlit and open the Control Centre.
4. Show traffic forecast and measured traffic.
5. Show Isolation Forest classifications and policy actions.
6. Trigger normal traffic, ordinary congestion, a minor anomaly, and a high-escalation congested scenario. Confirm that only the eligible high-escalation case requests LLM reasoning; emergency safety actions remain local.
7. Confirm a successful Groq response separately from fallback status.
8. Show the resulting allocation/control command and the device's subsequent telemetry.

For a credible live demonstration, distinguish **LLM requested**, **Groq response received**, and **network command applied**. They are separate events. A recommendation in the UI does not by itself establish that the device received the command or that QoS improved.

## Metrics to report

Capture fresh values from the actual run rather than copying old screenshots. Useful measurements include:

| Area | Metric |
|---|---|
| Forecasting | Actual vs predicted traffic; clearly defined prediction error/accuracy |
| Anomaly detection | Flagged devices, false positives, and detection latency |
| Escalation | LLM invocation count / total decisions |
| LLM | Success/fallback count and request latency |
| Allocation | Requested vs applied bandwidth and latency |
| Network | Aggregate utilization, congestion events, slice utilization |
| Closed loop | Command delivery and observed post-control telemetry |

Do not describe an anomaly score as a probability unless it has been calibrated as one. Do not describe requested bandwidth as delivered throughput without measuring it.

## Limitations

- The current evaluation is based on synthetic data and simulated healthcare devices.
- Model results depend on the generated dataset, preprocessing, feature compatibility, and evaluation protocol.
- MQTT command publication and simulated device behavior do not demonstrate real network slicing enforcement.
- Groq availability depends on valid credentials, model access, quotas, connectivity, and response parsing.
- The system has not been established as safe or suitable for clinical or emergency-care deployment.

## Future work

- Validate against public and operationally representative network traces.
- Test on a 5G/6G or SDN/NFV research testbed.
- Measure end-to-end control-loop latency and command delivery reliability.
- Add calibrated anomaly scores and fuller precision/recall/F1 evaluation.
- Evaluate resource allocation under concurrent slice contention.
- Add robust model/data versioning, observability, and reproducible experiment scripts.
- Explore edge deployment and multi-domain orchestration.

## Research areas

**6G Networks · Network Slicing · Healthcare IoT · Time-Series Forecasting · Anomaly Detection · QoS-Aware Resource Allocation · LLM-Assisted Networking**

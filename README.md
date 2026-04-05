# 🏥 Integrated Clinical Decision Support System

> An OpenEnv RL environment simulating a real-world hospital system where an AI agent must manage **patient triage**, **ICU resource allocation**, and **treatment adherence** under constrained resources to maximise overall patient outcomes.

---

## 🎯 Problem Motivation

Clinical decision-making in hospitals is a high-stakes, resource-constrained optimisation problem. Emergency departments face constant pressure:

- **Patients arrive dynamically** with varying severity levels
- **Resources are finite** — ICU beds, ventilators, and doctors must be shared
- **Treatment adherence** is imperfect and degrades without intervention
- **Delayed action** leads to patient deterioration and mortality

This environment captures these real-world dynamics in a computationally efficient simulation, enabling RL agents to learn effective triage, resource allocation, and treatment strategies.

---

## 🏗️ Environment Design

The environment models the full patient lifecycle:

```
Arrival → Triage → Resource Allocation → Treatment → Recovery / Deterioration
```

### Architecture

```
┌──────────────────────────────────────────────────┐
│                  OpenEnv API                     │
│          reset() / step() / state()              │
├──────────────────────────────────────────────────┤
│              ClinicalDecisionEnv                 │
│  ┌────────────┐  ┌──────────┐  ┌─────────────┐  │
│  │  Patients   │  │Resources │  │   Dynamics   │  │
│  │  (list)     │  │ ICU/Vent │  │ Recovery /   │  │
│  │  severity   │  │ Doctors  │  │ Deterioration│  │
│  │  adherence  │  │          │  │              │  │
│  └────────────┘  └──────────┘  └─────────────┘  │
├──────────────────────────────────────────────────┤
│        Tasks (Easy / Medium / Hard)              │
├──────────────────────────────────────────────────┤
│       Graders (Survival / Recovery / Wait)       │
└──────────────────────────────────────────────────┘
```

---

## 📊 State / Observation Space

Each observation contains:

| Field | Type | Description |
|-------|------|-------------|
| `patients` | `List[Patient]` | Active patients with full state |
| `resources` | `Resources` | Available ICU beds, ventilators, doctors |
| `time_step` | `int` | Current global time step |
| `reward` | `float` | Reward received this step |
| `done` | `bool` | Whether episode is terminated |
| `message` | `str` | Human-readable feedback |

### Patient State

| Field | Range | Description |
|-------|-------|-------------|
| `severity` | 0–100 | How critically ill the patient is |
| `stability` | improving/stable/critical | Current trend |
| `wait_time` | ≥ 0 | Time steps since arrival |
| `assigned_resource` | icu_bed/ventilator/none | Resource allocation |
| `adherence` | 0–1 | Medication adherence level |
| `recovery_progress` | 0–1 | Progress towards discharge |
| `is_being_treated` | bool | Whether actively treated |

---

## 🎮 Action Space

The agent takes one action per step:

| Action | Target | Effect |
|--------|--------|--------|
| `prioritize` | `patient_id` | Triage/escalate a patient, start treatment |
| `assign_icu` | `patient_id` | Assign an ICU bed (+0.04 recovery/step) |
| `assign_ventilator` | `patient_id` | Assign ventilator (+0.02 recovery/step) |
| `treat` | `patient_id` | Start standard treatment |
| `adjust_adherence` | `patient_id` | Improve medication adherence |
| `monitor` | — | Observe without acting |

---

## 💰 Reward Function

The reward is **dense and continuous**, providing feedback every step:

### Positive Rewards
| Event | Reward |
|-------|--------|
| Stabilising a critical patient | +1.0 |
| Recovery progress (per tick) | +5.0 × Δrecovery |
| Patient fully recovered & discharged | +5.0 |
| ICU assigned to critical patient | +2.5 |
| Treating critical patient | +1.5 – 2.0 |
| Adherence improvement | +3.0 × Δadherence |

### Penalties
| Event | Penalty |
|-------|---------|
| Patient deceased | −10.0 |
| Patient becomes critical | −2.0 |
| Long wait without treatment | −0.3 × (wait/10) |
| Invalid action / no resources | −0.5 to −1.0 |
| Monitoring idly | −0.1 |

---

## 📋 Task Descriptions

### 🟢 Easy
- **3 initial patients**, max 6, 30 steps
- Generous resources (4 ICU, 3 vent, 4 docs)
- Low severity range, slow deterioration
- **Goal**: Stabilise critical patients, demonstrate basic triage

### 🟡 Medium
- **5 initial patients**, max 10, 50 steps
- Balanced resources (4 ICU, 3 vent, 4 docs)
- Moderate severity, 30% arrival rate
- **Goal**: Balance triage + ICU allocation across multiple patients

### 🔴 Hard
- **7 initial patients**, max 15, 80 steps
- Scarce resources (3 ICU, 2 vent, 3 docs)
- High severity, 45% arrival rate
- **Goal**: Dynamic arrivals, long-term adherence optimisation, tough triage

---

## 📈 Grading System

Episodes are scored 0.0–1.0 across four deterministic metrics:

| Metric | Weight | Description |
|--------|--------|-------------|
| **Survival Rate** | 35% | Fraction of resolved patients who survived |
| **Recovery Progress** | 25% | Average recovery across all patients |
| **Wait Time** | 20% | Inverse of average wait time (lower is better) |
| **Resource Efficiency** | 20% | Utilisation in the 60–85% sweet spot |

---

## 🚀 Setup & Run Instructions

### Prerequisites
- Python 3.11+
- pip

### Installation

```bash
cd OpenEnv
pip install -r requirements.txt
```

### Run Inference (Heuristic Baseline)

```bash
python inference.py --task easy --no-llm
python inference.py --task medium --no-llm
python inference.py --task hard --no-llm
```

### Run Inference (LLM Agent)

```bash
export HF_TOKEN="your_huggingface_token"
export API_BASE_URL="https://api-inference.huggingface.co/v1"
export MODEL_NAME="deepseek-ai/DeepSeek-R1"

python inference.py --task medium
```

### Run Server

```bash
python server.py
# Server starts on http://localhost:7860
```

### Docker

```bash
docker build -t clinical-env .
docker run -p 7860:7860 -e TASK_LEVEL=medium clinical-env
```

### API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Health check |
| `POST` | `/reset?task_level=easy` | Reset environment |
| `POST` | `/step` | Execute action (JSON body) |
| `GET` | `/state` | Get episode metadata |

---

## 📊 Baseline Performance (Heuristic Agent)

| Task | Composite | Survival Rate | Recovery | Wait Time | Efficiency |
|------|-----------|---------------|----------|-----------|------------|
| Easy | **0.8080** | 1.0000 | 0.4826 | 0.9083 | 0.7782 |
| Medium | **0.5824** | 1.0000 | 0.1229 | 0.0167 | 0.9918 |
| Hard | **0.4338** | 0.2571 | 0.1148 | 0.5944 | 0.9813 |

*Scores are deterministic (seed=42) and fully reproducible. An LLM or trained RL agent should significantly outperform these baselines, especially on recovery progress and hard-task survival.*

---

## 📁 Project Structure

```
OpenEnv/
├── models.py         # Pydantic models (Action, Observation, State, Patient)
├── env.py            # Core environment logic
├── tasks.py          # Task configurations (easy/medium/hard)
├── graders.py        # Deterministic scoring system
├── server.py         # FastAPI server (OpenEnv API)
├── inference.py      # Inference script (LLM + heuristic agent)
├── openenv.yaml      # OpenEnv manifest
├── requirements.txt  # Python dependencies
├── Dockerfile        # Container deployment
├── .dockerignore     # Docker build exclusions
├── .gitignore        # Git exclusions
└── README.md         # This file
```

---

## 🔬 Technical Details

- **Reproducibility**: All tasks use `seed=42` for deterministic patient generation
- **Compute**: Designed for 2 vCPU / 8GB RAM; episodes complete in seconds
- **Compatibility**: Hugging Face Spaces ready (port 7860)
- **Type Safety**: Full Pydantic v2 models with validation

---

## 📜 License

MIT License

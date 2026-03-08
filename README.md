# EnergyMind ⚡

> Reconstructing every F1 car's hidden battery state — lap by lap, 45 minutes after the chequered flag.

**Status:** Live on 2026 data · Race 1 complete · Race 4 deployment target

---

## The Problem

In 2026, Formula 1 tripled the MGU-K power limit from 120 kW to **350 kW**. Battery management is now a continuous first-order strategic variable — not a binary DRS button, but a persistent hidden dimension that shapes every sector of every lap.

The problem: **that dimension is never broadcast.**

You can watch a race and see that Car A gained 0.4 seconds in Sector 2. You cannot know whether that came from pace, tyres, track position, or a full ERS Override deployment draining the battery for the next 8 laps. Teams know. Fans and analysts don't.

EnergyMind reconstructs it from observable telemetry using a physics-informed Hidden Markov Model, published automatically after every race.

---

## The Counter-Harvest Trap

The core phenomenon this project detects and formalises:

```
Lap N:   Car B deploys at ~30% power
         Observable: +2 km/h speed trap delta  (genuine attack: +8 km/h)
         Car A infers: "opponent is depleted" → switches to harvest mode

Lap N+2: Car B attacks with full battery
         Car A is now harvesting with no reserve to respond
```

This is not speculation — it is a Nash equilibrium of the underlying multi-agent game. Formally characterising it as such is Paper 2's primary contribution.

---

## Pipeline Results — 2026 Australian GP (Race 1, March 8)

All numbers from real FastF1 data, same day as the race.

### Signal Verification

All 5 observable signals confirmed present in 2026 FastF1 telemetry:

| Signal | Field | Status | Note |
|---|---|---|---|
| Speed trap delta | `laps["SpeedST"]` | ✅ | Override signature: +8 km/h genuine |
| Sector time delta | `laps["Sector1/2/3Time"]` | ✅ | All three sectors available |
| Throttle lift count | `telemetry["Throttle"]` | ✅ | 0–100 continuous |
| Gap to car ahead | `telemetry["DistanceToDriverAhead"]` | ✅ | Metres, direct in telemetry |
| Active Aero flag | `telemetry["DRS"]` | ⚠️ | **See note below** |

> **2026 Active Aero finding:** The `DRS` field returns only `0` in 2026 telemetry (confirmed Melbourne Race 1: 630/630 telemetry points = 0). The pre-2026 encoding (0=closed, 8=eligible, 10/14=open) does not apply to the new Active Aero system. Signal 5 is currently reconstructed from speed trap delta and throttle patterns. This is an open data question for the 2026 season — we will revisit after Race 4 when more data is available.

### HMM Results

| Model | States | Log-likelihood | Self-transition | Notes |
|---|---|---|---|---|
| Unconstrained | 6 | 3500.25 | 0.352 | State collapse — Medium/High/Full → Low |
| Physics-constrained | 6 | 3388.87 | 0.720 | **−0.13 nats/obs cost. No state collapse.** |
| 36-state factored | 36 | 3370.19 | 0.490 | Battery × Override × Tyre |

The physics constraints eliminate state collapse at a cost of **0.13 nats per observation** — negligible. This number justifies the constraint design in the paper.

The 36-state self-transition of 0.490 is expected: it is the Kronecker product of three per-dimension matrices (0.72 × 0.85 × 0.80 ≈ 0.49), not a sign of instability.

### Race Result — Melbourne 2026

| Pos | Driver | Team |
|---|---|---|
| 1 | RUS | Mercedes |
| 2 | ANT | Mercedes |
| 3 | LEC | Ferrari |
| 4 | HAM | Ferrari |
| 5 | NOR | McLaren |

Notable: Lewis Hamilton's first race as a Ferrari driver. George Russell wins the 2026 season opener.

---

## Algorithm Stack

### Hidden State

```
State = (Battery B, Override Readiness O, Tyre Thermal T)

B ∈ {Depleted, Critical, Low, Medium, High, Full}     — 6 levels
O ∈ {Outside gap, Within detection gap}                — 2 states  
T ∈ {Cold, Optimal, Degraded}                          — 3 states

Total: 6 × 2 × 3 = 36 states
```

### Physics Transition Constraints

The transition matrix is not freely learned. It is constrained by physics before any data touches it:

- **Self-transition ≥ 0.72** per battery dimension — battery state persists ~3–4 laps minimum
- **Only ±1 transitions allowed** — battery charges and depletes gradually
- **No state skipping** — Depleted → Full in one lap is physically impossible (9 MJ harvest cap)

```
From Full    → 72% Full, 28% High         ✅
From Depleted→ 72% Depleted, 28% Critical ✅
No row is ever zero                       ✅
```

Only the emission parameters (means + covariances) are learned from data. The transition structure is locked.

### Components

| Component | Role | Library |
|---|---|---|
| **36-state HMM** | Infer hidden battery state from 5 signals | `hmmlearn` |
| **Fuel/tyre corrector** | Remove deterministic trends — expose ERS variance | Custom |
| **Gaussian emission model** | Map corrected telemetry → state probabilities | `hmmlearn` (→ `PyTorch` DNN) |
| **DQN over belief state** | Optimal single-agent energy policy | `PyTorch` |
| **POSG + Joint Belief MCTS** | Multi-agent trap detection — Paper 2 contribution | Custom |

---

## The 5 Observable Signals

All fuel/tyre corrected against rolling per-driver per-stint baseline before HMM input.

**Signal 1 — Speed Trap Delta** `laps["SpeedST"]`  
Delta vs stint median. Override signature: genuine +8 km/h, counter-harvest trap +2 km/h. The primary trap detection signal.

**Signal 2 — Sector Time Delta** `laps["Sector1/2/3Time"]`  
Energy deployed = faster sector vs corrected baseline. Three sector deltas compressed into two principal components for the 5-signal model.

**Signal 3 — Throttle Lift Count** `telemetry["Throttle"]`  
Number of drops > 30% per lap. Harvest events appear as throttle lifts in braking zones where a non-harvesting car would stay on power.

**Signal 4 — Gap to Car Ahead** `telemetry["DistanceToDriverAhead"]`  
Override eligibility requires gap < ~250m (~1 second at race pace). Fraction of lap spent in override range is a key state indicator.

**Signal 5 — Active Aero** `telemetry["DRS"]`  
⚠️ Currently returns 0 across all Melbourne data. Reconstructed from Signals 1 + 3 until FastF1 resolves 2026 encoding.

---

## Data Source

**FastF1 only.** All data loads post-session via FastF1's public API.

- No API key required
- Data available ~30–45 minutes after session ends
- Cost: $0
- 2026 confirmed: all core telemetry and timing fields present

> OpenF1 returns HTTP 401 during all live sessions (confirmed March 8 2026: *"Live F1 session in progress. Global API access restricted to authenticated users until session ends."*). EnergyMind does not use OpenF1.

---

## Session Coverage

| Session | Pipeline | Frequency |
|---|---|---|
| FP1, FP3 | Skip | — |
| FP2 | Fuel/tyre β calibration | 21×/season |
| Qualifying | Grid position context only | — |
| **Sprint Race** | **Full HMM + DQN + trap detection** | **6×/season** |
| **Main Race** | **Full HMM + DQN + trap detection** | **21×/season** |

27 full analyses per season. 48 Azure Function calls total — 0.000048% of free tier.

---

## Repository Structure

```
energymind/
├── README.md
├── requirements.txt
└── notebooks/
    └── energymind_pipeline.ipynb     ← full pipeline, run in Colab
```

**The notebook is self-contained.** One file, runs top to bottom in Google Colab, no external imports.

### What the notebook produces

| Section | Output |
|---|---|
| 1–3 | Setup, data load, field verification |
| 4 | Raw signal matrices — all 22 drivers |
| 5 | Fuel/tyre corrected signals + autocorrelation validation |
| 6 | Normalized (N_laps × 5) observation matrices |
| 7 | Physics-constrained 6-state HMM · LL=3388.87 |
| 8 | Viterbi belief states — all drivers |
| 9 | Belief state trajectory plots — top 5 + full grid |
| 10 | Speed trap delta distributions — Melbourne baseline |
| 11 | 36-state factored HMM · LL=3370.19 |
| 12 | DQN single-agent baseline — prototype |
| 13 | Trap detection prototype — speed trap threshold |
| 14 | Race summary JSON — Azure Blob output structure |

---

## Quick Start

```bash
# Open in Colab — click the badge at the top of the notebook
# Or locally:

git clone https://github.com/YOUR_USERNAME/energymind
cd energymind
pip install -r requirements.txt
jupyter notebook notebooks/energymind_pipeline.ipynb
```

Cell 1 installs all dependencies. Cell 4 (telemetry extraction) takes 3–5 minutes on first run.

---

## Research Context

This project is **Paper 2** in the HMM-POMDP F1 series.

**Paper 1** (Kalliopi et al., March 1 2026): *"HMM–POMDP Framework for 2026 Formula 1 Energy Strategy."* 30-state HMM, single-agent POMDP, counter-harvest trap formalised. Published one week before Race 1.

**Paper 2 (this work):** Multi-agent extension. The counter-harvest trap as a Nash equilibrium of a Partially Observable Stochastic Game. Joint belief MCTS outperforming single-agent DQN when opponent plays the trap. Empirical validation on 2026 season data.

Target: JMLR / IEEE Transactions on Neural Networks and Learning Systems.  
arXiv preprint target: Race 6 (May 2026).

### Current vs Paper 2

| Component | Status |
|---|---|
| Data pipeline | ✅ Working — Melbourne confirmed |
| Physics HMM (6-state) | ✅ LL=3388.87 |
| 36-state factored model | ✅ LL=3370.19 |
| DQN single-agent baseline | ✅ Prototype |
| Trap detection | ✅ Prototype |
| POSG formal definition | 🔄 In progress |
| Joint belief MCTS | ⏳ Planned — Race 4 data needed |
| Empirical validation | ⏳ Race 4–8 (April–June 2026) |

---

## Deployment (Target: Race 4, Bahrain)

| Service | Role | Cost |
|---|---|---|
| Vercel | React frontend | Free |
| Azure Functions | Python pipeline | Free tier (1M req/month) |
| Azure Blob Storage | Race analysis JSON | Free tier (5GB) |
| GitHub Actions | Post-race trigger | Free (Education) |
| FastF1 | All race data | Free |

**Total cost: $0.**

---

## Calibration Schedule

| Race | Event | Pipeline status |
|---|---|---|
| R1 Australia | Mar 8 | ✅ Prototype — default β coefficients |
| R2 China | Mar 23 | Sprint weekend — sprint pipeline first test |
| R3 Japan | Apr 6 | Pre-calibration |
| **R4 Bahrain** | **Apr 13** | **✅ First FP2 calibration — production deployment** |

From Race 4 onwards: FP2 long run data fits per-track fuel/tyre β coefficients, replacing the defaults used in Races 1–3.

---

*EnergyMind is an independent research project. Not affiliated with Formula 1, FIA, or any constructor.*

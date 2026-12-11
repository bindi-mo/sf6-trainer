The SA Gauge is the meter at the bottom of the screen that starts filling from 0. Each time it reaches 100% (maximum), the stock count next to the gauge increases by 1, and the gauge itself resets to 0 to begin filling again. The maximum stock is **3**.

Additionally, when the stock is at **3** and the player's health drops to **25% or below**, the gauge flashes yellow and enters **Critical Arts (CA)** state. In this state, the animation and damage of Super Art 3 (SA3) are enhanced.

Internally, the gauge is managed in units of **10,000 per stock** (maximum 3 stocks = 30,000). It increases or decreases based on the "SA Gauge Gain" value set for each move.
At the start of Round 1, the gauge begins at **0** and carries over to subsequent rounds.

---

## 1. Base Gain Values by Move Type (On Hit - Attacker)

Each move's gain is based on the following standards:

| Move Type / Situation | Gain Value (10,000 = 1 Stock) | Gauge Equivalent |
|---|---|---|
| Light Attack (LP / LK) | 300 | 0.03 Stock (3%) |
| Medium Attack (MP / MK) | 500 | 0.05 Stock (5%) |
| Heavy Attack (HP / HK) | 1,000 | 0.10 Stock (10%) |
| Special Move (Single / Total) | ~600 – 1,200 | 0.06 – 0.12 Stock |
| Normal Throw (Normal Hit) | 2,000 | 0.20 Stock (20%) |
| Normal Throw (Punish Counter) | 4,000 | 0.40 Stock (40%) |
| Drive Impact (Wall Splat / Punish Counter, etc.) | ~1,000 – 1,500 | 0.10 – 0.15 Stock |

*Note: For multi-hit moves or combos, the value of each hit is added directly (unlike damage scaling, there is no combo scaling reduction for gauge gain).*

---

## 2. Situational Multipliers (Attacker vs Defender)

Using the move's "Base Gain (On Hit = 100%)" as the baseline, the values for blocked moves or defender gains are calculated at fixed ratios.

### Normal Hit
- **Attacker**: 100%
- **Defender (Hit)**: 70% (e.g., a 1,000 move grants 700 to the defender)

### On Block
- **Attacker**: 50% (e.g., a 1,000 move blocked grants 500 to the attacker)
- **Defender (Blocked)**: 25% (e.g., a 1,000 move blocked grants 250 to the defender)

### Normal Throw Connect
- **Attacker**: 2,000 (4,000 on Punish Counter)
- **Defender**: 1,400 (Fixed at 1,400 even on Punish Counter, not 2,800)

---

## 3. Special Condition Gain/Loss Rules

- **After Successful Just Parry**: Until the counter-attack combo ends, both attacker and defender SA Gauge gain is reduced to **80%**.
- **When Using SA (Super Art)**: Consumes own SA Gauge: **10,000 (SA1) / 20,000 (SA2) / 30,000 (SA3 / CA)**. Additionally, while the SA attack is active (during hit/block), **neither side gains any SA Gauge (gain = 0)**.
- **Whiff / Time Elapsed**: All **0** (no gain).
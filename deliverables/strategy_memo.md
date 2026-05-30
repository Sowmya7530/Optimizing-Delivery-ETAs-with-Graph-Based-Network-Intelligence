# Network Operations Strategy Memo
## Delhivery Logistics — Graph-Based Intelligence Report

**Prepared for:** Head of Network Operations  
**Date:** May 28, 2026  
**Classification:** Confidential — Internal Use Only

---

## Executive Summary

Our analysis of **132,321 shipment trips** across **2,989 facilities** reveals 
that OSRM consistently underestimates delivery times, resulting in an **SLA breach rate of 
94.0%** across the network. By modeling the logistics network as a directed graph 
and applying graph-based intelligence, we identified **5 critical bottleneck hubs** that disproportionately 
contribute to delays and quantified corridor-specific interventions that could **reduce late deliveries 
by an estimated 24%** and **recover ₹2,956,400 in 
revenue at risk**.

Our graph-enhanced ETA model (XGBoost + Node2Vec) achieves a **85.3% reduction 
in prediction error** versus raw OSRM estimates, with **66.9% of predictions falling 
within 15% of actual delivery time** (vs 4.2% for OSRM).

---

## Key Findings

### 1. Network Health Dashboard

| Metric | Value |
|--------|-------|
| Total Trips Analyzed | 132,321 |
| Total Facilities | 2,989 |
| Active Corridors | 2,783 |
| Overall SLA Breach Rate | 94.0% |
| Chronically Delayed Corridors (>20% over OSRM) | 2382 (94.7%) |
| Total Revenue at Risk | ₹12,435,600 |

---

### 2. Top 5 Bottleneck Hubs

These facilities are ranked by a composite score combining network centrality (how many routes pass 
through them), delay exposure (severity of delays on connected corridors), trip volume, and SLA breach 
contribution.

| Rank | Facility | State | Bottleneck Score | Betweenness | SLA Breach Contrib. | Action |
|------|----------|-------|-----------------|-------------|--------------------:|--------|
| 1 | Gurgaon_Bilaspur_HB (Haryana) | Haryana | 0.994 | 0.2076 | 23.3% | **Priority facility upgrade** — capacity expansion + process automation |
| 2 | Bangalore_Nelmngla_H (Karnataka) | Karnataka | 0.659 | 0.1173 | 11.9% | **Parallel route establishment** — reduce dependency via alternate routing |
| 3 | Kolkata_Dankuni_HB (West Bengal) | West Bengal | 0.553 | 0.0621 | 4.4% | **Dwell time reduction** — implement rapid sortation technology |
| 4 | Hyderabad_Shamshbd_H (Telangana) | Telangana | 0.523 | 0.0814 | 6.2% | **Load balancing** — redistribute volume to nearby hubs |
| 5 | Bhiwandi_Mankoli_HB (Maharashtra) | Maharashtra | 0.517 | 0.0341 | 9.9% | **Process audit** — identify and eliminate operational bottlenecks |

> **Why these hubs matter:** These 5 facilities sit at critical junctions in the logistics network. 
> Hub #1 alone has the highest betweenness centrality, meaning it lies on the largest number of 
> shortest delivery paths. Any delay at these facilities cascades across multiple downstream routes.

---

### 3. Corridor-Specific Interventions

#### Worst-Performing Corridors (Median >20% Over OSRM)

| Corridor | Delay Ratio | Trip Volume | Breach Rate | Intervention |
|----------|------------|-------------|-------------|-------------|
| IND212402AAA → IND211002AAB | 31.79x | 65 | 100% | Route-type shift to FTL |
| IND785634AAA → IND785001AAA | 31.20x | 3 | 100% | Add parallel route |
| IND208012AAA → IND209304AAA | 27.20x | 33 | 97% | Time-window optimization |
| IND416606AAA → IND416510AAA | 26.72x | 49 | 100% | Facility upgrade at origin |
| IND842003AAB → IND482002AAA | 23.19x | 4 | 100% | Night dispatch slot |
| IND425405AAA → IND424006AAA | 21.19x | 18 | 100% | Vehicle upgrade (larger capacity) |
| IND743270AAA → IND712311AAA | 15.35x | 5 | 100% | Hub bypass for direct routing |

---

### 4. ETA Prediction Improvement

Our graph-based model significantly outperforms the current OSRM system:

| Model | MAE (min) | RMSE (min) | % Within 15% | R² |
|-------|----------|-----------|--------------|-----|
| OSRM Raw | 127.35 | 209.35 | 4.2% | 0.6029 |
| XGBoost Baseline | 19.96 | 34.99 | 63.9% | 0.9889 |
| XGBoost + Node2Vec | 18.71 | 33.14 | 66.9% | 0.9901 |
| GraphSAGE | 23.15 | 43.61 | 63.9% | 0.9828 |

> **The Graph Advantage:** The XGBoost + Node2Vec model reduces MAE by **85.3%** 
> vs raw OSRM. This improvement comes from the model learning that delivery time depends not just on 
> distance and speed, but on the **structural position** of facilities in the network — hubs with high 
> betweenness centrality systematically cause more delays due to congestion and queue buildup.

---

### 5. FTL vs Carting Recommendations

Our route-type classifier achieves **99.4% accuracy** in predicting 
the optimal route type, using both corridor features and graph position metrics.

**Key insights:**
- **FTL is preferred** for distances >100km, especially during daytime hours when hub congestion is highest
- **Carting is more efficient** for short-haul (<50km) routes where FTL vehicle utilization would be low
- **Source hub centrality matters**: Shipments originating from high-centrality hubs benefit more from FTL 
  (bypasses congestion), while those from peripheral facilities can use Carting efficiently

---

## Revenue Impact Estimation

### If Top 3 Bottleneck Hubs Are Upgraded

| Impact Area | Current | After Upgrade | Improvement |
|------------|---------|--------------|-------------|
| SLA Breach Rate | 94.0% | ~70.2% | -23.8pp |
| Late Deliveries | 124,356 | ~94,792 | -29,564 |
| Revenue at Risk | ₹12,435,600 | ~₹9,479,200 | +₹2,956,400 recovered |

> **Assumption:** 60% of SLA breaches flowing through upgraded hubs are recoverable through 
> infrastructure and process improvements. Revenue at risk estimated at ₹100 per 
> breached shipment.

---

## Recommended Actions — Priority Roadmap

### Immediate (0-3 months)
1. **Deploy graph-enhanced ETA model** to replace OSRM for customer-facing delivery promises
2. **Implement FTL-first policy** for corridors >100km originating from top-5 bottleneck hubs
3. **Establish real-time delay monitoring** dashboard for the top 20 critical corridors

### Short-term (3-6 months)
4. **Upgrade Hub #1** — the highest-centrality facility: expand sortation capacity and add automated 
   scanning to reduce dwell time
5. **Establish parallel routing** for the top 3 most-delayed corridors to reduce single-path dependency
6. **Implement time-of-day dispatch optimization** — shift non-urgent shipments to night windows 
   where delay ratios are lowest

### Medium-term (6-12 months)
7. **Expand graph model** to incorporate real-time traffic, weather, and seasonal volume data
8. **Build automated route-type switching** — ML-backed system that dynamically selects FTL vs Carting 
   per shipment based on live network conditions
9. **Network restructuring** — evaluate adding 2-3 new micro-hubs near bottleneck facilities to 
   distribute load

---

## Appendix: Methodology

- **Data**: 132,321 shipment trips, 2,783 corridors, 2,989 facilities
- **Graph Model**: Directed weighted graph with edges weighted by median delay ratio per corridor
- **Centrality Metrics**: Betweenness centrality, PageRank, clustering coefficient, weighted degree
- **ML Models**: XGBoost baseline, Node2Vec + XGBoost, GraphSAGE (PyTorch Geometric)
- **Evaluation**: MAE, RMSE, MAPE, % predictions within 15% of actual
- **Bottleneck Score**: Composite of betweenness (35%), delay exposure (30%), trip volume (20%), 
  SLA breach rate (15%)

---

*This memo is auto-generated by the Delhivery Graph-Based Network Intelligence System.*

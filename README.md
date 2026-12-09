# Novelty gating for an IMU road-event pipeline

Can a cheap "have I seen this before?" stage in front of RoadSense's event classifier cut how often the classifier runs, without losing road anomalies?

The idea comes from the content-agnostic novelty detection engine of K. R. Viveka et al. (VLSI Symposium 2023). That engine sits between saliency detection and the DNN in a vision pipeline. It passes on only frames with novel content, tracking objects by their mean centre, and cuts DNN activity 177×. RoadSense ([ICEdge 2026](https://github.com/anvaysinkar/RoadSense)) has the same structure on a much smaller node:

| Vision pipeline (VLSI'23) | RoadSense |
|---|---|
| Saliency detection | Loose jerk/heave trigger, K_LOCAL = 2 (453 candidates over 3 drives) |
| DNN | Event-filter random forest (40 trees, keeps an event if P(NONE) < 0.5) |
| Novelty engine, mean-centre tracking | **This study:** a temporal gate, and a GPS map of anomaly centres with mean-centre tracking |

Everything uses the three RoadSense drives (hatchback, sedan, SUV, same urban route in Pune, 100 Hz MPU6050 + 1 Hz GPS). Evaluation is leave-one-vehicle-out, averaged over 5 forest seeds, with RoadSense's tag-matching protocol.

![results](results/novelty_gate.png)

## Findings

**A. Front/rear axle double hits are real, but they are not wasted work.** For candidates with exactly two jerk hits, the hit gap times GPS speed has a median of 2.44 m (hatchback), 2.29 m (sedan) and 2.86 m (SUV). Those are car wheelbases, so most two-hit events are the front and then the rear axle crossing the same feature. The gaps are 280–330 ms (median), and every pair falls inside RoadSense's 1.4 s event window. The classifier already runs once per crossing. My first guess, that axle repeats were causing duplicate classifications, was wrong.

**B. A content-agnostic temporal gate costs too much recall.** Merging candidates that start within H ms of the previous one, and classifying only the first:

| Hold-off | Forest runs | Saved | Tag recall | Class acc. |
|---|---|---|---|---|
| none | 453 | 0% | 0.75 | 0.89 |
| 1.5 s | 388 | 14% | 0.64 | 0.95 |
| 2.5 s | 311 | 31% | 0.55 | 0.96 |

Classifying the strongest candidate in each burst instead of the first helps a little (0.68 at 1.5 s), but the trend holds. Back-to-back candidates on a road are often different features, so time alone is not a good novelty signal here.

**C. A spatial novelty gate across a fleet works.** Each node keeps a small map of anomaly centres from earlier drives: latitude, longitude, count and label, updated as a running mean of position. A candidate within R metres of a known centre skips the forest and takes the centre's label. Averaged over all 6 orders in which the three cars could drive the route:

| Radius | Car on route | Forest runs per drive | Tag recall | Untagged events per drive |
|---|---|---|---|---|
| no map | any | 151 | 0.76 | 26 |
| 20 m | 2nd | 88 (−42%) | 0.90 | 52 |
| 20 m | 3rd | 66 (−56%) | 0.95 | 64 |
| 10 m | 3rd | 102 (−33%) | 0.88 | 45 |

Recall goes up, but so do untagged events, so the fair comparison is against simply loosening the forest. The forest alone at a cut-off of 0.8 gives recall 0.93 at 64 untagged events per drive. The map at 20 m gives 0.95 at the same false-alarm level. So the map does not buy accuracy for free. It lands on, or slightly above, the forest's own recall/false-alarm curve (panel C), **and gets there with 20–56% fewer classifier runs**, depending on the radius and how many cars drove the route before. Some untagged events are real undulations nobody tagged, so false-alarm counts are upper bounds.

## What this means for hardware

- **The map is tiny.** 64 centres × (2 × float32 + uint16 count + uint8 label) is under 1 KB. The distance check can use an equirectangular approximation instead of haversine.
- **Skipping the forest itself saves little energy on this node.** It runs once per event, an estimated 1–2 ms on an ESP32 (not yet measured on the board). The same gate in front of a larger model (a 1D-CNN, or an in-memory-computing macro) saves proportionally more.
- **The bigger win is the radio.** A node that recognises a known centre can send a 2-byte "centre k seen again" instead of a full event record. That is the natural next experiment.
- **Open question:** how should a centre's label be trusted when the cars that built it disagree, and when should a centre expire after a road is repaired?

## Caveats

Three drives on one route, 6 breakers and 24–34 surface tags per drive, 1 Hz GPS. The forest for each drive is trained on the other two, so in part C a later car's model has seen data from the earlier cars' drives (the same protocol as RoadSense). Treat the numbers as preliminary.

## Reproduce

```
./setup_data.sh                 # clones RoadSense at the commit used here
pip install -r requirements.txt
python3 novelty_gate.py         # ~10 s; writes results/summary.txt, results.json, novelty_gate.png
```

Anvay Sinkar, VIT Pune, December 2026

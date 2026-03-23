# Order Book Trade Dataset – Variable Definitions and Construction

## Overview

This dataset contains **trade events for a single stock reconstructed from NASDAQ ITCH data**, along with a **snapshot of the limit order book (LOB) at the moment each trade occurred**.

Each row represents **one executed trade**. In addition to the trade information, the dataset records the **top 5 bid and ask price levels and their queue sizes**, as well as several **derived liquidity and imbalance metrics**.

The order book was reconstructed from ITCH messages by processing:

* order additions
* order cancellations
* order deletions
* order replacements
* order executions

At each trade event, the script records the **current visible order book state** and computes depth-based liquidity metrics.

---

# Data Structure

Each row corresponds to:

**Trade Event + Order Book Snapshot**

```
Trade information
+
Top-of-book liquidity (L1–L5)
+
Derived depth metrics
+
Derived imbalance metrics
```

---

# Trade Event Variables

### `timestamp_ns`

Nanosecond timestamp since midnight.

Extracted from the 6-byte ITCH timestamp field.

Example:

```
34218492384721
```

---

### `time_str`

Human-readable timestamp.

Format:

```
HH:MM:SS.nanoseconds
```

Example:

```
10:34:15.238472100
```

---

### `symbol`

Stock ticker symbol.

Example:

```
AAPL
```

---

### `msg_type`

ITCH message type responsible for the trade.

Possible values:

| Code | Meaning                   |
| ---- | ------------------------- |
| E    | Order Executed            |
| C    | Order Executed With Price |
| P    | Non-displayed Trade       |
| Q    | Cross Trade               |

---

### `trade_price`

Executed trade price in **dollars**.

ITCH prices are integer values scaled by 10,000.
Conversion applied:

```
price_dollars = price_raw / 10000
```

Example:

```
147.70
```

---

### `trade_shares`

Number of shares executed in the trade.

Example:

```
2295
```

---

### `match_number`

Unique identifier assigned by the exchange for the trade.

Used to link executions across messages.

---

### `aggressor_side`

Direction of the aggressive order.

Possible values:

| Value | Meaning                |
| ----- | ---------------------- |
| B     | Buyer initiated trade  |
| S     | Seller initiated trade |

Determination rule:

If a resting **sell order** is executed → aggressor = **buyer**

If a resting **buy order** is executed → aggressor = **seller**

---

### `stock_locate`

Exchange identifier for the stock.

Used internally by NASDAQ ITCH to map symbols.

---

### `order_reference`

Unique identifier of the resting order involved in the trade.

---

# Order Book Snapshot Variables

The dataset records the **top 5 levels of the order book**.

Levels are defined as:

```
L1 = best price
L2 = second best price
...
L5 = fifth best price
```

---

# Bid Side Variables

### `bid_px_i`

Bid price at level `i`.

Units: **dollars**

Example:

```
bid_px_1 = 147.70
bid_px_2 = 145.05
```

---

### `bid_sz_i`

Total shares queued at bid level `i`.

Example:

```
bid_sz_1 = 40
bid_sz_2 = 15
```

These values represent **visible liquidity waiting to buy**.

---

# Ask Side Variables

### `ask_px_i`

Ask price at level `i`.

Example:

```
ask_px_1 = 149.24
```

---

### `ask_sz_i`

Total shares queued at ask level `i`.

Example:

```
ask_sz_1 = 200
```

These represent **visible liquidity waiting to sell**.

---

# Derived Liquidity Metrics (Depth)

Depth measures the **amount of liquidity available in the order book**.

Higher depth generally indicates:

* stronger liquidity
* lower price impact

---

## `depth_l1_avg`

Average queue size at the best bid and ask.

Formula:

```
depth_l1_avg =
(bid_sz_1 + ask_sz_1) / 2
```

Interpretation:

Represents the **liquidity available at the top of the book**.

---

## `bid_depth_l5`

Total liquidity on the **bid side** across the top 5 levels.

```
bid_depth_l5 =
bid_sz_1 +
bid_sz_2 +
bid_sz_3 +
bid_sz_4 +
bid_sz_5
```

---

## `ask_depth_l5`

Total liquidity on the **ask side** across the top 5 levels.

```
ask_depth_l5 =
ask_sz_1 +
ask_sz_2 +
ask_sz_3 +
ask_sz_4 +
ask_sz_5
```

---

## `depth_l5_total`

Total visible liquidity near the spread.

```
depth_l5_total =
bid_depth_l5 + ask_depth_l5
```

This represents the **total shares visible in the top 10 queues**.

---

## `depth_l5_avg`

Average queue size across the top 10 order book levels.

```
depth_l5_avg =
depth_l5_total / 10
```

This measures the **typical size of queues near the spread**.

---

## `bid_depth_l5_weighted`

Weighted bid depth emphasizing prices closer to the spread.

Formula:

```
bid_depth_l5_weighted =
bid_sz_1 +
bid_sz_2 / 2 +
bid_sz_3 / 3 +
bid_sz_4 / 4 +
bid_sz_5 / 5
```

Levels closer to the best price receive **higher weight**.

---

## `ask_depth_l5_weighted`

Weighted depth on the ask side.

```
ask_depth_l5_weighted =
ask_sz_1 +
ask_sz_2 / 2 +
ask_sz_3 / 3 +
ask_sz_4 / 4 +
ask_sz_5 / 5
```

---

## `depth_l5_weighted`

Total weighted liquidity across both sides.

```
depth_l5_weighted =
bid_depth_l5_weighted +
ask_depth_l5_weighted
```

This metric approximates **effective liquidity near the spread**.

---

# Order Book Imbalance Metrics

Imbalance measures **buy pressure vs sell pressure**.

Values range from:

```
-1  (all sell pressure)
0   (balanced)
+1  (all buy pressure)
```

---

## `l1_imbalance`

Imbalance at the best bid/ask.

```
l1_imbalance =
(bid_sz_1 - ask_sz_1) /
(bid_sz_1 + ask_sz_1)
```

Interpretation:

* Positive → stronger buy side
* Negative → stronger sell side

---

## `l5_imbalance`

Imbalance across the top 5 levels.

```
l5_imbalance =
(bid_depth_l5 - ask_depth_l5) /
(bid_depth_l5 + ask_depth_l5)
```

Captures **overall liquidity pressure near the spread**.

---

## `l5_weighted_imbalance`

Weighted imbalance emphasizing levels near the best price.

```
l5_weighted_imbalance =
(bid_depth_l5_weighted - ask_depth_l5_weighted) /
(bid_depth_l5_weighted + ask_depth_l5_weighted)
```

This reflects **short-term directional liquidity pressure**.

---

# Important Notes

### Depth vs Trade Size

Depth metrics represent **liquidity in the order book**, not the size of the trade.

Example:

```
trade_shares = 2000
depth_l5_total = 600
```

This indicates the trade likely **swept multiple levels or interacted with hidden liquidity**.

---

### Snapshot Timing

Order book snapshots are recorded **after the trade execution is applied to the book**.

Therefore the depth variables represent:

```
post-trade liquidity
```

rather than the liquidity that existed **before the trade occurred**.

---

# Typical Uses of This Dataset

These variables are commonly used in:

* market microstructure research
* high-frequency trading models
* order flow imbalance studies
* short-horizon price prediction
* liquidity analysis

Typical predictive features include:

```
depth_l1_avg
depth_l5_weighted
l1_imbalance
l5_imbalance
```

---

# Data Source

Reconstructed from **NASDAQ TotalView-ITCH message feed**.

The order book was rebuilt by processing the following message types:

```
A  Add Order
F  Add Order with MPID
X  Cancel Order
D  Delete Order
U  Replace Order
E  Order Executed
C  Order Executed with Price
P  Non-displayed Trade
Q  Cross Trade
```

These messages allow reconstruction of the **visible limit order book** at each point in time.

---

# Summary

Each dataset row represents:

```
Trade execution
+
Current L1–L5 order book liquidity
+
Derived liquidity and imbalance features
```

This structure allows analysis of how **order book liquidity interacts with trade activity and price movement**.

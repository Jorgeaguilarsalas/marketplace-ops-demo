"""
generate_data.py — synthetic marketplace operations dataset for the demo dashboard.

Generates a realistic multi-city, multi-partner marketplace dataset with patterns
that demonstrate each of the four operating principles when explored:

  1. Two operational mechanisms hidden in one aggregate failure metric
  2. Market-level filter gates (with one "passes-but-deferred" case)
  3. Partner tier classification spanning A/B/C/D with realistic distribution
  4. Quality penalty model with measurable drag on contribution per unit

Output: marketco_data.csv (embedded with the app, ~25K rows)
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

rng = np.random.default_rng(42)
N = 25000

# ---------------------------------------------------------------
# CITY SETUP — each city has a structural profile
# ---------------------------------------------------------------
# Profiles encode: typical volume, average value, channel mix, supply structure
CITIES = {
    "Berlin":     {"weight": 0.18, "avg_value": 85,  "channel_mix": 0.10, "supply_breadth": "high",   "growth_status": "core"},
    "Paris":      {"weight": 0.14, "avg_value": 95,  "channel_mix": 0.55, "supply_breadth": "high",   "growth_status": "core"},
    "Milan":      {"weight": 0.12, "avg_value": 75,  "channel_mix": 0.80, "supply_breadth": "medium", "growth_status": "growth_pick"},
    "Madrid":     {"weight": 0.10, "avg_value": 65,  "channel_mix": 0.35, "supply_breadth": "medium", "growth_status": "remediation"},
    "Barcelona":  {"weight": 0.08, "avg_value": 70,  "channel_mix": 0.40, "supply_breadth": "medium", "growth_status": "core"},
    "London":     {"weight": 0.14, "avg_value": 120, "channel_mix": 0.20, "supply_breadth": "high",   "growth_status": "growth_pick"},
    "Amsterdam":  {"weight": 0.06, "avg_value": 90,  "channel_mix": 0.30, "supply_breadth": "medium", "growth_status": "core"},
    "Rome":       {"weight": 0.06, "avg_value": 70,  "channel_mix": 0.70, "supply_breadth": "medium", "growth_status": "growth_pick"},
    "Lisbon":     {"weight": 0.05, "avg_value": 55,  "channel_mix": 0.45, "supply_breadth": "low",    "growth_status": "deferred"},  # passes gates but fragile
    "Stockholm":  {"weight": 0.03, "avg_value": 110, "channel_mix": 0.25, "supply_breadth": "low",    "growth_status": "concentrated"},  # supply too concentrated
    "Vienna":     {"weight": 0.04, "avg_value": 80,  "channel_mix": 0.30, "supply_breadth": "medium", "growth_status": "core"},
}

# ---------------------------------------------------------------
# PARTNER POOL — generate ~80 partners with realistic tier distribution
# Partners cluster geographically (most partners serve 1-3 cities)
# ---------------------------------------------------------------
PARTNER_ADJECTIVES = ["Northern", "Premier", "Royal", "United", "Express", "Atlas", "Capital", "Continental", "Pacific", "Alpine"]
PARTNER_NOUNS = ["Logistics", "Mobility", "Transport", "Services", "Solutions", "Partners", "Group", "Network", "Operations", "Holdings"]

city_names = list(CITIES.keys())

partners = []
for i in range(80):
    name = f"{rng.choice(PARTNER_ADJECTIVES)} {rng.choice(PARTNER_NOUNS)} {chr(65 + i % 26)}{i:02d}"
    # Tier distribution: 60% A, 25% B, 10% C, 5% D — realistic marketplace shape
    tier_roll = rng.random()
    if tier_roll < 0.60:
        tier_profile = "A"
        base_failure = rng.uniform(0.005, 0.025)
    elif tier_roll < 0.85:
        tier_profile = "B"
        base_failure = rng.uniform(0.030, 0.075)
    elif tier_roll < 0.95:
        tier_profile = "C"
        base_failure = rng.uniform(0.080, 0.140)
    else:
        tier_profile = "D"
        base_failure = rng.uniform(0.150, 0.250)

    # Geographic clustering — partners serve 1-3 cities, weighted by city size
    # Smaller markets (Stockholm, Lisbon) get fewer partners → higher concentration
    city_weights_for_partners = np.array([CITIES[c]["weight"] for c in city_names])
    primary_city = rng.choice(city_names, p=city_weights_for_partners/city_weights_for_partners.sum())
    n_extra_cities = int(rng.choice([0, 1, 2], p=[0.55, 0.35, 0.10]))
    secondary_cities = list(rng.choice([c for c in city_names if c != primary_city], size=n_extra_cities, replace=False)) if n_extra_cities else []
    served_cities = [primary_city] + secondary_cities

    # Within served cities, primary gets dominant share
    if n_extra_cities == 0:
        city_share = {primary_city: 1.0}
    elif n_extra_cities == 1:
        city_share = {primary_city: 0.75, secondary_cities[0]: 0.25}
    else:
        city_share = {primary_city: 0.65, secondary_cities[0]: 0.20, secondary_cities[1]: 0.15}

    partners.append({
        "partner_id": name,
        "true_tier": tier_profile,
        "base_failure_rate": base_failure,
        "size_weight": rng.uniform(0.3, 3.0),
        "served_cities": served_cities,
        "city_share": city_share,
    })

partners_df = pd.DataFrame(partners)

# Build a lookup: city -> list of (partner_idx, weight) for sampling
city_partner_pool = {city: [] for city in city_names}
for idx, p in enumerate(partners):
    for city, share in p["city_share"].items():
        city_partner_pool[city].append((idx, share * p["size_weight"]))

# Verify each city has partners
for city in city_names:
    print(f"  {city}: {len(city_partner_pool[city])} partners available")

# ---------------------------------------------------------------
# RECORD GENERATION
# ---------------------------------------------------------------
records = []
start_date = datetime(2025, 1, 1)
end_date = datetime(2025, 3, 31)
total_days = (end_date - start_date).days

city_weights = np.array([CITIES[c]["weight"] for c in city_names])
city_weights = city_weights / city_weights.sum()

for i in range(N):
    city = rng.choice(city_names, p=city_weights)
    profile = CITIES[city]

    # Date
    day_offset = rng.integers(0, total_days)
    booking_date = start_date + timedelta(days=int(day_offset), hours=int(rng.integers(0, 24)), minutes=int(rng.integers(0, 60)))

    # Lead time (hours between booking and service)
    lead_time_hr = float(rng.gamma(shape=2.0, scale=20.0))
    lead_time_hr = min(lead_time_hr, 168)  # cap at 1 week
    service_date = booking_date + timedelta(hours=lead_time_hr)

    # Channel — partnership vs direct
    is_partnership = rng.random() < profile["channel_mix"]

    # Service type — urban vs intercity (analog to airport vs non-airport)
    is_intercity = rng.random() < (0.65 if is_partnership else 0.45)

    # Partner assignment — from city-specific pool, weighted by size × city share
    pool = city_partner_pool[city]
    pool_indices = [p[0] for p in pool]
    pool_weights = np.array([p[1] for p in pool])
    pool_weights = pool_weights / pool_weights.sum()
    partner_idx = int(rng.choice(pool_indices, p=pool_weights))
    partner_choice = partners[partner_idx]

    # Value — based on city avg + service-type adjustment + noise
    base_value = profile["avg_value"]
    if is_intercity:
        base_value *= 1.4
    value = float(rng.normal(base_value, base_value * 0.18))
    value = max(20, value)

    # Partner payout — value × 65-75% margin to partner
    payout = float(value * rng.uniform(0.62, 0.74))

    # ─── Service outcome generation ───
    # Base failure rate from partner profile
    failure_prob = partner_choice["base_failure_rate"]
    # City effect — concentrated/remediation cities have higher rates
    if profile["growth_status"] == "remediation":
        failure_prob *= 1.8
    elif profile["growth_status"] == "concentrated":
        failure_prob *= 1.3
    # Channel × service-type effect — intercity partnership is hardest (this drives the "principle 1" pattern)
    if is_partnership and is_intercity:
        failure_prob *= 2.5  # partnership intercity = hardest fulfillment
    elif is_intercity:
        failure_prob *= 1.4
    # Short-lead penalty
    if lead_time_hr < 2:
        failure_prob *= 2.0
    elif lead_time_hr < 6:
        failure_prob *= 1.3

    # Decide outcome
    is_failure = rng.random() < failure_prob

    # Late arrival (separate from failure)
    arrival_delta_min = float(rng.normal(-8, 12))  # premium service tends early
    if profile["growth_status"] == "remediation":
        arrival_delta_min += 5
    if is_intercity:
        arrival_delta_min += 2

    # Quality rating (when given)
    has_rating = rng.random() < (0.22 if not is_partnership else 0.04)  # partnership has lower rating coverage
    if has_rating:
        if arrival_delta_min > 10:
            rating = float(rng.choice([3, 4, 4, 4, 5], p=[0.2, 0.3, 0.2, 0.2, 0.1]))
        else:
            rating = float(rng.choice([3, 4, 5], p=[0.05, 0.20, 0.75]))
    else:
        rating = np.nan

    # Service distance (for two-stories pattern)
    if is_failure:
        # 35% of failures have zero distance (customer never appeared)
        # 65% have some distance (partner traveled then aborted)
        if rng.random() < 0.35:
            distance_km = 0.0
        else:
            distance_km = float(rng.uniform(2, 15))
    else:
        # Normal completed services
        if is_intercity:
            distance_km = float(rng.uniform(18, 65))
        else:
            distance_km = float(rng.uniform(3, 18))

    records.append({
        "service_id": f"SVC-{i+1:06d}",
        "booking_date": booking_date,
        "service_date": service_date,
        "lead_time_hr": round(lead_time_hr, 1),
        "city": city,
        "channel": "partnership" if is_partnership else "direct",
        "service_type": "intercity" if is_intercity else "urban",
        "partner_id": partner_choice["partner_id"],
        "service_value": round(value, 2),
        "partner_payout": round(payout, 2),
        "distance_km": round(distance_km, 2),
        "outcome": "failed" if is_failure else "completed",
        "arrival_delta_min": round(arrival_delta_min, 1),
        "customer_rating": rating,
    })

df = pd.DataFrame(records)
print(f"Generated {len(df):,} records")
print(f"Failure rate: {(df['outcome']=='failed').mean()*100:.2f}%")
print(f"Zero-km share of failures: {((df['outcome']=='failed') & (df['distance_km']==0)).sum() / max(1, (df['outcome']=='failed').sum()) * 100:.1f}%")
print(f"Rating coverage: {df['customer_rating'].notna().mean()*100:.1f}%")
print()
print("Failure rate by city:")
print(df.groupby('city').apply(lambda g: (g['outcome']=='failed').mean()*100, include_groups=False).sort_values(ascending=False).round(2).to_string())
print()
print("Partner tier distribution by computed failure rate:")
partner_fail = df.groupby('partner_id').apply(lambda g: (g['outcome']=='failed').mean()*100, include_groups=False)
print(f"  Tier A (<3%):   {(partner_fail < 3).sum()} partners")
print(f"  Tier B (3-8%):  {((partner_fail >= 3) & (partner_fail < 8)).sum()} partners")
print(f"  Tier C (8-15%): {((partner_fail >= 8) & (partner_fail < 15)).sum()} partners")
print(f"  Tier D (>=15%): {(partner_fail >= 15).sum()} partners")

df.to_csv(Path(__file__).parent / "marketco_data.csv", index=False)
print(f"\nSaved to marketco_data.csv ({len(df):,} rows)")

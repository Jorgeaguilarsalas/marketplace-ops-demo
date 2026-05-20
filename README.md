# Marketplace Operations · Demo Dashboard

A portfolio demonstration of four operating principles applied to marketplace, fleet, and key-account operations. Built on synthetic data (MarketCo, a fictional European marketplace with 11 cities, 80 supply partners, 25,000 services).

**Live demo:** [URL once deployed]
**Built by:** Jorge Aguilar · [Portfolio](https://portfolio.j-l-aguilar-salas.workers.dev/) · [LinkedIn](https://www.linkedin.com/in/jorge-aguilar-ops/)

## What it demonstrates

Each tab demonstrates one operating principle through interactive analysis:

1. **Diagnose before levering** — segmentation and root-cause decomposition (one aggregate metric, two operational mechanisms)
2. **Grow with discipline** — market selection through explicit filter gates (with one "passes-but-deferred" case)
3. **Partner accountability** — A/B/C/D tier classification with tier-specific commercial action
4. **Quality economics** — penalty-adjusted contribution per service (Quality Contribution Index)

Each tab carries a "pattern translation" strip making the cross-industry transferability explicit — the same logic applies to fleet operators, key accounts, suppliers, or channel partners.

## Why synthetic data

To live publicly without confidentiality concerns. The dataset is fully generated; the patterns and operational disciplines are based on real work across mobility marketplaces (Wolt, Bolt, Bliq) and fleet SaaS (Nexio Fleet via Salas UG).

## Running locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501`. The dataset is embedded in the repo as `marketco_data.csv` — no upload required.

## Regenerating the synthetic data

If you want to modify the data patterns, edit and run `generate_data.py` from the repo root:

```bash
python generate_data.py
```

This regenerates `marketco_data.csv` with new randomness. The patterns (failure mechanisms, tier distribution, market profiles) are encoded in the generator and survive regeneration.

## Stack

Python · pandas · numpy · Streamlit · Plotly

## Deployment

Deployed on Streamlit Community Cloud. The dataset ships with the repo so there's no file-upload step; visitors land directly on the populated dashboard.

## Get in touch

- [Portfolio](https://portfolio.j-l-aguilar-salas.workers.dev/)
- [LinkedIn](https://www.linkedin.com/in/jorge-aguilar-ops/)
- [aguilarjorge@outlook.com](mailto:aguilarjorge@outlook.com)

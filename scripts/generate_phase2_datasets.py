"""
Phase 2 Test Dataset Generator

Generates 80 test dataset records covering 4 domains:
- business:      sales, revenue, market share
- timeseries:    monthly users, weekly revenue, quarterly climate
- scientific:    experimental conditions, multi-measurement, dose-response
- demographics:  age/education/income, country development indicators

Output format (JSONL):
{
  "id": "ds_001",
  "domain": "business",
  "data": "csv string",
  "requirement": "natural language requirement",
  "metadata": {
    "chart_hint": null,
    "expected_complexity": "medium"
  }
}

Usage:
    python scripts/generate_phase2_datasets.py \
        --output src/data/phase2_test_datasets.jsonl \
        --n-per-domain 20
"""

import argparse
import csv
import io
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional


# ---- Domain templates ----

DOMAIN_TEMPLATES: Dict[str, List[Dict[str, Any]]] = {
    "business": [
        {
            "schema": ["category", "revenue_q1", "revenue_q2", "revenue_q3", "revenue_q4"],
            "categorys": ["Electronics", "Clothing", "Food", "Books", "Sports", "Toys"],
            "requirement_templates": [
                "Compare quarterly revenue trends across product categories",
                "Show which product category has the highest annual revenue",
                "Visualize the seasonal revenue pattern for each category",
                "Identify the best-performing quarter for each product line",
            ],
        },
        {
            "schema": ["region", "sales", "costs", "profit"],
            "regions": ["North", "South", "East", "West", "Central"],
            "requirement_templates": [
                "Compare sales and profit margins across regions",
                "Show the most profitable regions",
                "Visualize cost efficiency by region",
                "Identify regions with highest growth potential",
            ],
        },
        {
            "schema": ["product", "market_share_pct", "growth_rate_pct"],
            "products": ["ProductA", "ProductB", "ProductC", "ProductD", "ProductE"],
            "requirement_templates": [
                "Show market share distribution across products",
                "Compare growth rates among product lines",
                "Highlight products with highest market share",
            ],
        },
    ],
    "timeseries": [
        {
            "schema": ["month", "active_users", "new_users"],
            "months": [
                "Jan", "Feb", "Mar", "Apr", "May", "Jun",
                "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
            ],
            "requirement_templates": [
                "Show the monthly trend of active users over the year",
                "Compare new user acquisition vs total active users",
                "Visualize user growth trajectory across months",
                "Identify seasonal patterns in user engagement",
            ],
        },
        {
            "schema": ["week", "revenue", "expenses"],
            "weeks": [f"W{i}" for i in range(1, 13)],
            "requirement_templates": [
                "Track weekly revenue vs expenses over the quarter",
                "Show profit trend across weeks",
                "Identify weeks with highest expenses relative to revenue",
            ],
        },
        {
            "schema": ["quarter", "temperature_avg", "rainfall_mm"],
            "quarters": [
                "Q1-2023", "Q2-2023", "Q3-2023", "Q4-2023",
                "Q1-2024", "Q2-2024",
            ],
            "requirement_templates": [
                "Show seasonal temperature and rainfall patterns",
                "Compare climate metrics across quarters",
                "Identify the wettest and hottest periods",
            ],
        },
    ],
    "scientific": [
        {
            "schema": ["condition", "mean_score", "std_dev", "n_samples"],
            "conditions": ["Control", "Treatment_A", "Treatment_B", "Treatment_C"],
            "requirement_templates": [
                "Compare the effect of different experimental conditions on the outcome",
                "Show the distribution and variability across conditions",
                "Identify which treatment has highest efficacy",
            ],
        },
        {
            "schema": ["sample_id", "measurement_a", "measurement_b", "measurement_c"],
            "sample_ids": [f"S{i:02d}" for i in range(1, 9)],
            "requirement_templates": [
                "Visualize multi-dimensional measurements across samples",
                "Compare measurement distributions across all samples",
                "Identify outliers in experimental measurements",
            ],
        },
        {
            "schema": ["concentration", "response_rate"],
            "concentrations": [
                "0.1", "0.5", "1.0", "2.0", "5.0", "10.0", "20.0",
            ],
            "requirement_templates": [
                "Show the dose-response relationship",
                "Visualize how response rate changes with concentration",
            ],
        },
    ],
    "demographics": [
        {
            "schema": ["age_group", "population", "education_pct", "income_median"],
            "age_groups": ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"],
            "requirement_templates": [
                "Show the relationship between age group and educational attainment",
                "Compare income levels across different age groups",
                "Visualize demographic distribution and education levels",
                "Identify age groups with highest median income",
            ],
        },
        {
            "schema": ["country", "gdp_per_capita", "life_expectancy", "literacy_rate"],
            "countrys": [
                "CountryA", "CountryB", "CountryC",
                "CountryD", "CountryE", "CountryF",
            ],
            "requirement_templates": [
                "Compare development indicators across countries",
                "Show correlation between GDP and life expectancy",
                "Identify countries with best overall development outcomes",
            ],
        },
    ],
}


def generate_csv_from_template(template: Dict[str, Any], seed: int) -> str:
    """Generate a random CSV string from a domain template."""
    rng = random.Random(seed)
    schema = template["schema"]
    rows: List[List[Any]] = [schema]

    # Resolve categorical values
    first_col = schema[0]
    cat_key: Optional[str] = None
    for candidate in [first_col + "s", first_col.rstrip("_id") + "s", first_col + "_ids"]:
        if candidate in template:
            cat_key = candidate
            break

    categories: List[Any] = (
        template[cat_key] if cat_key else [f"Group_{i}" for i in range(6)]
    )

    for cat in categories:
        row: List[Any] = [cat]
        for col in schema[1:]:
            col_lower = col.lower()
            if "pct" in col_lower or "rate" in col_lower:
                row.append(round(rng.uniform(10.0, 90.0), 1))
            elif "std" in col_lower:
                row.append(round(rng.uniform(0.5, 5.0), 2))
            elif col_lower.startswith("n_") or col_lower.endswith("_id"):
                row.append(rng.randint(20, 500))
            elif "median" in col_lower or "capita" in col_lower:
                row.append(round(rng.uniform(15000.0, 80000.0), 0))
            elif "expectancy" in col_lower:
                row.append(round(rng.uniform(55.0, 85.0), 1))
            elif "population" in col_lower:
                row.append(rng.randint(500_000, 50_000_000))
            elif "temperature" in col_lower:
                row.append(round(rng.uniform(-5.0, 35.0), 1))
            elif "rainfall" in col_lower:
                row.append(round(rng.uniform(20.0, 200.0), 1))
            else:
                row.append(round(rng.uniform(100.0, 10_000.0), 2))
        rows.append(row)

    buf = io.StringIO()
    csv.writer(buf).writerows(rows)
    return buf.getvalue().strip()


def validate_record(record: Dict[str, Any]) -> bool:
    """Validate a dataset record for required fields and parseable CSV."""
    required_keys = {"id", "domain", "data", "requirement"}
    if not required_keys.issubset(record.keys()):
        return False
    try:
        rows = list(csv.reader(io.StringIO(record["data"])))
        return len(rows) >= 2
    except Exception:
        return False


def generate_datasets(n_per_domain: int, output_path: Path) -> None:
    """Generate and validate all datasets, write JSONL output."""
    records: List[Dict[str, Any]] = []
    counter = 1

    for domain, templates in DOMAIN_TEMPLATES.items():
        generated = 0
        attempt = 0
        tpl_idx = 0

        while generated < n_per_domain and attempt < n_per_domain * 10:
            attempt += 1
            tpl = templates[tpl_idx % len(templates)]
            seed = hash(f"{domain}_{tpl_idx}_{attempt}") % (2 ** 31)
            csv_str = generate_csv_from_template(tpl, seed)
            req_list = tpl.get("requirement_templates", ["Visualize this data"])
            requirement = req_list[attempt % len(req_list)]

            record = {
                "id": f"ds_{counter:03d}",
                "domain": domain,
                "data": csv_str,
                "requirement": requirement,
                "metadata": {
                    "chart_hint": None,
                    "expected_complexity": "medium",
                },
            }

            if validate_record(record):
                records.append(record)
                counter += 1
                generated += 1

            tpl_idx += 1

        print(f"  {domain}: {generated}/{n_per_domain} records generated")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Generated {len(records)} total records -> {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Phase 2 test datasets")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("src/data/phase2_test_datasets.jsonl"),
        help="Output JSONL path",
    )
    parser.add_argument(
        "--n-per-domain",
        type=int,
        default=20,
        help="Number of records per domain (default: 20)",
    )
    args = parser.parse_args()
    generate_datasets(args.n_per_domain, args.output)

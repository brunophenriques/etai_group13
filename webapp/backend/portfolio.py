"""Observed commercial activity and deterministic campaign eligibility."""

from collections import defaultdict
import csv
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
import logging
from pathlib import Path
from statistics import median, quantiles

from .customers import normalized

DEMO_DATE = date(2025, 5, 24)
TRAIN = Path(__file__).resolve().parents[2] / "Project_data/train.csv"
CAMPAIGNS = {
    "win-back": ("Win-back", "Review a reactivation offer"),
    "second-purchase": ("Second purchase", "Follow up after the first observed purchase"),
    "retention": ("High-value retention", "Review dedicated account contact"),
}
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ObservedPurchase:
    day: date
    id: str
    zone: str | None
    amount: Decimal | None
    prior_count: int | None
    prior_total: Decimal | None
    tenure: int | None
    returned: bool | None
    line_count: int | None = None

    @classmethod
    def from_row(cls, row):
        def number(name):
            raw = row[name]
            value = Decimal(raw) if raw else None
            if value is not None and not value.is_finite():
                raise ValueError(f"Invalid purchase number: {name}")
            return value

        def count(name):
            value = number(name)
            if value is not None and (value < 0 or value != value.to_integral_value()):
                raise ValueError(f"Invalid purchase count: {name}")
            return int(value) if value is not None else None

        returned = count("repeat_purchase_90d")
        return cls(date.fromisoformat(row["purchase_date"]), row["ID"], row["commercial_zone"] or None,
                   number("Total a Pagar"), count("prior_purchase_count"), number("prior_total_spend"),
                   count("customer_tenure_days"), bool(returned) if returned in (0, 1) else None,
                   count("N_ Detalhes"))


def latest_before_demo(rows):
    return next((row for row in reversed(rows) if row.day < DEMO_DATE), None)


class Portfolio:
    def __init__(self, catalogue, train_path=TRAIN):
        self.catalogue = catalogue
        self.train_path = Path(train_path)
        self.snapshot = None
        self.histories = {}
        self.zones = []
        self.retention_threshold = None
        self.purchases = {}

    def initialize(self):
        if not self.catalogue.available or self.snapshot is not None:
            return
        purchases = defaultdict(list)
        try:
            with self.train_path.open(encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    if not row["purchase_date"]:
                        continue
                    purchases[row["customer_id"]].append(ObservedPurchase.from_row(row))
            snapshot = max(item.day for rows in purchases.values() for item in rows)
        except (OSError, UnicodeError, csv.Error, KeyError, ValueError, ArithmeticError) as error:
            LOGGER.warning("Portfolio activity unavailable (%s)", type(error).__name__)
            return

        zone_recencies = defaultdict(list)
        histories = {}
        for customer in self.catalogue.summaries():
            identifier = customer.customer_id
            rows = purchases.get(identifier)
            if not rows:
                continue
            rows.sort(key=lambda row: (row.day, row.id))
            latest = rows[-1]
            zone = latest.zone
            recency = (snapshot - latest.day).days
            demo_purchase = latest_before_demo(rows)
            demo_recency = (DEMO_DATE - demo_purchase.day).days if demo_purchase else None
            recent = [row.amount for row in rows if (snapshot - row.day).days < 365]
            value = sum(recent, Decimal(0)) if None not in recent else None
            amounts = [row.amount for row in rows]
            total = sum(amounts, Decimal(0)) if None not in amounts else None
            histories[identifier] = {
                "last_purchase": latest.day.isoformat(), "recency_days": recency,
                "demo_recency_days": demo_recency,
                "purchase_count": len(rows), "zone": zone, "value_365d": value,
                "observed_total_spend": total,
                "observed_average_spend": total / len(rows) if total is not None else None,
            }
            if zone is not None:
                zone_recencies[zone].append(recency)

        active = sorted(row["value_365d"] for row in histories.values()
                        if self.retention_population(row) and row["value_365d"] is not None)
        if len(active) > 1:
            self.retention_threshold = quantiles(active, n=4, method="inclusive")[2]
        elif active:
            self.retention_threshold = active[0]
        self.snapshot = snapshot
        self.histories = histories
        self.purchases = {key: tuple(purchases[key]) for key in histories}
        self.zones = [
            {"zone": zone, "customers": len(days), "share": len(days) / len(histories),
             "median_recency_days": median(days) if len(days) >= 5 else None}
            for zone, days in sorted(zone_recencies.items(), key=lambda item: (-len(item[1]), item[0]))
        ]

    def activity(self, customer_id):
        return [
            {"id": row.id, "date": row.day.isoformat(), "amount": row.amount, "zone": row.zone,
             "observed_return": row.returned}
            for row in reversed(self.purchases.get(customer_id, ()))
        ]

    def forecast_reference(self, customer_id):
        """Use only the last recorded order before the demo date as a template."""
        latest = latest_before_demo(self.purchases.get(customer_id, ()))
        if latest is None:
            return None
        amount = latest.amount
        if amount is not None:
            amount = amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP) if amount >= 0 else None
        return {"source_date": latest.day, "purchase_date": DEMO_DATE,
                "amount_paid": amount, "line_count": latest.line_count or None}

    def history_snapshot(self, customer_id, purchase_date):
        """Use raw recorded totals and strictly earlier purchases to build a draft."""
        prior = [row for row in self.purchases.get(customer_id, ()) if row.day < purchase_date]
        history = {"source": "manual_snapshot", "as_of": purchase_date}
        if prior:
            first, last = prior[0], prior[-1]
            elapsed = (purchase_date - last.day).days
            history.update(
                recency_days=elapsed,
                tenure_days=last.tenure + elapsed if last.tenure is not None else None,
                prior_count=last.prior_count + 1 if last.prior_count is not None else None,
                prior_total=last.prior_total + last.amount
                if last.prior_total is not None and last.amount is not None else None,
            )
            for days in (30, 90, 180, 365):
                start = purchase_date - timedelta(days=days)
                if start <= first.day and first.prior_count != 0:
                    continue
                window = [row for row in prior if row.day >= start]
                history[f"count_{days}d"] = len(window)
                history[f"spend_{days}d"] = sum((row.amount for row in window), Decimal(0)) if all(
                    row.amount is not None for row in window) else None
        return {"coverage_through": self.snapshot, "history": history}

    @staticmethod
    def retention_population(row):
        return row["recency_days"] <= 90 and row["purchase_count"] >= 2

    def qualification(self, row, campaign):
        if row is None:
            return None
        days = row["recency_days"]
        if campaign == "win-back" and days > 90:
            return f"Last observed purchase was {days} days before the snapshot."
        if campaign == "second-purchase" and days <= 90 and row["purchase_count"] == 1:
            return f"One observed purchase, {days} days before the snapshot."
        if (campaign == "retention" and self.retention_population(row)
                and self.retention_threshold is not None and row["value_365d"] is not None
                and row["value_365d"] >= self.retention_threshold):
            return f"€{row['value_365d']:,.2f} observed in 365 days and {row['purchase_count']} purchases."
        return None

    def overview(self):
        customers = self.catalogue.summaries()
        regions = defaultdict(list)
        for customer in customers:
            if customer.commercial_region is not None:
                regions[customer.commercial_region]
            row = self.histories.get(customer.customer_id)
            if row:
                regions[customer.commercial_region].append(row)
        territories = [
            {"region": region, "customers": len(rows), "share": len(rows) / len(self.histories) if self.histories else 0,
             "median_recency_days": median(row["recency_days"] for row in rows) if len(rows) >= 5 else None}
            for region, rows in sorted(regions.items(), key=lambda item: (-len(item[1]), item[0] or ""))
        ]
        return {
            "snapshot": self.snapshot.isoformat() if self.snapshot else None,
            "catalogue_total": len(customers),
            "history_total": len(self.histories) if self.snapshot else None,
            "zones": self.zones,
            "regions": territories,
            "retention_threshold_eur": self.retention_threshold,
            "campaigns": [
                {"id": key, "name": name, "action": action,
                 "customers": sum(bool(self.qualification(row, key)) for row in self.histories.values())
                 if self.snapshot else None,
                 "regions": [
                     {"region": region, "customers": count}
                     for region, rows in regions.items()
                     if (count := sum(bool(self.qualification(row, key)) for row in rows))
                 ]}
                for key, (name, action) in CAMPAIGNS.items()
            ],
        }

    def search(self, query, zone, territory, history, campaign, limit, offset,
               sort_by=None, descending=False, forecasts=None):
        needle = normalized(query)
        matches = []
        for customer in self.catalogue.summaries():
            row = self.histories.get(customer.customer_id)
            name = normalized(customer.company_name or "")
            if needle and (customer.customer_id != needle if needle.isascii() and needle.isdecimal()
                           else needle not in name):
                continue
            if territory is not None and (customer.commercial_region or "") != territory:
                continue
            if zone is not None and (row is None or row["zone"] != zone):
                continue
            if (history == "observed" and row is None) or (history == "unobserved" and row is not None):
                continue
            reason = self.qualification(row, campaign)
            if campaign and reason is None:
                continue
            matches.append({**customer.model_dump(), "history": row, "reason": reason})
        if sort_by is not None:
            def sort_value(item):
                if sort_by in {"name", "region"}:
                    text = item["company_name" if sort_by == "name" else "commercial_region"]
                    return normalized(text) if text else None
                forecast = (forecasts or {}).get(item["customer_id"], {})
                if sort_by == "return_decision":
                    return forecast.get("classification", {}).get("decision")
                if sort_by == "forecast_spend":
                    return forecast.get("regression", {}).get("conditional_spend_90d")
                return (item["history"] or {}).get(sort_by)

            ranked = [(sort_value(item), item) for item in matches]
            ranked.sort(key=lambda pair: pair[0] is not None, reverse=True)
            present = sum(value is not None for value, _ in ranked)
            ranked[:present] = sorted(ranked[:present], key=lambda pair: pair[0], reverse=descending)
            matches = [item for _, item in ranked]
        items = matches[offset:offset + limit]
        return {"items": items, "total_matches": len(matches), "limit": limit, "offset": offset,
                "next_offset": offset + limit if offset + limit < len(matches) else None}

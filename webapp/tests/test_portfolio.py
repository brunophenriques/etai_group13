from decimal import Decimal
from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

from webapp.backend.main import create_app
from webapp.backend.portfolio import ObservedPurchase, Portfolio


def test_observed_portfolio_and_campaign_filters(tmp_path):
    with TestClient(create_app(artifact_path=tmp_path / "no-model")) as client:
        overview = client.get("/api/portfolio").json()
        assert overview["snapshot"] == "2025-02-15"
        assert overview["catalogue_total"] == 1143
        assert overview["history_total"] == 607
        zones = overview["zones"]
        assert len(zones) == 5 and sum(z["customers"] for z in zones) == 607
        assert [z["customers"] for z in zones] == [571, 17, 17, 1, 1]
        assert all(z["median_recency_days"] is None for z in zones if z["customers"] < 5)
        regions = overview["regions"]
        assert sum(region["customers"] for region in regions) == 607
        assert len([row for row in regions if row["region"] is not None]) == 37
        assert len([row for row in regions if row["region"] is not None and row["customers"]]) == 32
        assert regions[0]["customers"] == 301
        assert next(row for row in regions if row["region"] is None)["customers"] == 12
        for campaign in overview["campaigns"]:
            assert sum(region["customers"] for region in campaign["regions"]) == campaign["customers"]

        directory = "/api/portfolio/customers"
        first = client.get(directory).json()
        second = client.get(directory, params={"offset": first["next_offset"]}).json()
        assert first["total_matches"] == 1143 and first["next_offset"] == 20
        assert {item["customer_id"] for item in first["items"]}.isdisjoint(
            item["customer_id"] for item in second["items"])
        absent = client.get(directory, params={"history": "unobserved"}).json()
        assert absent["total_matches"] == 536
        assert all(item["history"] is None for item in absent["items"])

        results = client.get(directory, params={"campaign": "win-back", "zone": zones[0]["zone"]}).json()
        assert results["total_matches"] > 0
        for item in results["items"]:
            assert item["history"]["zone"] == zones[0]["zone"]
            assert item["history"]["recency_days"] > 90 and item["reason"]
        item = results["items"][0]
        assert client.get(f'{directory}/{item["customer_id"]}').json()["history"] == item["history"]
        assert client.get(directory, params={"territory": zones[0]["zone"]}).json()["total_matches"] == 0


def test_observed_directory_and_history_endpoint(tmp_path):
    with TestClient(create_app(artifact_path=tmp_path / "no-model")) as client:
        directory = "/api/portfolio/customers"
        customers = []
        for offset in range(0, 607, 50):
            response = client.get(directory, params={"history": "observed", "limit": 50, "offset": offset})
            response.raise_for_status()
            assert response.json()["total_matches"] == 607
            customers.extend(response.json()["items"])
        assert len(customers) == len({row["customer_id"] for row in customers}) == 607
        assert all(row["history"] and "evaluation" not in row for row in customers)
        assert min(row["history"]["demo_recency_days"] for row in customers) == 98
        assert min(row["history"]["recency_days"] for row in customers) == 0
        identifier = customers[0]["customer_id"]
        profile = client.get(f"{directory}/{identifier}").json()
        dates = [purchase["date"] for purchase in profile["purchases"]]
        assert dates == sorted(dates, reverse=True)
        assert len(dates) == profile["history"]["purchase_count"]
        assert dates[0] == profile["history"]["last_purchase"]
        response = client.get(f"{directory}/{identifier}/history", params={"as_of": "2025-05-24"})
        response.raise_for_status()
        snapshot = response.json()
        assert snapshot["coverage_through"] == "2025-02-15"
        assert snapshot["history"]["as_of"] == "2025-05-24"
        assert snapshot["history"]["recency_days"] == (date(2025, 5, 24) - date.fromisoformat(dates[0])).days
        assert profile["history"]["demo_recency_days"] == snapshot["history"]["recency_days"]
        on_first_day = client.get(f"{directory}/{identifier}/history", params={"as_of": dates[-1]}).json()
        assert "recency_days" not in on_first_day["history"]


def test_directory_sorts_before_pagination_and_keeps_stable_ties(tmp_path):
    with TestClient(create_app(artifact_path=tmp_path / "no-model")) as client:
        directory = "/api/portfolio/customers"
        region = client.get("/api/portfolio").json()["regions"][0]["region"]

        def first_two_pages(**params):
            params.update(history="observed", territory=region, limit=50)
            first = client.get(directory, params=params).json()
            next_page = client.get(directory, params={**params, "offset": first["next_offset"]}).json()
            return first["items"] + next_page["items"]

        for key in ("purchase_count", "demo_recency_days", "value_365d"):
            for direction in ("asc", "desc"):
                rows = first_two_pages(sort_by=key, direction=direction)
                ids = [row["customer_id"] for row in rows]
                values = [row["history"][key] for row in rows]
                present = [Decimal(str(value)) for value in values if value is not None]
                expected = sorted(present, reverse=direction == "desc")
                assert len(ids) == len(set(ids)) == 100
                assert [value for value in values if value is None] == values[len(present):]
                assert present == expected
                for a, b in zip(rows, rows[1:]):
                    if a["history"][key] == b["history"][key]:
                        assert int(a["customer_id"]) < int(b["customer_id"])
        assert client.get(directory, params={"sort_by": "invalid"}).status_code == 422


def test_campaign_priority_uses_recorded_spend_before_pagination(tmp_path):
    with TestClient(create_app(artifact_path=tmp_path / "no-model")) as client:
        for campaign, key in [
            ("win-back", "observed_total_spend"),
            ("win-back", "observed_average_spend"),
            ("second-purchase", "observed_total_spend"),
        ]:
            rows = []
            for offset in (0, 3):
                response = client.get("/api/portfolio/customers", params={
                    "campaign": campaign, "sort_by": key, "direction": "desc",
                    "limit": 3, "offset": offset,
                })
                response.raise_for_status()
                rows.extend(response.json()["items"])
            assert len({row["customer_id"] for row in rows}) == 6
            amounts = [Decimal(str(row["history"][key])) for row in rows]
            assert amounts == sorted(amounts, reverse=True)
            top = rows[0]
            profile = client.get(f'/api/portfolio/customers/{top["customer_id"]}').json()
            individual = [Decimal(str(purchase["amount"])) for purchase in profile["purchases"]]
            expected = sum(individual) if key == "observed_total_spend" else sum(individual) / len(individual)
            assert abs(amounts[0] - expected) < Decimal("0.000001")
            if campaign == "second-purchase":
                assert len(individual) == 1


def test_demo_forecast_matches_purchase_lab_and_distinguishes_spend_states(tmp_path):
    directory = "/api/portfolio/customers"
    identifier = "119885"
    date_param = {"as_of": "2025-05-24"}
    with TestClient(create_app()) as client:
        if not client.app.state.classifier.available:
            pytest.skip("Approved classifier unavailable")
        decisions = set()
        first_id = client.get(directory, params={"history": "observed", "limit": 1}).json()["items"][0]["customer_id"]
        for customer_id in (first_id, "104885"):
            profile = client.get(f"{directory}/{customer_id}").json()
            draft = client.get(f"{directory}/{customer_id}/history", params=date_param).json()
            outcome = profile["forecast"]
            assert outcome["status"] == "available"
            assert outcome["reference"] == draft["reference"]
            assert outcome["reference"]["source_date"] == profile["purchases"][0]["date"]
            assert outcome["reference"]["amount_paid"] == profile["purchases"][0]["amount"]
            assert outcome["reference"]["line_count"] > 0
            table = client.get(directory, params={"query": customer_id, "include_forecast": True}).json()
            assert table["items"][0]["forecast"] == outcome
            purchase = {key: value for key, value in outcome["reference"].items() if key != "source_date"}
            result = client.post("/api/predict/combined", json={
                "available_at_purchase": True,
                "customer": {"kind": "returning", "customer_id": customer_id},
                "purchase": purchase, "history": draft["history"],
            })
            result.raise_for_status()
            assert result.json()["classification"] == outcome["classification"]
            assert result.json()["regression"] == outcome["regression"]
            decision = outcome["classification"]["decision"]
            decisions.add(decision)
            assert outcome["regression"]["status"] == (
                ("available" if client.app.state.regressor.available else "unavailable") if decision else "not_applicable"
            )
        assert decisions == {True, False}

        def ranked(key, direction, offset=0):
            return client.get(directory, params={
                "history": "observed", "sort_by": key, "direction": direction,
                "limit": 50, "offset": offset,
            }).json()["items"]

        for direction in ("asc", "desc"):
            decision_page = ranked("return_decision", direction)
            assert all(row["forecast"]["classification"]["decision"] is (direction == "desc")
                       for row in decision_page)
            if client.app.state.regressor.available:
                pages = ranked("forecast_spend", direction) + ranked("forecast_spend", direction, offset=50)
                amounts = [row["forecast"]["regression"]["conditional_spend_90d"] for row in pages]
                assert amounts == sorted(amounts, reverse=direction == "desc")
                assert len({row["customer_id"] for row in pages}) == 100
                assert all(row["forecast"].get("regression", {}).get("conditional_spend_90d") is None
                           for row in ranked("forecast_spend", direction, offset=600))

    with TestClient(create_app(artifact_path=tmp_path / "no-model")) as client:
        profile = client.get(f"{directory}/{identifier}").json()
        assert profile["forecast"]["status"] == "unavailable"
        assert profile["forecast"]["reference"]["line_count"] > 0


def test_history_draft_uses_only_strictly_prior_purchases_and_flags_partial_windows():
    portfolio = Portfolio(None)
    target = date(2025, 5, 24)
    portfolio.snapshot = target
    portfolio.purchases["100"] = (
        ObservedPurchase(target - timedelta(days=95), "a", None, Decimal("20"), 1, Decimal("10"), 10, True),
        ObservedPurchase(target - timedelta(days=30), "b", None, Decimal("40.00000000001"), 2, Decimal("30"), 75, False, 2),
        ObservedPurchase(target, "c", None, Decimal("999"), 3, Decimal("70"), 105, True),
    )
    draft = portfolio.history_snapshot("100", target)["history"]
    assert draft["prior_count"] == 3 and draft["prior_total"] == Decimal("70.00000000001")
    assert draft["recency_days"] == 30 and draft["tenure_days"] == 105
    assert draft["count_30d"] == draft["count_90d"] == 1
    assert draft["spend_30d"] == draft["spend_90d"] == Decimal("40.00000000001")
    reference = portfolio.forecast_reference("100")
    assert reference["source_date"] == target - timedelta(days=30)
    assert reference["amount_paid"] == Decimal("40.00") and reference["line_count"] == 2
    assert "count_180d" not in draft and "spend_365d" not in draft


def test_campaign_boundaries_and_missing_activity(tmp_path):
    portfolio = Portfolio(None)
    portfolio.retention_threshold = Decimal("1000")
    row = {"recency_days": 90, "purchase_count": 1, "value_365d": Decimal("1000")}
    assert portfolio.qualification(row, "second-purchase")
    assert portfolio.qualification(row, "win-back") is None
    assert portfolio.qualification({**row, "recency_days": 91}, "win-back")
    assert portfolio.qualification({**row, "purchase_count": 2}, "retention")
    assert portfolio.qualification({**row, "purchase_count": 2, "value_365d": Decimal("999.99")}, "retention") is None
    assert portfolio.qualification(None, "win-back") is None

    missing = tmp_path / "not-present"
    with TestClient(create_app(artifact_path=missing, portfolio_path=missing)) as client:
        assert client.get("/api/portfolio").json()["snapshot"] is None
        assert client.get("/api/portfolio/customers").json()["total_matches"] == 1143
        assert client.get("/api/portfolio/customers", params={"campaign": "win-back"}).status_code == 503

"""Подготовить единый датасет из сохранённых выгрузок Similarweb и Semrush.

Запуск: python prepare_data.py
Результат: data/processed/websites.json с таблицей сайтов и аудитом полноты.
"""

import hashlib
import json
import math
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
OUTPUT_PATH = DATA_DIR / "processed" / "websites.json"
CHANNELS = [
    "Direct",
    "SearchOrganic",
    "SearchPaid",
    "SocialOrganic",
    "SocialPaid",
    "Referrals",
    "Mail",
    "Affiliate",
    "DisplayAds",
    "GenAi",
]
AGES = [18, 25, 35, 45, 55, 65]


def verify_sources(data_dir):
    """Проверить контрольные суммы выгрузок и соответствие запросов списку сайтов."""
    if not (data_dir / "raw/apify/collection_manifest.json").is_file():
        raise FileNotFoundError(
            "Папка данных не найдена. Её путь задаётся переменной data_dir."
        )
    source_manifest = json.loads(
        (data_dir / "raw/apify/collection_manifest.json").read_text(encoding="utf-8")
    )
    semrush_source = json.loads(
        (data_dir / "raw/apify/semrush_full_source.json").read_text(encoding="utf-8")
    )
    for source in source_manifest + [
        {**semrush_source, "local_file": "semrush_full.json"}
    ]:
        content = (data_dir / "raw/apify" / source["local_file"]).read_bytes()
        assert hashlib.sha256(content).hexdigest() == source["sha256"], source[
            "local_file"
        ]
        assert len(json.loads(content)) == source["records"], source["local_file"]
    requested_sites = pd.read_csv(data_dir / "collection/sites.csv")
    collection_inputs = json.loads(
        (data_dir / "collection/inputs.json").read_text(encoding="utf-8")
    )
    assert [
        url.removeprefix("https://").rstrip("/")
        for batch in collection_inputs["similarweb"]
        for url in batch["input"]["urls"]
    ] == requested_sites.domain.tolist()
    assert collection_inputs["semrush"]["domains"] == requested_sites.domain.tolist()


def domain(value):
    """Нормализовать домен, сохранив различия между самостоятельными сайтами."""
    host = urlsplit(value if "://" in value else "https://" + value).hostname or ""
    return host.lower().removeprefix("www.")


def valid_number(value, low=0, high=np.inf):
    """Проверить тип, конечность и допустимый диапазон числового значения."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and low <= value <= high
    )


def shares(values):
    """Проверить полноту распределения и близость суммы долей к единице."""
    return (
        len(values) > 0
        and all(valid_number(value, 0, 1) for value in values)
        and abs(sum(values) - 1) < 0.005
    )


def read_exports(data_dir):
    """Прочитать ответы поставщиков и проверить уникальность доменов и типов записей."""
    similarweb_records = {}
    for path in sorted(
        (data_dir / "raw/apify").glob("similarweb_batch_[0-9][0-9].json")
    ):
        for row in json.loads(path.read_text(encoding="utf-8")):
            key = (domain(row.get("domain", "")), row.get("type"))
            if key in similarweb_records:
                raise ValueError(f"Повторяющаяся запись источника: {key}")
            similarweb_records[key] = row
    semrush_records = {}
    for row in json.loads(
        (data_dir / "raw/apify/semrush_full.json").read_text(encoding="utf-8")
    ):
        key = domain(row["domain"])
        if key in semrush_records:
            raise ValueError(f"Повторяющийся домен Semrush: {key}")
        semrush_records[key] = row
    return similarweb_records, semrush_records


def assemble(data_dir):
    """Объединить данные по домену и периоду, сохранив причины исключений."""
    similarweb_records, semrush_records = read_exports(data_dir)
    requested = pd.read_csv(data_dir / "collection/sites.csv")
    records, audits = [], []
    for site in requested.itertuples(index=False):
        site_domain = site.domain
        base_record = similarweb_records.get((site_domain, "base_data_raw"), {})
        detailed_record = similarweb_records.get((site_domain, "indepth_raw"), {})
        device_record = semrush_records.get(site_domain, {})
        engagement = base_record.get("Engagments") or {}
        snapshot_date = str(base_record.get("SnapshotDate", ""))[:10]
        similarweb_history = base_record.get("EstimatedMonthlyVisits") or {}
        channels = base_record.get("TrafficSources") or {}
        countries = base_record.get("TopCountryShares") or []
        demographics = detailed_record.get("demographics") or {}
        ages = {
            age_band["minAge"]: age_band.get("value")
            for age_band in demographics.get("ageDistribution") or []
        }
        gender = demographics.get("genderDistribution") or {}
        overview = detailed_record.get("overview") or {}

        def engagement_number(key):
            try:
                return float(engagement[key])
            except (KeyError, TypeError, ValueError):
                return np.nan

        visits, duration, pages, bounce = [
            engagement_number(key)
            for key in ["Visits", "TimeOnSite", "PagePerVisit", "BounceRate"]
        ]
        country_shares = [country_record.get("Value") for country_record in countries]
        geography_valid = (
            len(countries) > 0
            and all(valid_number(value, 0, 1) for value in country_shares)
            and 0 < sum(country_shares) <= 1.00001
        )
        devices = [
            device_record.get("desktop_visits"),
            device_record.get("mobile_visits"),
        ]
        devices_valid = (
            all(valid_number(value) for value in devices)
            and valid_number(device_record.get("visits"), 1)
            and abs(sum(devices) - device_record["visits"]) <= 1
        )
        semrush_history = sorted(
            device_record.get("traffic_by_device_history") or [],
            key=lambda record: record.get("date", ""),
        )
        semrush_history_valid = len(semrush_history) == 6 and all(
            valid_number(record.get("visits"), 1) for record in semrush_history
        )
        identity_ok = bool(base_record and detailed_record) and all(
            domain(record.get("url", "")) == site_domain
            for record in [base_record, detailed_record]
        )
        # Идентификатор измерения определяется по домену сайта.
        same_period = (
            snapshot_date
            == str(detailed_record.get("snapshotDate", ""))[:10]
            == device_record.get("traffic_date")
        )
        audit_row = {
            "domain": site_domain,
            "sampling_group": site.sampling_group,
            "period": snapshot_date,
            "similarweb_base": bool(base_record),
            "similarweb_indepth": bool(detailed_record),
            "semrush_record": bool(device_record),
            "identity_valid": identity_ok,
            "period_matches": same_period and snapshot_date == "2026-10-01",
            "visits_valid": valid_number(visits, 1),
            "behavior_valid": valid_number(duration)
            and valid_number(pages, 1)
            and valid_number(bounce, 0, 1),
            "channels_valid": shares([channels.get(key) for key in CHANNELS]),
            "geography_valid": geography_valid,
            "demography_valid": shares([ages.get(key) for key in AGES])
            and shares([gender.get(key) for key in ["male", "female"]]),
            "devices_valid": devices_valid,
            "sw_history_valid": len(similarweb_history) == 3
            and sorted(similarweb_history) == ["2026-08-01", "2026-09-01", "2026-10-01"]
            and all(valid_number(value, 1) for value in similarweb_history.values()),
            "semrush_history_valid": semrush_history_valid,
            "source_quality_valid": detailed_record.get("isInvalidTrafficData")
            is False,
            "base_indepth_visits_agree": valid_number(
                overview.get("visitsTotalCount"), 1
            )
            and abs(overview["visitsTotalCount"] - visits) <= 1,
        }
        checks = [
            key
            for key in audit_row
            if key.endswith("_valid")
            or key in ["period_matches", "base_indepth_visits_agree"]
        ]
        audit_row["included"] = all(audit_row[key] for key in checks)
        audit_row["exclusion_reason"] = ", ".join(
            key for key in checks if not audit_row[key]
        )
        audits.append(audit_row)
        if not audit_row["included"]:
            continue
        site_record = {
            "domain": site_domain,
            "sampling_group": site.sampling_group,
            "period": snapshot_date,
            "visits": visits,
            "duration_seconds": duration,
            "pages_per_visit": pages,
            "bounce_rate": bounce,
            "desktop_share": devices[0] / device_record["visits"],
            "mobile_share": devices[1] / device_record["visits"],
            "semrush_visits": device_record["visits"],
            "semrush_sw_visits_ratio": device_record["visits"] / visits,
        }
        site_record.update({"channel_" + key: channels[key] for key in CHANNELS})
        site_record.update({"age_" + str(key): ages[key] for key in AGES})
        site_record.update({"gender_" + key: gender[key] for key in ["male", "female"]})
        for month, value in sorted(similarweb_history.items()):
            site_record["sw_visits_" + month[:7]] = value
        for month_record in semrush_history:
            site_record["sem_visits_" + month_record["date"][:7]] = month_record[
                "visits"
            ]
        for country_record in countries:
            site_record["geo_" + country_record["CountryCode"]] = country_record[
                "Value"
            ]
        site_record["geo_OTHER"] = max(0, 1 - sum(country_shares))
        site_record["geo_top1_share"] = max(country_shares)
        site_record["geo_top5_share"] = sum(country_shares)
        records.append(site_record)
    frame = pd.DataFrame(records)
    if len(frame):
        geography_columns = [
            column
            for column in frame
            if column.startswith("geo_")
            and column not in ["geo_top1_share", "geo_top5_share"]
        ]
        # Ноль обозначает отсутствие страны в опубликованной пятёрке.
        # Остальная географическая доля учтена в OTHER.
        frame[geography_columns] = frame[geography_columns].fillna(0)
    return frame, pd.DataFrame(audits)


def test_domains_preserve_distinct_bbc_websites():
    assert domain("https://www.bbc.com/news") == "bbc.com"
    assert domain("bbc.co.uk") != domain("bbc.com")


def test_missing_and_percent_values_are_not_valid_shares():
    assert shares([0.2, 0.8])
    assert not shares([20, 80])
    assert not shares([None, 1])
    assert not shares([0, 0])


def test_join_uses_measured_domain_not_company_parent(data_dir):
    similarweb_records, _ = read_exports(data_dir)
    base_record = similarweb_records[("bbc.com", "base_data_raw")]
    detailed_record = similarweb_records[("bbc.com", "indepth_raw")]
    assert domain(detailed_record["url"]) == "bbc.com"
    assert detailed_record["overview"]["companyParentDomain"] == "bbc.co.uk"
    assert (
        float(base_record["Engagments"]["Visits"])
        == detailed_record["overview"]["visitsTotalCount"]
    )


def test_included_sites_have_every_block(frame, audit):
    assert len(frame) >= 100 and frame.domain.is_unique
    assert not frame.isna().any().any()
    assert set(frame.period) == {"2026-10-01"}
    assert np.allclose(frame[["channel_" + k for k in CHANNELS]].sum(axis=1), 1)
    assert np.allclose(frame[["desktop_share", "mobile_share"]].sum(axis=1), 1)
    assert len(frame) == audit.included.sum()


def main():
    """Проверить источники, объединить записи и записать готовый набор данных."""
    verify_sources(DATA_DIR)
    test_domains_preserve_distinct_bbc_websites()
    test_missing_and_percent_values_are_not_valid_shares()
    test_join_uses_measured_domain_not_company_parent(DATA_DIR)
    frame, audit = assemble(DATA_DIR)
    test_included_sites_have_every_block(frame, audit)

    # Порядок столбцов и точность чисел сохраняются для воспроизводимости расчётов.
    dataset = {
        "websites": frame.to_dict(orient="records"),
        "audit": audit.to_dict(orient="records"),
    }
    content = json.dumps(dataset, ensure_ascii=False, indent=2, allow_nan=False)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(content + "\n", encoding="utf-8")
    print(
        f"Подготовлены данные о {len(frame)} сайтах из {len(audit)}. "
        f"Исключено наблюдений: {int((~audit.included).sum())}."
    )
    print(f"Файл данных: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

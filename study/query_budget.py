"""Apply retained budget proof to study builds and final publication.

Callers hold the collection lock around the ledger read and classification.
The raw cumulative total remains visible. The original paid/unknown byte and
currency limits apply to every row without a verified sandbox exemption.
"""
from pathlib import Path
import sys


def ledger_budget_report(data, config, connection):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline'))
    import budget_evidence
    rows = connection.execute('SELECT job_id,reserved_bytes FROM backfill.budget ORDER BY job_id').fetchall()
    budget = {}
    for identifier, reserved in rows:
        if identifier in budget:
            raise ValueError('Duplicate retained query ledger identity')
        budget[identifier] = reserved
    classification = budget_evidence.classify_reservations(data, budget)
    report = budget_evidence.budget_report(config, budget, {}, classification)
    report['ledger_snapshot_sha256'] = budget_evidence.digest(rows)
    report['accounting_profile'] = 'retained_provider_free_budget_v1'
    return report


def budget_status(report):
    return {
        'budget_reserved_bytes': report['reserved_and_known_billed_bytes'],
        'budget_paid_or_unknown_reserved_bytes': report['paid_or_unknown_reserved_bytes'],
        'budget_provider_verified_free_reserved_bytes': report['provider_verified_free_reserved_bytes'],
        'conservative_query_cost_usd': round(report['conservative_cost_usd_before_free_tier'], 4),
        'query_budget_usd': report['limit_usd'],
    }

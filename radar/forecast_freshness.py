"""Presentation-only UTC dates for the frozen weekly forecasting protocol.

No I/O, fitting, collection or source changes occur here. A current weekly
forecast and the latest available daily data are deliberately separate dates.
"""
from datetime import date, datetime, timedelta, timezone
import math

UTC = timezone.utc


def _utc(value):
    if value is None:
        return None
    try:
        if isinstance(value, datetime):
            parsed = value
        elif isinstance(value, date):
            parsed = datetime.combine(value, datetime.min.time())
        else:
            parsed = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        parsed = parsed.astimezone(UTC)
        # Pandas NaT has datetime methods but cannot form an actual timestamp.
        if not math.isfinite(parsed.timestamp()):
            return None
        return parsed
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def _rows(values):
    if hasattr(values, 'to_dict') and not isinstance(values, dict):
        return values.to_dict(orient='records')
    if isinstance(values, dict):
        return [values]
    return list(values or [])


def _unique_time(rows, name):
    values = {_utc(row.get(name)) for row in rows}
    values.discard(None)
    return next(iter(values)) if len(values) == 1 else None


def latest_time_eligible_week(now):
    """Latest Monday whose full week plus two-day availability lag has elapsed."""
    current = _utc(now)
    if current is None:
        raise ValueError('A valid current UTC timestamp is required')
    shifted = (current - timedelta(days=9)).replace(hour=0, minute=0, second=0, microsecond=0)
    return shifted - timedelta(days=shifted.weekday())


def summarize_forecast(rows, status=None, *, now=None, daily_data_through=None):
    """Accept selected forecast rows or a DataFrame and return safe UI fields.

    Select one model and origin before calling. `primary_reference_as_of` is an
    exclusive daily endpoint in the integrated status. Its `as_of` timestamp is
    the coordinator's evaluation time and must not be treated as data coverage.
    """
    values = _rows(rows)
    status = status or {}
    current = _utc(now or datetime.now(UTC))
    if current is None:
        raise ValueError('A valid current UTC timestamp is required')
    eligible = latest_time_eligible_week(current)
    origin = _unique_time(values, 'week_start')
    cutoff = _unique_time(values, 'feature_cutoff')
    target_start = _unique_time(values, 'target_window_start')
    target_end = _unique_time(values, 'target_window_end_exclusive')
    label_after = _unique_time(values, 'label_available_at')
    generated = [_utc(row.get('generated_at')) for row in values]
    generated = [value for value in generated if value is not None]
    issued = max(generated) if generated else None
    exclusive = _utc(status.get('primary_reference_as_of'))
    if exclusive is None and (status.get('profile') == 'validated_primary'
            or status.get('publication_status') == 'validated_primary'):
        exclusive = _utc(status.get('as_of'))
    supplied_daily = _utc(daily_data_through)
    through = supplied_daily.date() if supplied_daily else (
        (exclusive - timedelta(days=1)).date() if exclusive else None)
    protocol_ok = bool(origin is not None
        and cutoff == origin + timedelta(days=9)
        and target_start == origin + timedelta(days=14)
        and target_end == origin + timedelta(days=70)
        and label_after == origin + timedelta(days=72))
    freshness = 'unknown'
    lag_weeks = None
    if protocol_ok:
        lag_weeks = int((eligible - origin).days // 7)
        freshness = ('latest_time_eligible_week' if lag_weeks == 0 else
                     'behind_time_eligible_week' if lag_weeks > 0 else 'origin_not_yet_eligible')
    iso = lambda value: value.isoformat() if value is not None else None
    return {
        'timezone': 'UTC', 'evaluated_at': current.isoformat(),
        'forecast_week': origin.date().isoformat() if origin else None,
        'weekly_inputs_from': origin.date().isoformat() if origin else None,
        'weekly_inputs_through': (origin + timedelta(days=6)).date().isoformat() if origin else None,
        'feature_cutoff': iso(cutoff), 'forecast_issued_at': iso(issued),
        'target_window_start': target_start.date().isoformat() if target_start else None,
        'target_window_end_inclusive': (target_end - timedelta(days=1)).date().isoformat() if target_end else None,
        'outcome_label_available_after': iso(label_after),
        'outcome_window_complete_by_clock': target_end <= current if target_end else None,
        'daily_data_through': through.isoformat() if through else None,
        'primary_data_endpoint_exclusive': iso(exclusive),
        'latest_time_eligible_week': eligible.date().isoformat(),
        'next_time_eligible_week': (eligible + timedelta(days=7)).date().isoformat(),
        'next_week_available_after': (eligible + timedelta(days=16)).isoformat(),
        'weekly_forecast_freshness': freshness, 'origin_lag_weeks': lag_weeks,
        'protocol_dates_valid': protocol_ok,
        'availability_lag_days': 2,
        'availability_assumption': 'Two-day source availability lag, not a guarantee of provider settlement',
        'daily_data_is_model_input': False,
    }

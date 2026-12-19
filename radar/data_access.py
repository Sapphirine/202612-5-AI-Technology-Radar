"""Read-only, hash-bound access to compact, immutable Radar application bundles.

No source path in manifest metadata is opened. No collection, model fitting,
network access, database writes or live-health reads occur in this module.
"""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re

MANIFEST_NAME = 'bundle_manifest.json'
MAX_FILE_BYTES = 256 * 1024**2
MAX_TOTAL_BYTES = 512 * 1024**2
MAX_JSON_BYTES = 16 * 1024**2
MAX_COLUMNS = 512
MAX_ROWS = 5_000_000
MAX_PANEL_ROWS = 10_000
MAX_PREDICTION_ROWS = 100_000
FRAME_NAMES = ('full_scope_weekly.parquet', 'weekly_dimension_composition.parquet',
               'weekly_features.parquet', 'predictions.parquet', 'latest_forecasts.parquet')
JSON_NAMES = {'metrics.json', 'study_status.json', 'data_quality.json', 'source_coverage.json',
              'model_config.json', 'pipeline_health.json', 'integrated_quality.json',
              'tools.study.json', 'data_dictionary.json', 'model_metadata.json', 'forecast_status.json',
              'source_quality.json', 'download_dimension_quality.json', 'model_status.json',
              'model_manifest.json', 'folds.json', 'selection.json', 'feature_groups.json',
              'protocol.json','model_provenance.json'}
JSON_LIST_NAMES = {'folds.json','selection.json'}
CSV_NAMES = {'supplementary_star_api_calendar.csv', 'supplementary_depsdev_current.csv','metrics.csv'}
ALLOWED_FILES = set(FRAME_NAMES) | JSON_NAMES | CSV_NAMES | {'model_features.parquet'}


class SnapshotValidationError(ValueError):
    """The requested bundle cannot be read as one validated immutable snapshot."""


def _fail(message):
    raise SnapshotValidationError(message)


def _positive(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _json(data, name):
    def pairs(items):
        out = {}
        for key, value in items:
            if key in out:
                _fail('Duplicate JSON key in ' + name)
            out[key] = value
        return out
    try:
        result = json.loads(data.decode('utf-8'), object_pairs_hook=pairs)
    except (UnicodeError, json.JSONDecodeError) as error:
        _fail('Invalid JSON in ' + name + ': ' + type(error).__name__)
    if not isinstance(result, dict) and not (name in JSON_LIST_NAMES and isinstance(result,list)):
        _fail('Expected a JSON object in ' + name)
    return result


def resolve_snapshot(path):
    """Resolve a latest symlink once; all later reads use this pinned directory."""
    try:
        root = Path(path).expanduser().resolve(strict=True)
    except (OSError, RuntimeError) as error:
        _fail('Snapshot path is unavailable: ' + type(error).__name__)
    if not root.is_dir():
        _fail('Snapshot path is not a directory')
    return root


def _contained(root, relative):
    if not isinstance(relative, str) or '\\' in relative or '\x00' in relative:
        _fail('Invalid bundle path')
    parts = PurePosixPath(relative)
    if parts.is_absolute() or not parts.parts or any(p in {'.', '..'} for p in relative.split('/')):
        _fail('Bundle path traversal is forbidden')
    if str(parts) != relative:
        _fail('Bundle paths must be canonical relative paths')
    try:
        target = (root / relative).resolve(strict=True)
    except (OSError, RuntimeError):
        _fail('Missing bound bundle file: ' + relative)
    if not target.is_relative_to(root) or not target.is_file():
        _fail('Bundle file escapes snapshot directory: ' + relative)
    return target


def _signature(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _read_bound_bytes(root, name, receipt):
    path = _contained(root, name)
    before = _signature(path)
    if before[2] != receipt['bytes']:
        _fail('Bound file size mismatch: ' + name)
    with path.open('rb') as stream:
        data = stream.read(receipt['bytes'] + 1)
    if _signature(path) != before or len(data) != receipt['bytes']:
        _fail('Bound file changed while reading: ' + name)
    if hashlib.sha256(data).hexdigest() != receipt['sha256']:
        _fail('Bound file hash mismatch: ' + name)
    return data, before


def _date_column(frame, name, required=True):
    import pandas as pd
    if name not in frame:
        if required:
            _fail('Missing date column: ' + name)
        return None
    try:
        values = pd.to_datetime(frame[name], utc=True, errors='raise')
    except (ValueError, TypeError, OverflowError):
        _fail('Invalid dates in ' + name)
    if values.isna().any():
        _fail('Missing dates in ' + name)
    return values


def _cohort_keys(frame, name, tools, *, unique=True):
    if not {'tool_id', 'week_start'} <= set(frame):
        _fail('Missing tool/week columns in ' + name)
    if frame.tool_id.isna().any() or not frame.tool_id.map(lambda v: isinstance(v, str)).all():
        _fail('Invalid tool identifiers in ' + name)
    if not set(frame.tool_id) <= set(tools):
        _fail('Unexpected tool in ' + name)
    weeks = _date_column(frame, 'week_start')
    if (weeks.dt.day_of_week.ne(0) | weeks.ne(weeks.dt.normalize())).any():
        _fail('Week anchors must be Monday UTC midnight in ' + name)
    keys = frame[['tool_id']].copy()
    keys['week_start'] = weeks
    if unique and keys.duplicated().any():
        _fail('Duplicate tool/week keys in ' + name)
    return keys


def _read_parquet(data, name):
    try:
        import pyarrow.parquet as pq
        table = pq.ParquetFile(io.BytesIO(data))
        limit = (MAX_ROWS if name == 'weekly_dimension_composition.parquet' else
                 MAX_PREDICTION_ROWS if name in {'predictions.parquet','latest_forecasts.parquet'} else MAX_PANEL_ROWS)
        if table.metadata.num_rows > limit or len(table.schema_arrow.names) > MAX_COLUMNS:
            _fail('Parquet row/column guard exceeded: ' + name)
        if len(set(table.schema_arrow.names)) != len(table.schema_arrow.names):
            _fail('Duplicate Parquet column names: ' + name)
        if name == 'weekly_dimension_composition.parquet':
            required = {'tool_id','week_start','dimension','dimension_value','dimension_unknown','downloads'}
            if not required <= set(table.schema_arrow.names):
                _fail('Composition table lacks required columns')
            import pandas as pd
            return pd.DataFrame(columns=table.schema_arrow.names), {
                'row_count':table.metadata.num_rows,'columns':list(table.schema_arrow.names)}
        return table.read().to_pandas()
    except SnapshotValidationError:
        raise
    except ImportError:
        _fail('Parquet support requires pyarrow')
    except Exception as error:
        _fail('Unreadable Parquet ' + name + ': ' + type(error).__name__)


def _validate_frames(frames, manifest):
    import pandas as pd
    cohort = manifest['cohort']
    tools = cohort['tool_ids']
    panel = frames['full_scope_weekly.parquet']
    keys = _cohort_keys(panel, 'full_scope_weekly.parquet', tools)
    expected = len(tools) * cohort['expected_weeks_per_tool']
    if len(panel) != expected or set(panel.tool_id) != set(tools):
        _fail('Full-scope panel differs from declared cohort/grid')
    grids = [set(group.week_start) for _, group in keys.groupby('tool_id')]
    if any(len(grid) != cohort['expected_weeks_per_tool'] or grid != grids[0] for grid in grids):
        _fail('Full-scope tools do not share the declared week grid')
    if 'expected_rows' in cohort and cohort['expected_rows'] != len(panel):
        _fail('Full-scope row count differs from declared expected_rows')
    primary = frames.get('weekly_features.parquet')
    if primary is not None:
        primary_keys = _cohort_keys(primary, 'weekly_features.parquet', tools)
        if set(map(tuple, primary_keys.to_numpy())) != set(map(tuple, keys.to_numpy())):
            _fail('Primary feature grid differs from full-scope grid')
    if 'model_features.parquet' in frames:
        _cohort_keys(frames['model_features.parquet'],'model_features.parquet',tools)
    composition = frames.get('weekly_dimension_composition.parquet')
    if composition is not None and not composition.empty:
        _cohort_keys(composition, 'weekly_dimension_composition.parquet', tools, unique=False)
        required = {'dimension', 'dimension_value', 'dimension_unknown', 'downloads'}
        if not required <= set(composition):
            _fail('Composition table lacks required columns')
        if composition.dimension.isna().any() or not composition.dimension.map(lambda v:isinstance(v, str) and bool(v)).all():
            _fail('Invalid composition dimensions')
        if composition.duplicated(['tool_id','week_start','dimension','dimension_value']).any():
            _fail('Duplicate composition category keys')
        values = pd.to_numeric(composition.downloads, errors='coerce')
        if values.isna().any() or (~values.map(lambda v: float(v).is_integer())).any() or values.lt(0).any():
            _fail('Invalid composition request counts')
    for name in ['predictions.parquet', 'latest_forecasts.parquet']:
        frame = frames.get(name)
        if frame is None or frame.empty:
            continue
        forecast_keys = _cohort_keys(frame, name, tools, unique=False)
        if not set(map(tuple,forecast_keys.to_numpy())) <= set(map(tuple,keys.to_numpy())):
            _fail('Prediction feature weeks differ from published feature grid')
        if not {'model','prediction_log_growth'} <= set(frame):
            _fail('Prediction table lacks model/prediction fields: ' + name)
        if frame.model.isna().any() or not frame.model.map(lambda v:isinstance(v, str) and bool(v)).all():
            _fail('Prediction model IDs are missing')
        if frame.duplicated(['tool_id','week_start','model']).any():
            _fail('Duplicate model/tool/week prediction keys')
        values = pd.to_numeric(frame.prediction_log_growth, errors='coerce')
        if values.isna().any() or not values.map(lambda v: float('-inf') < v < float('inf')).all():
            _fail('Predictions must be finite numbers')
        if name == 'latest_forecasts.parquet':
            selected = manifest.get('selected_model')
            if not selected or not frame.model.eq(selected).all():
                _fail('Future forecasts differ from selected model')
            for column in frame:
                if column in {'target_log_growth','target_sustained','y_true','observed_median_downloads','future_median_downloads'} and frame[column].notna().any():
                    _fail('Future forecasts contain observed outcomes: ' + column)
            for column in ['generated_at','target_window_start','target_window_end_exclusive']:
                _date_column(frame, column)
            if not frame.generated_at.map(lambda value: pd.Timestamp(value).tzinfo is not None).all():
                _fail('Forecast generated_at must include a timezone')
            week = _date_column(frame,'week_start')
            if not (_date_column(frame,'target_window_start').eq(week+pd.Timedelta(days=14))
                    & _date_column(frame,'target_window_end_exclusive').eq(week+pd.Timedelta(days=70))).all():
                _fail('Future forecast target windows differ from published week-t semantics')
            if not (_date_column(frame,'target_window_start') < _date_column(frame,'target_window_end_exclusive')).all():
                _fail('Future forecast target windows are reversed')


def _model_status(manifest, files, frames):
    study = files.get('study_status.json', {})
    quality = files.get('integrated_quality.json', {})
    selected = manifest.get('selected_model')
    state = study.get('model_status', 'unavailable')
    if state not in {'candidate_ready','baseline_fallback','unavailable'}:
        _fail('Unknown integrated model status')
    if state!='unavailable' and (not isinstance(selected,str) or not selected):
        _fail('Ready model status requires a selected model ID')
    if selected != study.get('selected_model', selected):
        _fail('Study status selected model differs from bundle')
    future = frames.get('latest_forecasts.parquet')
    available = future is not None and not future.empty
    verified = (state in {'candidate_ready','baseline_fallback'} and quality.get('status') == 'passed'
                and quality.get('selected_model') == selected
                and quality.get('profile') == 'exploratory_composition_v1')
    if available and not verified:
        _fail('Future forecasts lack matching passed integrated quality/status')
    models = set()
    for name in ['predictions.parquet','latest_forecasts.parquet']:
        frame = frames.get(name)
        if frame is not None and 'model' in frame:
            models.update(frame.model.dropna().astype(str))
    return {'model_status':state, 'selected_model':selected, 'model_available':available,
            'model_verified':verified, 'available_models':sorted(models)}


def _load(path):
    root = resolve_snapshot(path)
    manifest_path = _contained(root, MANIFEST_NAME)
    before = _signature(manifest_path)
    if before[2] > MAX_JSON_BYTES:
        _fail('Bundle manifest exceeds read guard')
    raw = manifest_path.read_bytes()
    manifest = _json(raw, MANIFEST_NAME)
    if manifest.get('schema_version') != 1 or not isinstance(manifest.get('schema_version'),int) or isinstance(manifest.get('schema_version'),bool):
        _fail('Unsupported bundle schema_version')
    if not isinstance(manifest.get('run_id'),str) or not re.fullmatch(r'[A-Za-z0-9_.-]{1,128}',manifest['run_id']):
        _fail('Invalid bundle run_id')
    if not isinstance(manifest.get('profile'),str) or not manifest['profile']:
        _fail('Missing bundle profile')
    try:
        created = datetime.fromisoformat(manifest['created_at'].replace('Z','+00:00'))
        if created.tzinfo is None:raise ValueError('timezone missing')
    except (KeyError,ValueError,TypeError,AttributeError):
        _fail('Bundle created_at must be a timezone-aware ISO timestamp')
    if not isinstance(manifest.get('sources'),dict):
        _fail('Bundle sources metadata must be a mapping')
    cohort = manifest.get('cohort',{})
    if not isinstance(cohort,dict):
        _fail('Bundle cohort must be a mapping')
    tools = cohort.get('tool_ids')
    if not isinstance(tools,list) or not tools or any(not isinstance(t,str) or not t for t in tools) or len(set(tools)) != len(tools):
        _fail('Bundle must declare unique nonempty cohort tool_ids')
    if not _positive(cohort.get('expected_weeks_per_tool')):
        _fail('Bundle must declare expected_weeks_per_tool')
    if 'expected_rows' in cohort and not _positive(cohort['expected_rows']):
        _fail('Invalid cohort expected_rows')
    receipts = manifest.get('files')
    if not isinstance(receipts,dict) or not receipts or len(receipts)>32:
        _fail('Bundle file map is missing or exceeds guard')
    if not {'full_scope_weekly.parquet','source_coverage.json'} <= set(receipts):
        _fail('Bundle lacks required full-scope/source-coverage files')
    total = 0
    for name,receipt in receipts.items():
        _contained(root,name)
        if name not in ALLOWED_FILES:
            _fail('Unsupported application bundle file: ' + name)
        if not isinstance(receipt,dict) or not _positive(receipt.get('bytes')) or receipt['bytes']>MAX_FILE_BYTES:
            _fail('Invalid bound file size: ' + name)
        if not isinstance(receipt.get('sha256'),str) or not re.fullmatch('[0-9a-f]{64}',receipt['sha256']):
            _fail('Invalid bound file checksum: ' + name)
        if name.endswith('.json') and receipt['bytes']>MAX_JSON_BYTES:
            _fail('JSON artifact exceeds read guard: ' + name)
        total += receipt['bytes']
    if total>MAX_TOTAL_BYTES:
        _fail('Bundle exceeds total read guard')
    files,frames,signatures,lazy_tables = {},{},{},{}
    for name,receipt in receipts.items():
        data,signature = _read_bound_bytes(root,name,receipt)
        signatures[name] = signature
        if name.endswith('.parquet'):
            loaded = _read_parquet(data,name)
            if name == 'weekly_dimension_composition.parquet':
                frame,metadata = loaded
                frames[name] = frame
                lazy_tables[name] = {'path':str(_contained(root,name)), 'receipt':deepcopy(receipt), **metadata}
            else:
                frames[name] = loaded
        elif name.endswith('.json'):
            files[name] = _json(data,name)
        else:
            import pandas as pd
            frame = pd.read_csv(io.BytesIO(data), nrows=MAX_ROWS+1)
            if len(frame)>MAX_ROWS or len(frame.columns)>MAX_COLUMNS:
                _fail('Supplementary CSV exceeds row/column guard')
            frames[name] = frame
    _validate_frames(frames,manifest)
    registry = files.get('tools.study.json',{}).get('tools')
    if registry is not None and (not isinstance(registry,list) or len(registry)!=len(tools)
                                or not all(isinstance(t,dict) for t in registry)
                                or {t.get('tool_id') for t in registry} != set(tools)):
        _fail('Bundled registry differs from declared cohort')
    model_status = _model_status(manifest,files,frames)
    if _signature(manifest_path) != before or manifest_path.read_bytes() != raw:
        _fail('Bundle manifest changed while loading')
    for name,signature in signatures.items():
        if _signature(_contained(root,name)) != signature:
            _fail('Bundle file changed while loading: ' + name)
    errors = []
    for name in FRAME_NAMES:
        if name not in frames:
            errors.append('Optional artifact unavailable: ' + name)
            import pandas as pd
            frames[name] = pd.DataFrame()
    if not model_status['model_available']:
        errors.append('Future forecasts are unavailable; historical predictions remain separate')
    status = {'run_id':manifest['run_id'],'profile':manifest['profile'],'validated':True,
              **model_status,'composition_available':'weekly_dimension_composition.parquet' in lazy_tables,
              'errors':list(errors)}
    return {'root':root,'manifest':manifest,'manifest_sha256':hashlib.sha256(raw).hexdigest(),
            'run_id':manifest['run_id'],'profile':manifest['profile'],'frames':frames,'files':files,
            'status':status,'errors':errors,'signatures':signatures,'lazy_tables':lazy_tables}


def validate_snapshot(path):
    """Validate a pinned bundle, returning metadata and compact table shapes."""
    bundle = _load(path)
    return {k:v for k,v in bundle.items() if k not in {'frames','files'}} | {
        'table_shapes':{k:([bundle['lazy_tables'][k]['row_count'],len(v.columns)] if k in bundle['lazy_tables'] else list(v.shape))
                        for k,v in bundle['frames'].items()}}


def load_bundle(path):
    """Load a validated bundle. Invalid bound data raises SnapshotValidationError."""
    return _load(path)


def get_forecasts(bundle, *, include_backtest=False):
    """Return future rows by default; explicit True returns historical rows only."""
    name = 'predictions.parquet' if include_backtest else 'latest_forecasts.parquet'
    result = bundle['frames'][name].copy()
    result.attrs['prediction_kind'] = 'historical_backtest' if include_backtest else 'future_forecast'
    return result


def get_tool_history(bundle, tool_id, columns=None):
    frame = bundle['frames']['full_scope_weekly.parquet']
    if tool_id not in bundle['manifest']['cohort']['tool_ids']:
        raise KeyError('Tool is outside published cohort')
    chosen = frame.loc[frame.tool_id.eq(tool_id)].copy()
    if columns is not None:
        requested = list(dict.fromkeys(['tool_id','week_start',*columns]))
        if not set(requested) <= set(chosen):raise KeyError('Unknown published feature column')
        chosen = chosen[requested]
    return chosen.sort_values('week_start').reset_index(drop=True)


def get_request_composition(bundle, tool_id, dimension=None, *, start_week=None, end_week=None, max_rows=10000):
    """Read exact category rows with start inclusive/end exclusive and no truncation."""
    import pandas as pd
    if tool_id not in bundle['manifest']['cohort']['tool_ids']:
        raise KeyError('Tool is outside published cohort')
    if not _positive(max_rows) or max_rows>100000:
        raise ValueError('max_rows must be1through100000')
    name = 'weekly_dimension_composition.parquet'
    lazy = bundle.get('lazy_tables',{}).get(name)
    if lazy is None:return bundle['frames'][name].copy()
    filters = [('tool_id','=',tool_id)]
    if dimension is not None:
        if not isinstance(dimension,str) or not dimension:raise ValueError('dimension must be nonempty text')
        filters.append(('dimension','=',dimension))
    def bound(value):
        if value is None:return None
        result=pd.Timestamp(value)
        result=result.tz_localize('UTC') if result.tzinfo is None else result.tz_convert('UTC')
        if pd.isna(result) or result!=result.normalize():raise ValueError('Composition bounds must be UTC-midnight dates')
        return result
    left = bound(start_week)
    right = bound(end_week)
    if left is not None and right is not None and not left<right:raise ValueError('Composition interval is reversed')
    data,_ = _read_bound_bytes(bundle['root'],name,lazy['receipt'])
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
        schema = pq.ParquetFile(io.BytesIO(data)).schema_arrow
        field = schema.field('week_start').type
        for bound,operator in [(left,'>='),(right,'<')]:
            if bound is None:continue
            if pa.types.is_string(field) or pa.types.is_large_string(field):value=bound.strftime('%Y-%m-%d')
            elif pa.types.is_date(field):value=bound.date()
            else:
                value=bound.to_pydatetime()
                if pa.types.is_timestamp(field) and field.tz is None:value=value.replace(tzinfo=None)
                elif value.tzinfo is None:value=value.replace(tzinfo=timezone.utc)
            filters.append(('week_start',operator,value))
        frame=pq.read_table(io.BytesIO(data),filters=filters).to_pandas()
    except Exception as error:
        _fail('Cannot read selected composition: '+type(error).__name__)
    if len(frame)>max_rows:
        _fail('Composition selection exceeds row guard; narrow dimension/date range')
    _cohort_keys(frame,name,bundle['manifest']['cohort']['tool_ids'],unique=False)
    if frame.duplicated(['tool_id','week_start','dimension','dimension_value']).any():
        _fail('Duplicate selected composition category keys')
    values=pd.to_numeric(frame.downloads,errors='coerce')
    if values.isna().any() or values.lt(0).any() or not values.map(lambda v:float(v).is_integer()).all():
        _fail('Invalid selected composition request counts')
    if frame.dimension_unknown.isna().any() or not frame.dimension_unknown.map(lambda v:isinstance(v,bool)).all():
        _fail('Composition unknown markers must be explicit booleans')
    return frame.sort_values(['week_start','dimension']).reset_index(drop=True)


def get_source_health(bundle):
    """Static published health only; live health is a separate dashboard input."""
    return deepcopy({'run_id':bundle['run_id'],'profile':bundle['profile'],
                     'source_coverage':bundle['files'].get('source_coverage.json',{}),
                     'pipeline_health':bundle['files'].get('pipeline_health.json',{}),
                     'model_status':bundle['status']})

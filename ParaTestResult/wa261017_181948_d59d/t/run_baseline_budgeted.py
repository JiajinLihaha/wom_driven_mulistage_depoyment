"""Run one frozen baseline with a deadline and preserve complete policy records."""
from __future__ import annotations

import argparse
import copy
import dataclasses
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import runpy
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import uuid
import zlib

ROOT = Path(__file__).resolve().parents[1]
UTC = dt.timezone.utc


def utcnow():
    return dt.datetime.now(UTC)


def timestamp(value=None):
    return (value or utcnow()).isoformat()


def fs_path(path):
    """Use Windows extended paths only for filesystem access, not saved IDs."""
    value = os.fspath(path)
    if os.name == 'nt' and not value.startswith('\\\\?\\'):
        value = os.path.abspath(value)
        value = '\\\\?\\UNC\\' + value[2:] if value.startswith('\\\\') else '\\\\?\\' + value
    return Path(value)


def read_json(path, default=None):
    try:
        return json.loads(fs_path(path).read_text(encoding='utf-8'))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def write_json(path, value):
    path = fs_path(path)
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    temp = path.with_name(f'{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp')
    temp.write_text(text, encoding='utf-8')
    deadline = time.monotonic() + 5.0
    delay = 0.05
    while True:
        try:
            os.replace(temp, path)
            return
        except OSError as error:
            # Windows readers/antivirus may briefly deny an atomic replacement.
            # Keep the old target intact; never fall back to an in-place write.
            remaining = deadline - time.monotonic()
            if getattr(error, 'winerror', None) not in (5, 32, 33) or remaining <= 0:
                error.add_note(f'Atomic JSON replacement failed; staged JSON retained at: {temp}')
                raise
            time.sleep(min(delay, remaining))
            delay = min(delay * 2, 0.5)


def digest(path):
    return hashlib.sha256(fs_path(path).read_bytes()).hexdigest()


def iis_file_fingerprint(path):
    """Fingerprint a diagnostic with Python I/O, including long Unicode paths."""
    sha = hashlib.sha256()
    crc, size = 0, 0
    with fs_path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            sha.update(block)
            crc = zlib.crc32(block, crc)
            size += len(block)
    return {'sha256': sha.hexdigest(), 'crc32': f'{crc & 0xffffffff:08x}', 'size_bytes': size}


def setup_private_iis_control(run_dir):
    """Route native Gurobi file writes to a short, private ASCII directory."""
    base = os.path.abspath(tempfile.gettempdir())
    native_dir = os.path.join(base, f'adp_iis_{os.getpid()}_{uuid.uuid4().hex[:12]}')
    longest_file = os.path.join(native_dir, 'stage_999999_infeasible.ilp')
    if not longest_file.isascii() or len(longest_file) > 200:
        raise ValueError('IIS native output requires a short ASCII temp path; no model has been solved.')
    fs_path(native_dir).mkdir(mode=0o700, exist_ok=False)
    # Test Python access before activating the native destination. Native ASCII
    # Model.write acceptance is covered by a separate real, tiny-model test.
    probe = fs_path(native_dir) / f'access_{uuid.uuid4().hex}.tmp'
    with probe.open('xb') as stream:
        stream.write(b'IIS control access probe\n')
    probe.unlink()
    control = {
        'schema_version': 1, 'status': 'ready', 'created_at_utc': timestamp(),
        'worker_pid': os.getpid(), 'logical_run_directory': str(run_dir),
        'native_physical_directory': native_dir,
        'inherited_iis_output_dir': os.environ.get('IIS_OUTPUT_DIR'),
        'native_output_is_ascii': True, 'native_max_checked_path_characters': len(longest_file),
        'archive_logical_directory': str(Path(run_dir) / 'iis'),
        'source_files_retained': True, 'archives': [], 'warnings': [],
        'note': ('Only diagnostic file I/O is redirected. The unchanged model helper retains '
                 'its stage filename and may replace an earlier IIS from the same stage. '
                 'Archive warnings do not change the solver/training outcome.'),
    }
    write_json(Path(run_dir) / 'iis_control.json', control)
    return control


def archive_private_iis_control(run_dir, control):
    """Keep native originals and archive verified bytes without changing outcomes."""
    def warning(operation, source=None):
        detail = {'operation': operation, 'source_file': str(source) if source is not None else None,
                  'error': traceback.format_exc(), 'recorded_at_utc': timestamp()}
        control.setdefault('warnings', []).append(detail)
        print('[IIS归档警告] 外部原始诊断保留；求解结果不变。\n' + detail['error'], flush=True)

    try:
        sources = sorted(fs_path(control['native_physical_directory']).glob('stage_*_infeasible.ilp'))
        archive_dir = Path(run_dir) / 'iis'
        if sources:
            fs_path(archive_dir).mkdir(parents=True, exist_ok=True)
        for source in sources:
            try:
                fingerprint = iis_file_fingerprint(source)
                target = archive_dir / f'{source.stem}_{fingerprint["sha256"]}.ilp'
                if fs_path(target).exists():
                    if iis_file_fingerprint(target) != fingerprint:
                        raise ValueError(f'IIS archive filename already contains different bytes: {target}')
                    disposition = 'verified_existing'
                else:
                    # Exclusive creation prevents replacement of any existing
                    # archive. A failed partial copy is retained and reported.
                    with fs_path(source).open('rb') as reader, fs_path(target).open('xb') as writer:
                        shutil.copyfileobj(reader, writer)
                    if iis_file_fingerprint(target) != fingerprint:
                        raise ValueError(f'IIS archive fingerprint mismatch: {target}')
                    disposition = 'copied_verified'
                item = {'native_source_file': os.path.join(control['native_physical_directory'], source.name),
                        'archive_relative_file': str(target.relative_to(Path(run_dir))),
                        'archive_logical_file': str(target), 'disposition': disposition, **fingerprint}
                if not any(saved.get('archive_relative_file') == item['archive_relative_file']
                           and saved.get('sha256') == item['sha256']
                           for saved in control.setdefault('archives', [])):
                    control['archives'].append(item)
            except Exception:
                warning('archive_file', source)
    except Exception:
        warning('scan_or_prepare_archive')
    control['status'] = 'archived_with_warnings' if control.get('warnings') else 'archived'
    control['finished_at_utc'] = timestamp()
    try:
        write_json(Path(run_dir) / 'iis_control.json', control)
    except Exception:
        warning('save_archive_index')
        control['status'] = 'archived_with_warnings'
    return control


def scalar_records(records):
    import numpy as np
    output = []
    for rec in records:
        values = {}
        for field in dataclasses.fields(rec):
            if field.name in ('prices', 'od', 'flows', 'wom_breakdown'):
                continue
            value = getattr(rec, field.name, None)
            if isinstance(value, np.generic):
                value = value.item()
            if isinstance(value, float) and not __import__('math').isfinite(value):
                value = None
            values[field.name] = value
        output.append(values)
    return output


def requested_model_profile(manifest):
    """Read only an explicitly bound experiment mode; old manifests remain valid."""
    profile = manifest.get('model_profile')
    if profile is None and any(key in manifest for key in ('wom_feedback_enabled', 'model_variant')):
        profile = manifest
    if profile is None:
        return None
    if not isinstance(profile, dict):
        raise ValueError('WOM model profile must be a mapping')
    enabled = profile.get('wom_feedback_enabled')
    if type(enabled) is not bool:
        raise ValueError('WOM model profile requires an explicit boolean mode')
    wanted = 'wom_feedback_on_v1' if enabled else 'wom_feedback_off_v1'
    if profile.get('model_variant') != wanted:
        raise ValueError('WOM model variant and feedback flag differ')
    return {'wom_feedback_enabled': enabled, 'model_variant': wanted}


def verify_model_checkpoint(best, manifest):
    """Bind new ablation checkpoints to their exact market/credit/mode identity."""
    profile = requested_model_profile(manifest)
    if profile is None:
        return
    if best.get('experiment_identity') != experiment_identity(manifest):
        raise ValueError('Checkpoint frozen source/data/configuration or batch identity differs')
    for key, value in profile.items():
        if best.get(key) != value or (key == 'wom_feedback_enabled' and type(best.get(key)) is not bool):
            raise ValueError('Checkpoint WOM mode differs from the frozen experiment')
    case = manifest['scenario']
    if best.get('credit_limit') != case['credit_limit'] or best.get('p_o') != case['p_o']:
        raise ValueError('Checkpoint credit or rival price differs from the frozen experiment')
    financing = manifest.get('financing', {})
    expected_financing = {
        'funding_timing_version': financing.get('funding_timing_version'),
        'credit_limit': case['credit_limit'],
        'loan_annual_interest_rate': financing.get('loan_annual_interest_rate'),
        'loan_periods_per_year': financing.get('loan_periods_per_year'),
        'loan_period_interest_rate': financing.get('loan_period_interest_rate'),
        'gamma': financing.get('gamma'), 'policy_selection_metric': 'stage_profit_sum',
        'principal_repayment': 'none', 'credit_revolving': False,
    }
    if best.get('financing') != expected_financing:
        raise ValueError('Checkpoint financing differs from the frozen ablation experiment')
    records = best.get('stage_records', [])
    count = manifest.get('configuration', {}).get('N_STAGES', best.get('n_stages'))
    if (type(count) is not int or count <= 0 or best.get('n_stages') != count or len(records) != count
            or [getattr(row, 'stage', -1) for row in records] != list(range(count))):
        raise ValueError('Checkpoint lacks a complete ordered trajectory')
    profits = [float(row.objective) for row in records]
    if not all(math.isfinite(value) for value in profits) or not math.isclose(sum(profits), best['total_profit'], rel_tol=0, abs_tol=.001):
        raise ValueError('Checkpoint actual stage-profit sum differs')


def experiment_identity(manifest):
    """Identity persisted inside each new checkpoint, before its atomic save."""
    return {'batch_id': manifest.get('batch_id'),
            'scenario': manifest.get('scenario'),
            'configuration': manifest.get('configuration'),
            'source_sha256': manifest.get('source_sha256'),
            'data_sha256': manifest.get('data_sha256'),
            'model_profile': requested_model_profile(manifest)}


def save_selected_capsules(trainer, records, directory, manifest):
    """Export the selected full execution record without any optimization call."""
    if not manifest.get('save_selected_capsules'):
        return
    import numpy as np
    from demand import DemandModel
    from load_data import load_data
    from network import TSEN
    profile = requested_model_profile(manifest)
    if profile is None:
        raise ValueError('Selected full capsules require a frozen model profile')
    if len(records) != trainer.n_stages or [row.stage for row in records] != list(range(trainer.n_stages)):
        raise ValueError('Selected capsule trajectory is incomplete')
    data = load_data(str(fs_path(manifest['data_file'])))
    tsen = getattr(trainer, 'tsen', None)
    if tsen is None:
        tsen = TSEN(data['tau'])
    types = ('service', 'rebalance', 'wait', 'charge', 'source', 'sink')
    arcs = sorted(tsen.arcs, key=lambda arc: arc.id)
    meta = np.asarray([[a.id, types.index(a.arc_type.value), a.origin, a.dest,
                        a.time_start, a.time_end] for a in arcs], dtype=np.int64).reshape((-1, 6))
    ids = meta[:, 0]
    destination = Path(directory) / 'selected_capsules'
    fs_path(destination).mkdir(parents=True, exist_ok=True)
    dm, entries = DemandModel(data), []
    for row in records:
        dm.compute_bass_diffusion(row.stage)
        if row.flows is None:
            raise ValueError('Selected policy lacks saved vehicle flows; refuse to reconstruct them')
        prices, od = np.asarray(row.prices), np.asarray(row.od)
        flows = np.asarray([row.flows[int(aid)] for aid in ids], dtype=float)
        if (prices.shape != dm.M.shape or od.shape != prices.shape
                or not all(np.isfinite(a).all() for a in (prices, od, flows))
                or (od < 0).any() or (flows < -1e-6).any()):
            raise ValueError('Selected capsule arrays are malformed')
        target = destination / f'q{row.stage + 1:02d}.npz'
        temporary = fs_path(target).with_name(target.name + '.' + uuid.uuid4().hex + '.tmp')
        with temporary.open('wb') as stream:
            np.savez_compressed(stream, prices=prices, od=od, flows=flows, arc_ids=ids,
                                arc_meta=meta, potential_demand=dm.UN,
                                stage_idx=np.asarray(row.stage),
                                wom_feedback_enabled=np.asarray(profile['wom_feedback_enabled']),
                                model_variant=np.asarray(profile['model_variant']))
        # A failed export is recoverable from the original complete checkpoint.
        retry_checkpoint_save(lambda: os.replace(temporary, fs_path(target)))
        entries.append({'stage': row.stage, 'capsule_file': 'selected_capsules/' + target.name,
                        'sha256': digest(target), 'size_bytes': fs_path(target).stat().st_size,
                        'matrix_shape': list(prices.shape), 'arc_count': len(ids)})
    selection = trainer.final_policy_selection or {}
    write_json(destination / 'index.json', {
        'schema_version': 1, **profile, 'model_profile': profile,
        'selected_iteration': selection.get('selected_iteration'),
        'selected_phase': selection.get('selected_phase'),
        'selected_total_profit': sum(float(row.objective) for row in records),
        'data_sha256': manifest['data_sha256'],
        'experiment_identity': experiment_identity(manifest),
        'arc_meta_columns': ['arc_id', 'arc_type_code', 'origin_index0', 'dest_index0', 'departure_index0', 'arrival_index0'],
        'arc_type_codes': dict(enumerate(types)), 'stages': entries,
        'no_solver_called': True})


class TimeBudgetReached(RuntimeError):
    pass


class RunCancelled(RuntimeError):
    """A cooperative stop request, distinct from an expired time budget."""


def forward_counts(payload, n_stages):
    return {
        'successful_train_forward_count': sum(
            item.get('phase_label') == 'train'
            and len(item.get('stage_records', [])) == n_stages
            for item in payload.get('forwards', [])
        ),
        'failed_forward_count': len(payload.get('failed_forwards', [])),
    }


def prepare(args):
    runtime_hours = getattr(args, 'runtime_hours', None)
    shutdown_grace_minutes = getattr(args, 'shutdown_grace_minutes', 10.0)
    if runtime_hours is not None:
        if not math.isfinite(runtime_hours) or runtime_hours <= 0:
            raise ValueError('runtime_hours 必须为有限正数。')
        if (not math.isfinite(shutdown_grace_minutes) or shutdown_grace_minutes < 0
                or shutdown_grace_minutes >= runtime_hours * 60):
            raise ValueError('shutdown_grace_minutes 必须非负且小于总运行分钟数。')
    run_dir = args.run_dir
    if fs_path(run_dir).exists():
        raise FileExistsError(f'新运行目录已存在，拒绝覆盖: {run_dir}')
    source_dir = run_dir / 'code_snapshot'
    fs_path(source_dir).mkdir(parents=True)
    source_hashes = {}
    for source in sorted(ROOT.glob('*.py')):
        target = source_dir / source.name
        shutil.copy2(fs_path(source), fs_path(target))
        source_hashes[source.name] = digest(target)
    data_source = ROOT / 'data' / 'real_data.npz'
    if not fs_path(data_source).exists():
        raise FileNotFoundError('基准数据不存在；本次禁止静默生成新数据。')
    data_dir = run_dir / 'data_snapshot'
    fs_path(data_dir).mkdir()
    shutil.copy2(fs_path(data_source), fs_path(data_dir / data_source.name))
    prepared_at = utcnow()
    if runtime_hours is None:
        delivery = dt.datetime.fromisoformat(args.deadline).astimezone(UTC)
        soft_stop = delivery - dt.timedelta(hours=2.5)
        hard_stop = delivery - dt.timedelta(hours=2)
    else:
        # Count from preparation so startup never extends the authorized maximum.
        hard_stop = prepared_at + dt.timedelta(hours=runtime_hours)
        soft_stop = hard_stop - dt.timedelta(minutes=shutdown_grace_minutes)
        delivery = hard_stop + dt.timedelta(hours=1)
    frozen_config = runpy.run_path(str(fs_path(source_dir / 'config.py')))
    manifest = {
        'schema_version': 1, 'run_id': run_dir.name,
        'prepared_at_utc': timestamp(prepared_at), 'delivery_deadline_utc': timestamp(delivery),
        'soft_stop_utc': timestamp(soft_stop),
        'hard_stop_utc': timestamp(hard_stop),
        'scenario': {'credit_limit': args.credit_limit, 'p_o': args.p_o},
        'profit_reporting_version': frozen_config.get('PROFIT_REPORTING_VERSION'),
        'financing': {
            'funding_timing_version': frozen_config.get('FUNDING_TIMING_VERSION', 'legacy_net_draw'),
            'loan_annual_interest_rate': frozen_config.get('LOAN_ANNUAL_INTEREST_RATE', 0.0),
            'loan_periods_per_year': frozen_config.get('LOAN_PERIODS_PER_YEAR', 4),
            'loan_period_interest_rate': frozen_config.get('LOAN_PERIOD_INTEREST_RATE', 0.0),
            'gamma': frozen_config.get('GAMMA'),
        },
        'source_dir': str(source_dir), 'source_sha256': source_hashes,
        'data_file': str(data_dir / data_source.name),
        'data_sha256': digest(data_dir / data_source.name),
        'baseline_dir': str(args.baseline_dir), 'file_prefix': args.prefix,
        'python_executable': sys.executable,
        'runner_sha256': digest(__file__),
        'time_guard_changes_algorithm': False,
        'time_guard_note': '除期限保护及保存贪心兜底外，沿用冻结代码的训练、网格、精度及停止参数；时间停止不代表收敛。',
    }
    if runtime_hours is not None:
        manifest.update(
            runtime_hours=runtime_hours, max_runtime_seconds=runtime_hours * 3600,
            runtime_started_at_utc=timestamp(prepared_at),
            runtime_clock_origin='preparation_before_worker_launch',
            shutdown_grace_minutes=shutdown_grace_minutes,
            time_guard_note=(f'准备时刻起最多{runtime_hours:g}小时，提前{shutdown_grace_minutes:g}分钟'
                             '停止启动新求解；启动延迟计入上限，worker实际可用时间略短。'
                             '单期精度/时限及训练算法不变，分析在求解上限后进行；时间停止不代表收敛。'),
        )
    write_json(run_dir / 'run_manifest.json', manifest)
    write_json(run_dir / 'run_state.json', {'status': 'prepared', 'updated_at_utc': timestamp()})
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def load_engine(run_dir):
    manifest = read_json(run_dir / 'run_manifest.json')
    if not manifest:
        raise FileNotFoundError('缺少run_manifest.json')
    for filename, expected in manifest['source_sha256'].items():
        if digest(Path(manifest['source_dir']) / filename) != expected:
            raise RuntimeError(f'冻结代码被改动: {filename}')
    if digest(manifest['data_file']) != manifest['data_sha256']:
        raise RuntimeError('冻结数据被改动')
    os.environ['ADP_CREDIT_LIMIT'] = str(manifest['scenario']['credit_limit'])
    os.environ['P_O'] = str(manifest['scenario']['p_o'])
    profile = requested_model_profile(manifest)
    os.environ['ADP_WOM_FEEDBACK_ENABLED'] = '0' if profile and not profile['wom_feedback_enabled'] else '1'
    os.environ['ADP_OUTPUT_DIR'] = str(fs_path(run_dir))
    os.environ['ADP_FILE_PREFIX'] = manifest['file_prefix']
    sys.path.insert(0, str(fs_path(manifest['source_dir'])))
    import adp_trainer as engine
    if profile is not None:
        import config
        if not hasattr(config, 'wom_model_profile') or config.wom_model_profile() != profile:
            raise ValueError('Loaded model mode differs from the frozen experiment')
    return manifest, engine


def load_greedy_seed(manifest, run_dir, trainer):
    """Reuse only an authenticated complete greedy trajectory, before any VF initialization."""
    seed = manifest.get('resume_greedy_seed')
    if seed is None:
        return None
    source = Path(seed['source_run_directory'])
    source_manifest_path = source / 'run_manifest.json'
    if digest(source_manifest_path) != seed['source_manifest_sha256']:
        raise ValueError('接续来源manifest指纹不符')
    original = read_json(source_manifest_path)
    for name in ('source_sha256', 'data_sha256', 'scenario', 'financing',
                 'delivery_deadline_utc', 'soft_stop_utc', 'hard_stop_utc'):
        if manifest.get(name) != original.get(name):
            raise ValueError(f'贪心接续不得改变模型、参数或期限: {name}')
    checkpoint = (Path(run_dir) / seed['seed_file']).resolve()
    if checkpoint.parent != Path(run_dir).resolve():
        raise ValueError('接续检查点必须位于本次独立目录')
    source_checkpoint = source / (original['file_prefix'] + '_best_policy.pkl')
    if digest(checkpoint) != seed['checkpoint_sha256'] or digest(source_checkpoint) != seed['checkpoint_sha256']:
        raise ValueError('贪心检查点指纹不符')
    raw_path = source / 'run_stage_records.json'
    if digest(raw_path) != seed['source_stage_records_sha256']:
        raise ValueError('接续来源季度记录指纹不符')
    with fs_path(checkpoint).open('rb') as stream:
        best = pickle.load(stream)
    verify_model_checkpoint(best, manifest)
    if best.get('phase_label') != 'greedy_init' or best.get('iteration') != 0:
        raise ValueError('本接续入口仅接受未初始化VF的第0轮完整贪心轨迹')
    if best.get('credit_limit') != trainer.credit_limit or best.get('p_o') != manifest['scenario']['p_o']:
        raise ValueError('接续额度或竞争价格不符')
    if best.get('financing') != trainer._financing_config():
        raise ValueError('接续融资版本或利率不符')
    records = best['stage_records']
    if best.get('n_stages') != trainer.n_stages or len(records) != trainer.n_stages:
        raise ValueError('接续必须具有完整季度轨迹')
    import numpy as np
    for stage, record in enumerate(records):
        if record.stage != stage or not math.isfinite(float(record.objective)):
            raise ValueError('接续季度顺序或实际利润无效')
        prices, od = np.asarray(record.prices), np.asarray(record.od)
        if prices.shape != od.shape or prices.ndim != 3 or not np.isfinite(prices).all() or not np.isfinite(od).all() or (od < 0).any():
            raise ValueError('接续完整价格或需求矩阵无效')
    if not math.isclose(sum(row.objective for row in records), best['total_profit'], rel_tol=0, abs_tol=1e-6):
        raise ValueError('接续实际利润与保存季度记录不一致')
    raw = read_json(raw_path)
    forward = next((item for item in raw.get('forwards', [])
                    if item.get('phase_label') == 'greedy_init' and item.get('iteration') == 0), None)
    if forward is None or scalar_records(records) != forward['stage_records']:
        raise ValueError('接续检查点与原始完整贪心前向记录不一致')
    saved = best['state']
    for name in ('family_vfs', 'vf_bin_initialized'):
        values = saved.get(name, [])
        if len(values) != trainer.n_stages or any(value is not None for value in values):
            raise ValueError('接续检查点已有VF状态，不能当成未初始化贪心')
    targets = saved.get('rollout_targets', [])
    if len(targets) != trainer.n_stages or any(targets) or saved.get('reference_records') is not None:
        raise ValueError('接续检查点已有训练目标或参考策略')
    if saved.get('last_funding_account') is None:
        raise ValueError('接续缺少完整融资账户')
    return best


def retry_checkpoint_save(callback):
    """Retry the identical atomic policy save on bounded Windows sharing errors."""
    deadline = time.monotonic() + 5.0
    delay = 0.05
    while True:
        try:
            return callback()
        except OSError as error:
            remaining = deadline - time.monotonic()
            if getattr(error, 'winerror', None) not in (5, 32, 33) or remaining <= 0:
                raise
            time.sleep(min(delay, remaining))
            delay = min(delay * 2, 0.5)


def export_selected(trainer, stage_payload, run_dir, reason):
    engine = sys.modules['adp_trainer']
    if trainer._best_policy is None:
        raise RuntimeError('尚未得到完整可行轨迹；不能把部分季度当成最终方案。')
    records = trainer._restore_best_policy()
    best = trainer._best_policy
    trainer.final_policy_selection = {
        'selected_iteration': best['iteration'], 'selected_phase': best['phase_label'],
        'selected_total_profit': best['total_profit'], 'reevaluated_total_profit': None,
        'reevaluation_status': 'skipped_' + reason,
    }
    # 某轮反向中截止时，补回已完整求得但尚未追加到XLSX的前向记录。
    known = {(log.iteration, log.phase_label) for log in trainer.iteration_logs}
    for forward in stage_payload.get('forwards', []):
        key = (forward['iteration'], forward['phase_label'])
        if key not in known and key[0] is not None and forward['phase_label'] in ('train', 'greedy_init'):
            restored = [engine.StageRecord(**values) for values in forward['stage_records']]
            trainer.iteration_logs.append(engine.IterationLog(
                key[0], key[1], restored, sum(rec.objective for rec in restored)))
            known.add(key)
    trainer.iteration_logs = [log for log in trainer.iteration_logs
                              if log.phase_label not in ('final_eval', 'final_selected')]
    index = max((log.iteration for log in trainer.iteration_logs), default=0) + 1
    final_log = engine.IterationLog(index, 'final_selected', records, best['total_profit'])
    trainer.iteration_logs.append(final_log)
    trainer._append_iteration_log(final_log)
    if trainer.training_stop_diagnostic is None:
        trainer.training_stop_diagnostic = {'reason': reason, 'bellman_convergence_claimed': False}
    trainer._save_rollout_training_diagnostics()
    trainer.save_results()
    manifest_path = Path(run_dir) / 'run_manifest.json'
    manifest = read_json(manifest_path)
    if manifest is None:
        # Recovery exports live in a child folder of the authenticated run.
        manifest = read_json(Path(run_dir).parent / 'run_manifest.json', {})
    save_selected_capsules(trainer, records, run_dir, manifest)
    stage_payload['final_selected'] = scalar_records(records)
    stage_payload['selection'] = trainer.final_policy_selection
    write_json(run_dir / 'run_stage_records.json', stage_payload)
    return records


def worker(args):
    previous_iis_output_dir = os.environ.get('IIS_OUTPUT_DIR')
    manifest, engine = load_engine(args.run_dir)
    import config
    from load_data import load_data
    from demand import DemandModel
    from network import TSEN
    run_dir = args.run_dir
    soft_value = manifest.get('soft_stop_utc')
    soft_monotonic = None
    if soft_value is not None:
        soft = dt.datetime.fromisoformat(soft_value)
        remaining_seconds = max(0, (soft - utcnow()).total_seconds())
        soft_monotonic = time.monotonic() + remaining_seconds
    started = time.monotonic()
    state = {'status': 'running', 'phase': 'starting', 'pid': os.getpid(),
             'started_at_utc': timestamp(), 'solve_count': 0, 'selected_results_dir': str(run_dir)}
    if manifest.get('resume_greedy_seed'):
        state['resume_provenance'] = manifest['resume_greedy_seed']
    payload = {'schema_version': 1, 'forwards': [], 'failed_forwards': [],
               'logs': [], 'final_selected': None}
    profile = requested_model_profile(manifest)
    if profile is not None:
        state.update(profile, model_profile=profile)
        payload.update(profile, model_profile=profile)
    forward_context = {'active': None}

    def update(**values):
        state.update(values)
        state['updated_at_utc'] = timestamp()
        state['elapsed_seconds'] = time.monotonic() - started
        try:
            write_json(run_dir / 'run_state.json', state)
        except OSError as error:
            # New monitored experiments must not cancel a healthy solver merely
            # because an optional progress reader/antivirus holds the state file.
            # Final-state and scientific-result persistence remain mandatory.
            if profile is None or state.get('phase') == 'finished':
                raise
            count = state.get('progress_publication_warning_count', 0) + 1
            state['progress_publication_warning_count'] = count
            state['last_progress_publication_error'] = repr(error)
            if count == 1 or count & (count - 1) == 0:
                print(f'[进度发布警告] {error}; 保持健康求解，后续状态写入将继续尝试。', flush=True)

    def check_budget():
        request_path = run_dir / 'stop_requested.json'
        if fs_path(request_path).is_file():
            state['stop_request'] = read_json(request_path, {})
            raise RunCancelled('收到停止请求，保留已完成的最佳完整轨迹。')
        if soft_monotonic is not None and time.monotonic() >= soft_monotonic:
            raise TimeBudgetReached('训练求解预算已用尽，保留已完成的最佳完整轨迹。')

    def record_solve_call(event):
        if profile is None:
            return
        def finite(value):
            if hasattr(value, 'item'):
                value = value.item()
            if isinstance(value, float) and not math.isfinite(value):
                return 'NaN' if math.isnan(value) else ('Infinity' if value > 0 else '-Infinity')
            if isinstance(value, dict):
                return {key: finite(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [finite(item) for item in value]
            return value
        try:
            with fs_path(run_dir / 'solve_calls.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(finite(event), ensure_ascii=False, allow_nan=False) + '\n')
        except OSError as error:
            state['solve_ledger_write_errors'] = state.get('solve_ledger_write_errors', 0) + 1
            state['solve_ledger_cost_may_be_incomplete'] = True
            print(f'[求解记录警告] {error}; 保留当前求解，成本完整性将在报告中标记。', flush=True)

    base_optimizer = engine.StageOptimizer

    class BudgetedOptimizer(base_optimizer):
        def invoke(self, kind, callback, *call_args, **kwargs):
            check_budget()
            if kind == 'MILP' and forward_context['active'] is not None:
                # If the forward pass later returns None (including settlement
                # failure), only preceding quarters are known to be complete.
                forward_context['active']['attempted_stage'] = self.stage
            update(current_model={'kind': kind, 'stage': self.stage,
                                  'started_at_utc': timestamp(), 'budget': self.initial_budget})
            call_id = state.get('solve_entry_attempt_count', 0) + 1
            state['solve_entry_attempt_count'] = call_id
            entry = {'call_id': call_id, 'kind': kind, 'stage': self.stage,
                     'phase': state.get('phase'), 'at_utc': timestamp(),
                     'budget': self.initial_budget, 'fixed_fleet': kwargs.get('fixed_fleet')}
            if kwargs.get('fixed_fleet') is not None and hasattr(self, 'is_fleet_budget_feasible'):
                entry['budget_precheck_would_skip'] = not self.is_fleet_budget_feasible(kwargs['fixed_fleet'])
            record_solve_call({**entry, 'event': 'started'})
            before_call = time.monotonic()
            try:
                result = callback(*call_args, **kwargs)
            except BaseException as error:
                record_solve_call({**entry, 'event': 'exception', 'error': repr(error),
                                   'wall_seconds': time.monotonic() - before_call})
                raise
            quality = ({key: result.get(key) for key in ('status', 'mip_gap', 'mip_gap_basis',
                        'obj_bound', 'absolute_gap', 'objective', 'objective_offset', 'solve_time_sec')}
                       if isinstance(result, dict) else {})
            record_solve_call({**entry, 'event': 'returned_result' if result is not None else 'no_result',
                               'quality': quality, 'wall_seconds': time.monotonic() - before_call})
            state['solve_count'] += 1
            update(current_model=None)
            return result

        def solve(self, *call_args, **kwargs):
            return self.invoke('MILP', super().solve, *call_args, **kwargs)

        def solve_lp_relaxation(self, *call_args, **kwargs):
            return self.invoke('LP', super().solve_lp_relaxation, *call_args, **kwargs)

    engine.StageOptimizer = BudgetedOptimizer

    class BudgetedTrainer(engine.ADPTrainer):
        def _forward_pass(self, *call_args, **kwargs):
            import re
            label = kwargs.get('label', call_args[2] if len(call_args) > 2 else 'forward')
            match = re.fullmatch(r'train_iter(\d+)', label)
            phase = 'train' if match else label
            update(phase=label)
            previous_context = forward_context['active']
            context = {'label': label, 'phase': phase, 'attempted_stage': None}
            forward_context['active'] = context
            reused_seed = False
            try:
                seed = getattr(self, '_resume_greedy_seed', None)
                if label == 'greedy_init' and seed is not None:
                    use_vf = kwargs.get('use_vf', call_args[1] if len(call_args) > 1 else False)
                    if use_vf:
                        raise ValueError('保存的贪心轨迹禁止用于VF策略前向')
                    check_budget()
                    self._resume_greedy_seed = None
                    self.last_funding_account = copy.deepcopy(seed['state']['last_funding_account'])
                    records = copy.deepcopy(seed['stage_records'])
                    reused_seed = True
                    update(reused_completed_greedy_trajectory=True,
                           resume_source=manifest['resume_greedy_seed']['source_run_directory'])
                    print('[接续] 复用已核验完整贪心轨迹；重新完整执行LP初始化与A校准。', flush=True)
                else:
                    records = super()._forward_pass(*call_args, **kwargs)
            finally:
                forward_context['active'] = previous_context
            if records is not None and len(records) == self.n_stages:
                iteration = int(match.group(1)) if match else (0 if label == 'greedy_init' else None)
                payload['forwards'].append({'label': label, 'phase_label': phase,
                                             'iteration': iteration, 'stage_records': scalar_records(records),
                                             'total_profit': sum(float(row.objective) for row in records),
                                             'trajectory_source': 'verified_greedy_checkpoint' if reused_seed else 'current_solver'})
                write_json(run_dir / 'run_stage_records.json', payload)
                if label == 'greedy_init':
                    self._remember_best_policy(records, 0, 'greedy_init')
            else:
                completed = (len(records) if records is not None
                             else max(context['attempted_stage'] or 0, 0))
                payload['failed_forwards'].append({
                    'label': label, 'phase': phase, 'recorded_at_utc': timestamp(),
                    'completed_stage_count': completed,
                    'completed_stage_count_basis': ('returned_records' if records is not None
                                                    else 'quarters_before_last_attempted_milp'),
                    'last_attempted_stage': context['attempted_stage'],
                    'reason': 'no_complete_forward' if records is None else 'incomplete_forward',
                })
                write_json(run_dir / 'run_stage_records.json', payload)
            return records

        def _remember_best_policy(self, records, iteration, phase_label):
            callback = super()._remember_best_policy
            changed = retry_checkpoint_save(lambda: callback(records, iteration, phase_label))
            if changed:
                update(best={'iteration': iteration, 'phase_label': phase_label,
                             'total_profit': self._best_policy['total_profit']})
            return changed

        def _append_iteration_log(self, log):
            super()._append_iteration_log(log)
            payload['logs'] = [dict(iteration=item.iteration, phase_label=item.phase_label,
                                     total_profit=item.total_profit, wall_time=item.wall_time,
                                     stage_records=scalar_records(item.stage_records))
                               for item in self.iteration_logs]
            write_json(run_dir / 'run_stage_records.json', payload)

        def _bootstrap_all_vfs_by_rollout(self, *call_args, **kwargs):
            update(phase='bootstrap_' + kwargs.get('round_label', 'A'))
            return super()._bootstrap_all_vfs_by_rollout(*call_args, **kwargs)

        def _init_slopes_from_lp(self, *call_args, **kwargs):
            update(phase='lp_initialization')
            return super()._init_slopes_from_lp(*call_args, **kwargs)

        def _backward_update(self, *call_args, **kwargs):
            update(phase='local_refresh', iteration=kwargs.get('iteration'))
            return super()._backward_update(*call_args, **kwargs)

    # Keep the machine awake only while this process runs; display sleep is unchanged.
    if os.name == 'nt':
        import ctypes
        state['sleep_inhibited'] = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
    trainer = None
    iis_control = None
    outcome = 'completed'
    try:
        iis_control = setup_private_iis_control(run_dir)
        os.environ['IIS_OUTPUT_DIR'] = iis_control['native_physical_directory']
        state['iis_control'] = {'manifest_file': str(run_dir / 'iis_control.json'),
                                'native_physical_directory': iis_control['native_physical_directory']}
        data = load_data(str(fs_path(manifest['data_file'])))
        trainer = BudgetedTrainer(TSEN(data['tau']), DemandModel(data), output_dir=str(fs_path(run_dir)),
                                  file_prefix=manifest['file_prefix'],
                                  credit_limit=manifest['scenario']['credit_limit'])
        if profile is not None:
            trainer.experiment_identity = experiment_identity(manifest)
        config.dump_config(str(fs_path(run_dir)), manifest['file_prefix'])
        trainer._resume_greedy_seed = load_greedy_seed(manifest, run_dir, trainer)
        trainer.greedy_init()
        trainer.train()
        update(phase='final_evaluation')
        check_budget()
        selected = trainer.evaluate()
        if selected is None or len(selected) != trainer.n_stages:
            raise RuntimeError('最终评估没有完整轨迹')
        trainer.save_results()
        save_selected_capsules(trainer, selected, run_dir, manifest)
        payload['final_selected'] = scalar_records(selected)
        payload['selection'] = trainer.final_policy_selection
        write_json(run_dir / 'run_stage_records.json', payload)
    except RunCancelled as exc:
        outcome = 'cancelled'
        print(f'[停止请求] {exc}', flush=True)
        if trainer is not None and trainer._best_policy is not None:
            try:
                export_selected(trainer, payload, run_dir, outcome)
            except Exception:
                state['export_error'] = traceback.format_exc()
                print(state['export_error'], flush=True)
    except TimeBudgetReached as exc:
        outcome = 'time_budget'
        print(f'[时间保护] {exc}', flush=True)
        if trainer is not None and trainer._best_policy is not None:
            try:
                export_selected(trainer, payload, run_dir, outcome)
            except Exception:
                state['export_error'] = traceback.format_exc()
                print(state['export_error'], flush=True)
    except Exception:
        outcome = 'error'
        error = traceback.format_exc()
        print(error, flush=True)
        state['error'] = error
        if trainer is not None and trainer._best_policy is not None:
            try:
                export_selected(trainer, payload, run_dir, outcome)
            except Exception:
                state['export_error'] = traceback.format_exc()
                print(state['export_error'], flush=True)
    finally:
        if iis_control is not None:
            try:
                archive_private_iis_control(run_dir, iis_control)
                state['iis_control'].update(status=iis_control['status'],
                                            archived_file_count=len(iis_control.get('archives', [])),
                                            warnings=iis_control.get('warnings', []))
            except Exception:
                # Even an unexpected diagnostic-control failure must neither
                # cancel a complete policy nor replace its original exception.
                secondary = traceback.format_exc()
                state.setdefault('iis_control_warnings', []).append(secondary)
                print('[IIS归档警告] 原始诊断保留；运行结果及原始异常不变。\n' + secondary, flush=True)
        selected = trainer.final_policy_selection if trainer is not None else None
        try:
            write_json(run_dir / 'run_stage_records.json', payload)
        except Exception:
            secondary = traceback.format_exc()
            state.setdefault('control_persistence_errors', []).append(secondary)
            state.setdefault('error', secondary)
            state.setdefault('outcome_before_persistence_error', outcome)
            outcome = 'error'
            print('[保存失败] 最终季度记录未持久化；保留原始错误及已有文件。\n' + secondary, flush=True)
        finally:
            try:
                update(status=outcome, phase='finished', finished_at_utc=timestamp(),
                       final_policy_selection=selected,
                       has_complete_selected_policy=bool(payload.get('final_selected')),
                       training_stop_diagnostic=getattr(trainer, 'training_stop_diagnostic', None),
                       **forward_counts(payload, trainer.n_stages if trainer is not None else 0))
            except Exception:
                secondary = traceback.format_exc()
                state.setdefault('control_persistence_errors', []).append(secondary)
                state.setdefault('error', secondary)
                outcome = 'error'
                print('[保存失败] 最终运行状态未持久化；原始错误仍保留于控制输出。\n'
                      + state['error'] + '\n' + secondary, flush=True)
            finally:
                try:
                    if previous_iis_output_dir is None:
                        os.environ.pop('IIS_OUTPUT_DIR', None)
                    else:
                        os.environ['IIS_OUTPUT_DIR'] = previous_iis_output_dir
                finally:
                    if os.name == 'nt':
                        import ctypes
                        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
    return 1 if outcome == 'error' else 0


def recover(args):
    manifest, engine = load_engine(args.run_dir)
    checkpoint = args.run_dir / (manifest['file_prefix'] + '_best_policy.pkl')
    if not fs_path(checkpoint).exists():
        raise RuntimeError('硬截止时尚无完整检查点')
    with fs_path(checkpoint).open('rb') as stream:
        best = pickle.load(stream)
    verify_model_checkpoint(best, manifest)
    destination = args.run_dir / 'recovery'
    fs_path(destination).mkdir(exist_ok=True)
    trainer = object.__new__(engine.ADPTrainer)
    trainer.n_stages = best['n_stages']
    trainer.credit_limit = best['credit_limit']
    # 新版恢复显式带入冻结融资参数；旧冻结引擎忽略这些额外属性。
    financing = best.get('financing', {})
    trainer.annual_interest_rate = financing.get('loan_annual_interest_rate', financing.get('annual_interest_rate', 0.0))
    trainer.loan_periods_per_year = financing.get('loan_periods_per_year', financing.get('periods_per_year', 4))
    trainer.output_dir = str(fs_path(destination))
    trainer.file_prefix = manifest['file_prefix']
    trainer._best_policy = best
    trainer.final_policy_selection = None
    trainer.iteration_logs = []
    trainer.rollout_training_diagnostics = []
    trainer.training_stop_diagnostic = {'reason': args.recovery_reason, 'bellman_convergence_claimed': False}
    trainer._restore_best_policy()
    payload = read_json(args.run_dir / 'run_stage_records.json', {'forwards': [], 'logs': []})
    payload.setdefault('failed_forwards', [])
    export_selected(trainer, payload, destination, args.recovery_reason)
    write_json(args.run_dir / 'run_stage_records.json', payload)
    state = read_json(args.run_dir / 'run_state.json', {})
    recovered_status = ('cancelled' if 'cancel' in args.recovery_reason else
                        'time_budget' if 'time_budget' in args.recovery_reason else 'error_recovered')
    state.update(status=recovered_status,
                 phase='recovered', updated_at_utc=timestamp(),
                 selected_results_dir=str(destination), final_policy_selection=trainer.final_policy_selection,
                 has_complete_selected_policy=True,
                 hard_stop_used=args.recovery_reason == 'hard_time_budget',
                 training_stop_diagnostic=trainer.training_stop_diagnostic,
                 **forward_counts(payload, trainer.n_stages))
    write_json(args.run_dir / 'run_state.json', state)


def analyze(args):
    script = ROOT / 'scripts' / 'analyze_baseline_run.py'
    if not fs_path(script).exists():
        return {'status': 'pending', 'reason': 'analysis_script_not_ready'}
    state = read_json(args.run_dir / 'run_state.json', {})
    command = [sys.executable, '-B', str(script), '--run-dir', str(args.run_dir),
               '--baseline-dir', str(args.baseline_dir), '--output-dir', str(args.run_dir / 'analysis')]
    if state.get('status') != 'completed':
        command.append('--partial')
    with fs_path(args.run_dir / 'analysis_process.log').open('w', encoding='utf-8') as log:
        result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
    return {'status': 'completed' if result.returncode == 0 else 'error',
            'returncode': result.returncode, 'finished_at_utc': timestamp()}


def supervise(args):
    manifest = read_json(args.run_dir / 'run_manifest.json')
    hard = dt.datetime.fromisoformat(manifest['hard_stop_utc'])
    command = [sys.executable, '-u', '-B', str(Path(__file__).resolve()), '--worker',
               '--run-dir', str(args.run_dir), '--baseline-dir', str(args.baseline_dir)]
    with fs_path(args.run_dir / (manifest['file_prefix'] + '_console_output.log')).open('w', encoding='utf-8') as log:
        child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        write_json(args.run_dir / 'process_identity.json', {
            'supervisor_pid': os.getpid(), 'worker_pid': child.pid, 'started_at_utc': timestamp(),
            'command': command})
        hard_stop = False
        try:
            while child.poll() is None:
                remaining = (hard - utcnow()).total_seconds()
                if remaining <= 0:
                    break
                time.sleep(min(20, remaining))
            if child.poll() is None:
                hard_stop = True
                child.terminate()
                child.wait(timeout=60)
        except Exception:
            state = read_json(args.run_dir / 'run_state.json', {})
            state.update(status='error', supervisor_error=traceback.format_exc(), updated_at_utc=timestamp())
            write_json(args.run_dir / 'run_state.json', state)
        state = read_json(args.run_dir / 'run_state.json', {})
        if child.returncode and state.get('status') not in ('error', 'time_budget'):
            state.update(status='error', error=f'worker_exit_code={child.returncode}', updated_at_utc=timestamp())
            write_json(args.run_dir / 'run_state.json', state)
        checkpoint = args.run_dir / (manifest['file_prefix'] + '_best_policy.pkl')
        if child.poll() is not None and fs_path(checkpoint).exists() and not state.get('has_complete_selected_policy'):
            try:
                subprocess.run([sys.executable, '-u', '-B', str(Path(__file__).resolve()), '--recover',
                                '--run-dir', str(args.run_dir), '--baseline-dir', str(args.baseline_dir),
                                '--recovery-reason', 'hard_time_budget' if hard_stop else 'worker_error_recovery'],
                               cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=600, check=True)
            except Exception:
                state = read_json(args.run_dir / 'run_state.json', {})
                state.update(status='error', recovery_error=traceback.format_exc(), updated_at_utc=timestamp())
                write_json(args.run_dir / 'run_state.json', state)
    try:
        analysis = analyze(args)
    except Exception:
        analysis = {'status': 'error', 'error': traceback.format_exc()}
    state = read_json(args.run_dir / 'run_state.json', {})
    state['analysis'] = analysis
    state['supervisor_finished_at_utc'] = timestamp()
    write_json(args.run_dir / 'run_state.json', state)
    print(json.dumps(state, ensure_ascii=False), flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--prepare', action='store_true')
    modes.add_argument('--worker', action='store_true')
    modes.add_argument('--recover', action='store_true')
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--baseline-dir', type=Path, default=ROOT / 'ParaTestResult/adp_stability_validation/credit10000000')
    parser.add_argument('--deadline', default='2026-10-10T12:29:18+00:00')
    parser.add_argument('--runtime-hours', type=float, default=None,
                        help='准备时刻起的求解运行上限；设置后不使用交付期限减2小时的旧口径。')
    parser.add_argument('--shutdown-grace-minutes', type=float, default=10.0,
                        help='runtime模式在硬截止前停止新求解的分钟数，默认10。')
    parser.add_argument('--credit-limit', type=float, default=10000000)
    parser.add_argument('--p-o', type=float, default=10)
    parser.add_argument('--prefix', default='baseline_adp')
    parser.add_argument('--recovery-reason', default='hard_time_budget')
    args = parser.parse_args()
    args.run_dir = args.run_dir.resolve()
    args.baseline_dir = args.baseline_dir.resolve()
    return args


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    args = parse_args()
    if args.prepare:
        prepare(args)
    elif args.worker:
        raise SystemExit(worker(args))
    elif args.recover:
        recover(args)
    else:
        supervise(args)


if __name__ == '__main__':
    main()

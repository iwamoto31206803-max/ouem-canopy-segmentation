"""D8 matched learning-rate experiment and shared step-0 assessment."""
import argparse
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

import d6b_relay as relay
import d6b_train as legacy
import research_cuda as training
from canopy_cpu_inference import new_model
from d6a3_produce import canonical, identifier, need, pinned, plain
from d6a_research_qa import digest, sha, strict_json
from d6b_bundle import CONTROL_LIMIT, D7_FRESH, D7_GROUPS, D7_ID, D7_SCHEMA, D7_TRAIN, read_bundle
from d8b_eval import COHORTS, compare
from m1_4_bounded_overfit import finite_parameters, fingerprint
from m1_6_colab_gpu_smoke import cuda_memory
from r1_dataset import safe_path
from r2_train import _checkpoint, make_plan
from research_val18_recovery import verified_load

KIND = 'OUEM_D8_SEGMENTED_V1'
SCHEMA = 'ouem-d8-pair-v1'
ARCHITECTURE = 'Aerial_SwinB_SI/official-FPN/SEGMENT-2'
SEED_MANIFEST = legacy.REPO / 'config/ouem_canopy_poc_v0.1.json'
CADENCE = 824
SECONDS = 1800
RESERVE = 300
MAX_VRAM = 12 * 1024**3
HIGH, LOW = 3e-5, 3e-6
ARCHIVED_STEP0 = {
    'fresh_val25': dict(tree_iou=.668058, recall=.740152, precision=.872751),
    'historical_val18': dict(tree_iou=.629356, recall=.691641, precision=.874824),
}


def seed_pin():
    manifest = strict_json(SEED_MANIFEST.read_bytes())
    return dict(manifest['checkpoint'], model_fingerprint=manifest['model_fingerprint'],
                architecture=ARCHITECTURE, initializer_sha256=training.INITIALIZER)


def load_seed(folder, pin, factory=new_model):
    """Authenticate D7 lineage, then copy only the strict model state."""
    receipt = relay.verify(folder, pin['receipt_sha256'])
    details = receipt['details']
    member = receipt['files']['checkpoint.pth']
    need(details['kind'] == 'checkpoint' and details['run_id'] == pin['run_id']
         and details['completed'] == pin['step'] and details['binding_sha256'] == pin['binding_sha256']
         and member == {'sha256': pin['sha256'], 'size': pin['size']}, 'D7 seed receipt binding')
    state = verified_load(safe_path(folder, 'checkpoint.pth'), member['sha256'], member['size'], torch)
    binding, schedule = state['binding'], state['schedule']
    need(state['kind'] == binding['kind'] == legacy.D7_KIND and state['completed'] == pin['step']
         and binding['run_id'] == pin['run_id'] and identifier(binding) == pin['binding_sha256']
         and binding['initializer_sha256'] == pin['initializer_sha256']
         and pin['architecture'] == ARCHITECTURE
         and identifier(schedule) == binding['schedule_sha256']
         and state['next_item'] == legacy.next_item(schedule, pin['step'])
         and all(state[key] == details[key] for key in ('session', 'parent', 'environment')),
         'D7 seed checkpoint or initializer lineage')
    parameters = state['model']
    need(fingerprint(parameters) == state['fingerprints']['model'] == pin['model_fingerprint'],
         'D7 seed model fingerprint')
    del state
    model = factory()
    model.load_state_dict(parameters, strict=True)
    finite_parameters(model)
    need(fingerprint(model.state_dict()) == pin['model_fingerprint'], 'Loaded seed model fingerprint')
    return model


def make_pair(spec, bundle_pin, data, historical, commit, run_ids):
    """The only real plan uses one full pass and the frozen D7 bundle reader."""
    groups = {row['oam_id'] for row in data.samples.values() if row['split'] == 'train'}
    need(spec['schema'] == D7_SCHEMA and spec['initializer_sha256'] == training.INITIALIZER
         and data.identity['dataset_id'] == D7_ID and len(groups) == D7_GROUPS
         and sum(row['split'] == 'train' for row in data.samples.values()) == D7_TRAIN
         and sum(row['split'] == 'val' for row in data.samples.values()) == D7_FRESH
         and [row['image_id'] for row in historical.entries] == list(training.VAL)
         and all(len(data.crop_positions[i]) == 1 for i in data.samples), 'Fixed D8 data and cohorts')
    return pair_plan(bundle_pin, data, historical, commit, run_ids, seed_pin(),
                     total=D7_TRAIN, cadence=CADENCE)


def pair_plan(bundle_pin, data, historical, commit, run_ids, seed, *, total, cadence):
    """The shorter budgets are used by synthetic tests and the isolated smoke."""
    need(set(run_ids) == {'A', 'B'} and all(legacy.valid_id(i) for i in run_ids.values())
         and len({i.casefold() for i in run_ids.values()}) == 2
         and all(i.casefold() != seed['run_id'].casefold() for i in run_ids.values())
         and type(total) is int and type(cadence) is int and total >= 2 and cadence > 0
         and total % cadence == 0
         and digest(bundle_pin), 'D8 run IDs, cadence or bundle pin')
    schedule = make_plan(data, seed=0, steps=total)
    schedule['config'] = {k: v for k, v in schedule['config'].items() if k not in ('lr', 'weight_decay')}
    schedule['historical_val'] = historical.entries
    common = dict(kind=KIND, commit=commit, bundle_sha256=bundle_pin, bundle_data=data.identity,
                  historical_val=historical.identity, seed=seed, schedule_sha256=identifier(schedule),
                  config=dict(total=total, save_every=cadence, eval_every=cadence, seed=0, batch=1,
                              precision='FP32', amp=False, tf32=False, augmentation=False,
                              optimizer='AdamW', loss='unweighted_ce',
                              adamw=dict(training.ADAMW, lr=HIGH, betas=list(training.ADAMW['betas']))))
    return dict(schema=SCHEMA, schedule=schedule, arms={
        arm: dict(common, arm=arm, run_id=run_ids[arm],
                  policy=dict(kind=kind, start=HIGH, end=end))
        for arm, kind, end in [('A', 'constant', HIGH), ('B', 'cosine', LOW)]})


def learning_rate(binding, update):
    total, policy = binding['config']['total'], binding['policy']
    need(type(update) is int and 1 <= update <= total, 'D8 global update out of range')
    need(policy['kind'] in ('constant', 'cosine'), 'D8 learning rate policy')
    if policy['kind'] == 'constant' or update == 1:
        return policy['start']
    start, end = policy['start'], policy['end']
    return end + (start - end) * (1 + math.cos(math.pi * (update - 1) / (total - 1))) / 2


def next_rate(binding, step):
    return learning_rate(binding, step + 1) if step < binding['config']['total'] else None


def fresh_state(model, binding, device):
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    if device == 'cuda':
        torch.cuda.manual_seed_all(0)
    model.to(device=device, dtype=torch.float32).requires_grad_(True).train()
    optimizer = torch.optim.AdamW(model.parameters(), **binding['config']['adamw'])
    need(not optimizer.state, 'D8 optimizer must start empty')
    return optimizer


def evaluate(model, data, historical, schedule, device, dest, resource, panels=False):
    for name, reader, entries in zip(COHORTS, (data, historical),
                                     (schedule['val'], schedule['historical_val']), strict=True):
        folder = dest / name
        folder.mkdir()

        def panel(item, *arrays):
            training.save_panel(folder / f"{item['image_id']}.png", *arrays)
            resource()

        result = training.evaluate(model, reader, entries, entries, device, panel if panels else None)
        result.pop('caveats')
        legacy.json_new(folder / 'metrics.json', dict(result, cohort=name))
        resource()


def resources(device):
    if device == 'cuda':
        need(torch.cuda.max_memory_reserved() <= MAX_VRAM, 'Reserved CUDA memory exceeds ceiling')
        return cuda_memory(torch)
    return {}


def record_cuda_libraries(dest, device, profile):
    if device == 'cuda':
        from d8b_runtime import current_libraries, current_provider_driver

        libraries = current_libraries()
        need(all(key in libraries and libraries[key]['sha256'] == value
                 for key, value in profile['mapped_libraries'].items()), 'D8 CUDA library identity changed')
        legacy.json_new(dest / 'mapped-libraries.json', libraries)
        if 'provider_driver' in profile:
            driver = current_provider_driver(profile['driver'])
            need(driver['identity'] == profile['provider_driver'], 'D8 NVIDIA driver library identity changed')
            legacy.json_new(dest / 'driver-libraries.json', driver)


def start_pins(model, optimizer, device):
    return legacy.state_pins(model.state_dict(), optimizer.state_dict(), legacy.rng(device))


def step_zero(data, historical, pair, model, device, environment, output, backup, protected=(),
              archived=None):
    """Write a single shared assessment, with exact start state for both arms."""
    schedule = pair['schedule']
    fingerprints = {}
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    for arm, binding in pair['arms'].items():
        fingerprints[arm] = start_pins(model, fresh_state(model, binding, device), device)
        need(fingerprints[arm]['model'] == binding['seed']['model_fingerprint'], 'D8 start model identity')
    need(fingerprints['A'] == fingerprints['B'], 'D8 starts differ')
    output, backup = legacy.validate_sessions(output, backup, protected)
    details = dict(kind='d8-step-zero', pair_sha256=identifier(pair), environment=environment,
                   fingerprints=fingerprints['A'])
    try:
        evaluate(model, data, historical, schedule, device, output, lambda: resources(device))
        need(fingerprint(legacy.rng(device)) == fingerprints['A']['rng'], 'D8 evaluation changed start RNG')
        record_cuda_libraries(output, device, environment['software'])
        if archived:
            deltas = {}
            for name, fields in archived.items():
                observed = strict_json((output / name / 'metrics.json').read_bytes())['micro']
                deltas[name] = {key: dict(archived=value, observed=observed[key],
                                          difference_pp=100 * (observed[key] - value)
                                          if observed[key] is not None else None)
                                for key, value in fields.items()}
            legacy.json_new(output / 'archived-step-zero-comparison.json', deltas)
        pin = relay.seal(output, details)
        relay.copy(output, pin, backup / 'step-zero')
    except Exception as exc:
        legacy.json_new(output.parent / f'{output.name}-error.json',
                        dict(phase='step-zero', type=type(exc).__name__, message=str(exc)[:4096]))
        raise
    return pin


def read_start(folder, pin, pair, device_profile):
    details = relay.verify(folder, pin)['details']
    need(details['kind'] == 'd8-step-zero' and details['pair_sha256'] == identifier(pair)
         and details['environment']['software'] == device_profile, 'D8 shared start or profile mismatch')
    return details['fingerprints']


def claim_segment(ledger, binding, session, start, parent_pin):
    """One claim per run and start index, including claims left by failure."""
    ledger = plain(ledger)
    need(ledger.is_dir() and legacy.valid_id(session), 'D8 ledger or session identity')
    run = ledger / binding['run_id']
    run.mkdir(exist_ok=True)
    claim = plain(run / f'from-{start:04d}')
    claim.mkdir()
    legacy.json_new(claim / 'claim.json', dict(binding_sha256=identifier(binding),
                    session=session, start=start, parent_receipt_sha256=parent_pin))
    return claim


def segment_timing(started, finished):
    elapsed = finished - started
    return dict(elapsed_seconds=elapsed, time_cap_reached=elapsed >= SECONDS,
                overrun_seconds=max(0, elapsed - SECONDS))


def run_segment(data, historical, pair, arm, model, device, environment, session, output, backup,
                *, ledger, step0, step0_sha, resume=None, receipt_sha=None, protected=(),
                clock=time.monotonic, started=None):
    binding, schedule = pair['arms'][arm], pair['schedule']
    config = binding['config']
    cadence, total = config['save_every'], config['total']
    need(binding['schedule_sha256'] == identifier(schedule) and config['eval_every'] == cadence
         and total == len(schedule['train']) and bool(resume) == bool(receipt_sha)
         and legacy.valid_id(session), 'D8 segment binding or resume inputs')
    started = clock() if started is None else started
    cap = started + SECONDS
    deadline = cap - RESERVE
    fingerprints = read_start(step0, step0_sha, pair, environment['software'])
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    optimizer = fresh_state(model, binding, device)
    parent = None
    if resume:
        parent = legacy.checked_restore(resume, receipt_sha, binding, schedule, session, environment,
                                        model, optimizer, device)
        start = parent['completed']
        boundary = strict_json(safe_path(resume, 'boundary.json').read_bytes())
        need(start % cadence == 0 and start < total and boundary['step0_sha256'] == step0_sha
             and boundary['completed'] == start and boundary['binding'] == binding
             and boundary['next_item'] == legacy.next_item(schedule, start)
             and ('runtime_id' not in environment or (boundary['runtime_id']
                  and boundary['runtime_id'] != environment['runtime_id']))
             and boundary['last_lr'] == learning_rate(binding, start)
             and len(optimizer.param_groups) == 1
             and optimizer.param_groups[0]['lr'] == boundary['last_lr']
             and boundary['next_lr'] == next_rate(binding, start), 'D8 continuation boundary or LR')
    else:
        start = 0
        need(start_pins(model, optimizer, device) == fingerprints, 'D8 fresh state differs from step zero')
    output, backup = legacy.validate_sessions(output, backup, (*protected, ledger, step0,
                                                              *([resume] if resume else [])))
    pending = output / 'pending'
    pending.mkdir()
    completed = start
    phase = 'claim'
    local_receipt = None
    relay_started = None
    try:
        claim = claim_segment(ledger, binding, session, start, receipt_sha)
        phase = 'updates'
        end = start + cadence
        update_started = clock()
        with (pending / 'updates.jsonl').open('xb') as log:
            for item in schedule['train'][start:end]:
                need(clock() < deadline, 'D8 time reserve before update')
                resources(device)
                x, y, _ = data.patch(item, 'train')
                need(clock() < deadline, 'D8 time reserve after reading patch')
                before = clock()
                lr = learning_rate(binding, item['step'])
                optimizer.param_groups[0]['lr'] = lr
                loss = training.update(model, optimizer, x.to(device), y.to(device))
                completed = item['step']
                log.write(canonical(dict(item, lr=optimizer.param_groups[0]['lr'], loss=loss,
                                         seconds=clock() - before, memory=resources(device))))
                log.flush()
            os.fsync(log.fileno())
        with (pending / 'updates.jsonl').open('rb') as log:
            for line, item in zip(log, schedule['train'][start:end], strict=True):
                row = strict_json(line)
                need(line.endswith(b'\n') and row.keys() == item.keys() | {'lr', 'loss', 'seconds', 'memory'}
                     and all(row[k] == v for k, v in item.items())
                     and row['lr'] == learning_rate(binding, item['step']), 'D8 update log or LR mismatch')
        phase = 'evaluation'
        eval_started = clock()
        need(eval_started < deadline, 'D8 time reserve before evaluation')
        evaluate(model, data, historical, schedule, device, pending, lambda: resources(device),
                 panels=completed == total)
        phase = 'checkpoint'
        checkpoint_started = clock()
        need(checkpoint_started < cap, 'D8 time cap before checkpoint')
        record_cuda_libraries(pending, device, environment['software'])
        state = legacy.snapshot(model, optimizer, device, binding, schedule, session, environment, parent, completed)
        need(clock() < cap, 'D8 time cap before checkpoint serialization')
        # Complete a started local publication, including its receipt, even if it crosses the cap.
        _checkpoint(pending / 'checkpoint.pth', state)
        name = f'checkpoint-{completed:04d}'
        legacy.json_new(pending / 'boundary.json',
                        dict(binding=binding, completed=completed, next_item=legacy.next_item(schedule, completed),
                             last_lr=learning_rate(binding, completed), next_lr=next_rate(binding, completed),
                             step0_sha256=step0_sha, elapsed_seconds=clock() - started,
                             update_phase_seconds=eval_started - update_started,
                             evaluation_seconds=checkpoint_started - eval_started,
                             runtime_id=environment.get('runtime_id'),
                             memory=resources(device)))
        source = output / name
        pending.rename(source)
        details = dict(kind='checkpoint', completed=completed, run_id=binding['run_id'],
                       binding_sha256=identifier(binding), session=session, parent=parent, environment=environment)
        pin = relay.seal(source, details)
        local_receipt = dict(name=name, receipt_sha256=pin)
        local_finished = clock()
        phase = 'relay'
        status = 'LOCAL_CHECKPOINT_ONLY'
        relay_status = 'SKIPPED_TIME_CAP'
        finished = local_finished
        if local_finished < cap:
            relay_started = local_finished
            relay.copy(source, pin, backup / name)
            finished = clock()
            relay_status = 'COMPLETE'
            status = 'RUN_COMPLETE' if completed == total else 'SEGMENT_COMPLETE'
        phase = 'result'
        result = dict(status=status, completed=completed, session=session, parent=parent,
                      **local_receipt, checkpoint_phase_seconds=local_finished - checkpoint_started,
                      relay_status=relay_status, relay_seconds=None if relay_started is None else finished - relay_started,
                      **segment_timing(started, finished))
        legacy.json_new(claim / 'local-result.json', result)
        return result
    except Exception as exc:
        failed_at = clock()
        relay_end = finished if phase == 'result' else failed_at
        legacy.json_new(output / 'error.json', dict(phase=phase, type=type(exc).__name__,
                        message=str(exc)[:4096], start=start, completed_in_attempt=completed,
                        local_receipt=local_receipt,
                        relay_seconds=None if relay_started is None else relay_end - relay_started,
                        **segment_timing(started, failed_at)))
        raise


def smoke_inputs(commit):
    """Two local synthetic 224 px windows and an unweighted official Satlas model."""
    from types import SimpleNamespace

    def patch(item, split):
        i = item['image_id']
        need(split == ('train' if i <= 2 else 'val'), 'D8 smoke split')
        x = torch.linspace(0, 1, 224 * 224, dtype=torch.float32).reshape(1, 1, 224, 224)
        x = torch.cat((x, x.flip((-1,)), x.flip((-2,))), dim=1).roll(i * 23, dims=-2)
        return x, (x[:, 0] > .55).long(), {}

    data = SimpleNamespace(identity={'fixture': 'd8-satlas-synthetic-v1'},
                           samples={i: dict(split='train' if i <= 2 else 'val', oam_id=str(i),
                                            grid={'shape': [224, 224]}) for i in (1, 2, 3)},
                           crop_positions={i: [(0, 0)] for i in (1, 2, 3)}, patch=patch)
    val = SimpleNamespace(identity={'fixture': 'd8-satlas-historical-synthetic-v1'},
                          entries=[dict(image_id=4, oam_id='4', crop_xywh=[0, 0, 224, 224])], patch=patch)
    torch.manual_seed(0)
    model = new_model()
    seed = dict(run_id='synthetic-initializer', architecture=ARCHITECTURE,
                model_fingerprint=fingerprint(model.state_dict()))
    return data, val, model, pair_plan(identifier(data.identity), data, val, commit,
                                      {'A': 'smoke-A', 'B': 'smoke-B'}, seed, total=2, cadence=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='mode', required=True)
    for mode in ('plan', 'step-zero', 'segment', 'compare', 'smoke-step-zero', 'smoke-segment'):
        p = commands.add_parser(mode)
        p.add_argument('--campaign', type=Path, required=True,
                       help='Persistent private campaign directory shared by both arms and all sessions')
        if mode in ('plan', 'step-zero', 'segment'):
            p.add_argument('--bundle', type=Path, required=True)
            p.add_argument('--bundle-sha256', required=True)
        if mode == 'plan':
            p.add_argument('--run-a', required=True)
            p.add_argument('--run-b', required=True)
            p.add_argument('--approved-real-inputs', action='store_true')
            continue
        p.add_argument('--plan-sha256', required=mode != 'smoke-step-zero')
        if mode == 'compare' or mode.endswith('segment'):
            p.add_argument('--step-zero', type=Path, required=True)
            p.add_argument('--step-zero-sha256', required=True)
        p.add_argument('--output', type=Path, required=True)
        if mode == 'compare':
            for arm in ('a', 'b'):
                p.add_argument(f'--arm-{arm}', type=Path)
                p.add_argument(f'--arm-{arm}-sha256')
            continue
        p.add_argument('--backup', type=Path, required=True)
        p.add_argument('--approved-gpu', action='store_true')
        p.add_argument('--profile', type=Path, required=True)
        p.add_argument('--profile-sha256', required=True)
        p.add_argument('--scratch', type=Path, required=True)
        p.add_argument('--runtime-id', required=True)
        if mode in ('step-zero', 'segment'):
            p.add_argument('--seed-checkpoint', type=Path)
            p.add_argument('--drive-free-bytes', type=int, required=True)
        if mode.endswith('segment'):
            p.add_argument('--session', required=True)
            p.add_argument('--resume', type=Path)
            p.add_argument('--receipt-sha256')
        if mode == 'segment':
            p.add_argument('--arm', choices=('A', 'B'), required=True)
            p.add_argument('--reviewed-step-zero-sha256', required=True)
    args = parser.parse_args()
    mode = args.mode
    campaign = plain(args.campaign)
    plan_path, ledger = campaign / 'pair.json', campaign / 'claims'
    if mode == 'compare':
        pair = pinned(plan_path, args.plan_sha256)
        need(pair['schema'] == SCHEMA, 'D8 plan schema')
        arms = {}
        for arm, path, pin in [('A', args.arm_a, args.arm_a_sha256), ('B', args.arm_b, args.arm_b_sha256)]:
            need(bool(path) == bool(pin), 'D8 comparison path requires its receipt pin')
            if path:
                arms[arm] = (path, pin)
        destination = plain(args.output)
        inputs = (legacy.REPO, campaign, args.step_zero, *(folder for folder, _ in arms.values()))
        need(not any(destination.is_relative_to(plain(folder)) for folder in inputs),
             'D8 comparison output overlaps code, campaign or evidence')
        legacy.json_new(destination, compare(pair, args.step_zero, args.step_zero_sha256, arms))
        return

    commit = legacy.git('rev-parse', 'HEAD')
    need(not legacy.git('status', '--porcelain'), 'Pinned clean Git checkout required')
    smoke = mode.startswith('smoke-')
    if mode == 'plan':
        need(args.approved_real_inputs, 'D8 frozen bundle access requires separate owner authorization')
    else:
        from d8b_runtime import live_profile

        need(args.approved_gpu, 'This phase requires separate owner GPU authorization')
        approved = pinned(args.profile, args.profile_sha256)
        environment = live_profile(args.runtime_id, args.scratch)
        need(all(environment[key] == approved[key] for key in ('runtime_id', 'software', 'boot_id')),
             'D8 live profile differs from fresh-process preflight')
        if not smoke:
            floor = 9_000_000_000 if mode == 'step-zero' else 4_000_000_000
            need(args.drive_free_bytes >= floor, 'D8 Drive free capacity below the approved plan')
            if mode == 'segment':
                need(args.reviewed_step_zero_sha256 == args.step_zero_sha256,
                     'D8 owner-reviewed step-zero pin required')
    started = time.monotonic()

    protected = (campaign,)
    if smoke:
        data, historical, model, pair = smoke_inputs(commit)
    else:
        control = safe_path(args.bundle, 'bundle.json')
        need(control.stat().st_size <= CONTROL_LIMIT, 'D8 bundle control size')
        need(pinned(control, args.bundle_sha256)['schema'] == D7_SCHEMA, 'D8 requires the frozen D7 bundle')
        spec, data, historical = read_bundle(args.bundle)
        protected += (args.bundle,)
        run_ids = ({'A': args.run_a, 'B': args.run_b} if mode == 'plan' else
                   {k: v['run_id'] for k, v in pinned(plan_path, args.plan_sha256)['arms'].items()})
        pair = make_pair(spec, args.bundle_sha256, data, historical, commit, run_ids)
    if mode in ('plan', 'smoke-step-zero'):
        need(not campaign.is_relative_to(legacy.REPO) and not legacy.REPO.is_relative_to(campaign)
             and (smoke or (not campaign.is_relative_to(plain(args.bundle))
                            and not plain(args.bundle).is_relative_to(campaign))),
             'D8 campaign overlaps code or inputs')
        campaign.mkdir()
        ledger.mkdir()
        legacy.json_new(plan_path, pair)
        print('D8 plan SHA:', sha(plan_path), 'ordered schedule SHA:', identifier(pair['schedule']), flush=True)
        if mode == 'plan':
            return
    else:
        need(pair == pinned(plan_path, args.plan_sha256), 'Frozen D8 plan mismatch')
    if not smoke:
        resume = mode == 'segment' and args.resume
        need(bool(args.seed_checkpoint) != bool(resume), 'D8 needs the seed only for a new start')
        if args.seed_checkpoint:
            model = load_seed(args.seed_checkpoint, pair['arms']['A']['seed'])
            protected += (args.seed_checkpoint,)
        else:
            model = new_model()
    protected += (args.profile,)
    if mode.endswith('step-zero'):
        pin = step_zero(data, historical, pair, model, 'cuda', environment, args.output, args.backup,
                        protected, archived=None if smoke else ARCHIVED_STEP0)
        print('D8 shared step-zero receipt SHA:', pin, flush=True)
    else:
        result = run_segment(data, historical, pair, 'B' if smoke else args.arm, model, 'cuda',
                             environment, args.session, args.output, args.backup, ledger=ledger,
                             step0=args.step_zero, step0_sha=args.step_zero_sha256, resume=args.resume,
                             receipt_sha=args.receipt_sha256, protected=protected, started=started)
        print(canonical(result).decode(), end='', flush=True)


if __name__ == '__main__':
    main()

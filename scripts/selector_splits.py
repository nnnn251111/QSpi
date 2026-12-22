"""Freeze selector-only evaluation splits without changing the policy dataset."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'outputs/mainline_20261214'
HARD = [126, 140, 157, 163, 166]


def check_disjoint(selection, splits):
    rows = {r['episode_index']: r for r in selection['rows']}
    seen_ids, seen_groups, seen_hashes = set(), set(), set()
    for name in ('train', 'development', 'test'):
        ids = splits[name]
        if len(ids) != len(set(ids)):
            raise ValueError(f'Duplicate episode in {name}')
        groups = {rows[e]['duplicate_group'] for e in ids}
        hashes = {rows[e]['content_sha256'] for e in ids}
        if seen_ids.intersection(ids) or seen_groups & groups or seen_hashes & hashes:
            raise ValueError(f'Episode, duplicate group or content leakage in {name}')
        seen_ids.update(ids); seen_groups.update(groups); seen_hashes.update(hashes)


def build_manifest(run=RUN):
    from selector_training import records_for
    selection = json.loads((run / 'selection.json').read_text())
    roots = [run / 'terminal_teacher_apple', run / 'terminal_teacher_reserve_apple']
    eligible, excluded = [], []
    reports = {}
    for root in roots:
        for p in root.glob('shard_*/report.json'):
            for row in json.loads(p.read_text()):
                reports[row['episode']] = row
    for eid in selection['splits']['reserve']:
        if eid in HARD:
            continue
        try:
            records_for([eid], roots)
            if reports.get(eid, {}).get('status') != 'anchored':
                raise ValueError('No anchored teacher report')
            eligible.append(eid)
        except (ValueError, FileNotFoundError) as exc:
            excluded.append({'episode': eid, 'reason': str(exc)})
    test = sorted(eligible)
    development = sorted(selection['splits']['validation'] + HARD)
    if len(test) < 10:
        raise ValueError('Need at least 10 labeled reserve episodes for final test')
    # The reserve pool was reviewed in earlier projects; keep it out of training controls anyway.
    splits = {'train': selection['splits']['train'], 'development': development,
              'hard_cases': HARD, 'test': test}
    check_disjoint(selection, splits)
    if len(splits['train']) != 70 or len(development) != 15:
        raise ValueError('Expected 70 train / 15 development episodes including all hard cases')
    return {'splits': splits, 'excluded_unlabeled': excluded,
            'protocol': 'Original validation plus all hard cases drive checkpoint selection and early stopping. Labeled reserves are final-only for this Qwen run. Reserves were reviewed in other experiments, so not a project-wide blind test.',
            'selector_only': True, 'policy_selection_unchanged': True,
            'mask_quality': 'First-frame identity labels only; incomplete video masks are not certified for policy training.'}


def main():
    manifest = build_manifest()
    path = RUN / 'selector_evaluation_splits_v3.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise SystemExit('Existing frozen selector split differs; refusing to overwrite.')
    path.write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()

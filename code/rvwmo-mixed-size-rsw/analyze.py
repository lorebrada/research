"""Summarize a search-<kind>.jsonl file: for each ordered pair of models,
the number of tests where the first allows a state the second forbids."""
import json
import sys
import collections


def load(path):
    return [json.loads(l) for l in open(path)]


def summary(recs):
    st = collections.Counter(r['status'] for r in recs)
    cnt = collections.Counter()
    ex = collections.defaultdict(list)
    for r in recs:
        for k in r.get('diffs', {}):
            if not k.endswith('#'):
                cnt[k] += 1
                if len(ex[k]) < 4:
                    ex[k].append(r['name'])
    return st, cnt, ex


if __name__ == '__main__':
    for path in sys.argv[1:]:
        recs = load(path)
        st, cnt, ex = summary(recs)
        print(path, dict(st))
        for k, v in sorted(cnt.items()):
            print('  %-14s %5d   e.g. %s' % (k, v, ', '.join(ex[k][:3])))

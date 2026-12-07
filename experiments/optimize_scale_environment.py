"""Build an opt-in NumPy environment; never rewrite archived run snapshots.

Dynamic draws retain their distribution, not the legacy RNG ordering.
PPO, rewards, observations, and action/energy rules are unchanged.
"""
import argparse
from pathlib import Path

ARRAY_DIRT = '''
def numpy_json_value(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f'Cannot serialize {type(value).__name__}')

class ArrayDirt:
    def __init__(self, values):
        self.keys = tuple(values)
        self.index = {p:i for i,p in enumerate(self.keys)}
        self.data = np.array(list(values.values()), dtype=float)
    def __getitem__(self, p):
        return self.data[self.index[p]]
    def __setitem__(self, p, value):
        self.data[self.index[p]] = value
    def values(self):
        return self.data
    def items(self):
        return zip(self.keys, self.data)
    def get(self, p, default=None):
        return self[p] if p in self.index else default
'''

def optimize(source):
    assert 'class ArrayDirt' not in source
    source = source.replace('class StandaloneCleaningRobotEnv', ARRAY_DIRT+'\n\nclass StandaloneCleaningRobotEnv', 1)
    source = source.replace('json.dumps(value,indent=2)', 'json.dumps(value,indent=2,default=numpy_json_value)')
    original = 'self.dirt = {p:int(map_rng.choice(4,p=c.initial_dirt_probs)) for p in self.cleanable_cells}'
    assert original in source
    source = source.replace(original, original.replace('= {', '= ArrayDirt({')+')')
    source = source.replace('sum(self.dirt.values())', 'float(self.dirt.data.sum())')
    source = source.replace('sum(d==0 for d in self.dirt.values())', 'int(np.count_nonzero(self.dirt.data==0))')
    source = source.replace('sum(d<=c.near_clean_fraction*c.dmax for d in self.dirt.values())', 'int(np.count_nonzero(self.dirt.data<=c.near_clean_fraction*c.dmax))')
    start = source.find('        for p in self.cleanable_cells:\n            d = self.dirt[p]\n')
    if start >= 0:
        end = source.index('        after =',start)
        source = source[:start]+'''        # Independent per-cell Bernoulli growth, vectorized. RNG order differs.
        rng = self.np_random
        selected = np.flatnonzero(rng.random(len(self.cleanable_cells)) < c.dirt_spawn_probability)
        if selected.size:
            d = self.dirt.data[selected]
            category = np.where(d==0, 0, np.where(d<.4*c.dmax, 1, np.where(d<.8*c.dmax, 2, 3)))
            increments = np.asarray(c.dirt_weights)[category] * rng.uniform(*c.dirt_increment, size=selected.size)
            updated = np.minimum(c.dmax, d + increments)
            self.dirt.data[selected] = updated
            exogenous = float((updated-d).sum())
'''+source[end:]
    compile(source,'optimized_env','exec')
    return source

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('destination',type=Path)
    args=p.parse_args()
    args.destination.parent.mkdir(parents=True,exist_ok=True)
    args.destination.write_text(optimize(args.source.read_text()),encoding='utf-8')

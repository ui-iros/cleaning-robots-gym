"""Extend locked C1 tests across training seeds and grid size."""
import ast
import argparse
import copy
import json
from pathlib import Path

root = Path(__file__).resolve().parent / 'kaggle'
base_slug = 's2-4x4-c1-gae0995-scale001-seed0-5m'
template = json.loads((root/base_slug/'run.ipynb').read_text(encoding='utf-8-sig'))
metadata = json.loads((root/base_slug/'kernel-metadata.json').read_text())
jobs = [(4, s, 'chevin77' if s < 6 else 'moochy') for s in range(2,10)]
jobs += [(7,0,'chevin77'), (7,1,'moochy')]
parser = argparse.ArgumentParser()
parser.add_argument('--remaining-7x7', action='store_true')
if parser.parse_args().remaining_7x7:
    jobs = [(7,s,'chevin77' if s < 6 else 'moochy') for s in range(2,10)]
for grid, seed, owner in jobs:
    budget = 5000000 if grid == 4 else 10000000
    slug = f's2-{grid}x{grid}-c1-gae0995-scale001-seed{seed}-{budget//1000000}m'
    nb = copy.deepcopy(template)
    for cell in nb['cells']:
        if cell['cell_type'] != 'code':
            continue
        tree = ast.parse(''.join(cell['source']))
        config_found = args_found = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'write_text':
                if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value,str):
                    value = node.args[0].value
                    if value.startswith('{'):
                        cfg = json.loads(value)
                        cfg['grid_size'] = grid
                        assert cfg['max_steps'] == 500
                        assert cfg['stay_cost'] == cfg['blocked_move_penalty'] == 0
                        node.args[0] = ast.Constant(json.dumps(cfg))
                        config_found = True
            if isinstance(node, ast.List):
                try:
                    args = ast.literal_eval(node)
                except (ValueError, TypeError):
                    continue
                if '--timesteps' in args:
                    for key, value in [('--grid',str(grid)),('--seed',str(seed)),('--timesteps',str(budget)),('--run-name',slug)]:
                        args[args.index(key)+1] = value
                    node.elts = [ast.Constant(v) for v in args]
                    args_found = True
        assert config_found and args_found
        code = ast.unparse(ast.fix_missing_locations(tree))+'\n'
        compile(code,slug,'exec')
        cell['source'] = code.splitlines(True)
    folder = root/slug
    folder.mkdir(exist_ok=True)
    (folder/'run.ipynb').write_text(json.dumps(nb),encoding='utf-8')
    meta = dict(metadata,id=f'{owner}/{slug}',title=slug.replace('-',' '))
    (folder/'kernel-metadata.json').write_text(json.dumps(meta),encoding='utf-8')
    print(meta['id'])

"""Correctness checks and repeatable local environment-only throughput benchmark."""
import json
import time
import numpy as np
from scale50_diagnostics import ROOT, load_env
from optimize_scale_environment import optimize

def make(stage, fast=False):
    slug = f's{stage}-50x50-discharge1p0-s0-10m'
    source = (ROOT/'kaggle'/slug/'train.py').read_text()
    ns = load_env(optimize(source) if fast else source)
    cfg = ns['TaskConfig'](**json.loads((ROOT/'kaggle'/slug/'task.json').read_text()))
    return ns['StandaloneCleaningRobotEnv'](cfg)

class ConstantRNG:
    """Coupled draws to compare every transition rule despite RNG reordering."""
    def random(self, size=None):
        return .25 if size is None else np.full(size,.25)
    def uniform(self, low, high, size=None):
        return (low+high)/2 if size is None else np.full(size,(low+high)/2)

def compare(a,b,actions):
    for action in actions:
        x,y=a.step(int(action)),b.step(int(action))
        np.testing.assert_allclose(x[0],y[0],rtol=0,atol=1e-6)
        np.testing.assert_allclose(x[1],y[1],rtol=1e-10,atol=1e-10)
        assert x[2:4]==y[2:4]
        for k in x[4]:
            if isinstance(x[4][k],dict):
                for key in x[4][k]:
                    np.testing.assert_allclose(x[4][k][key],y[4][k][key],atol=1e-9)
            elif isinstance(x[4][k],str):
                assert x[4][k]==y[4][k]
            else:
                np.testing.assert_allclose(x[4][k],y[4][k],atol=1e-9)

def main():
    checks=[]
    actions=np.random.default_rng(1).integers(0,7,1500)
    a,b=make(1),make(1,True)
    a.reset(seed=2026);b.reset(seed=2026)
    compare(a,b,actions)
    checks.append('Static: 1500 identical-action transitions match obs/reward/info')
    for probability in (0.,.5,1.):
        a,b=make(2),make(2,True)
        for env in (a,b):
            env.reset(seed=2026)
            env.config.dirt_spawn_probability=probability
            env._np_random=ConstantRNG()
        compare(a,b,actions[:150])
    checks.append('Dynamic: coupled RNG matches action, growth, reward and metrics at p=0,0.5,1')
    a=make(2,True);a.reset(seed=42)
    initial=np.array(list(a.dirt.values()))
    cat=np.where(initial==0,0,np.where(initial<.4*a.config.dmax,1,np.where(initial<.8*a.config.dmax,2,3)))
    # Low increments in saved config do not clip except already-saturated cells (weight zero).
    expected=a.config.dirt_spawn_probability*np.sum(np.array(a.config.dirt_weights)[cat])*np.mean(a.config.dirt_increment)
    increments=[]
    for _ in range(2000):
        a.dirt.data[:]=initial
        increments.append(a.step(6)[4]['exogenous_added'])
    se=float(np.std(increments,ddof=1)/np.sqrt(len(increments)))
    assert abs(np.mean(increments)-expected)<6*se
    checks.append('Dynamic: mean spawn mass within 6 standard errors of analytical expectation')
    runs=[]
    for stage in (1,2):
        for fast in (False,True):
            env=make(stage,fast);env.reset(seed=2026)
            times=[]
            for repeat in range(3):
                start=time.perf_counter()
                for action in actions[:1000]: env.step(int(action))
                times.append(time.perf_counter()-start)
            runs.append(dict(stage=stage,optimized=fast,seconds_per_1000=float(np.median(times))))
    result=dict(scope='Local environment step only; no PPO or subprocess overhead; not Kaggle ETA',checks=checks,runs=runs,
                dynamic_mass=dict(expected=expected,observed=float(np.mean(increments)),standard_error=se))
    out=ROOT/'reports/stage1_scale_followup/environment_benchmark.json'
    out.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()

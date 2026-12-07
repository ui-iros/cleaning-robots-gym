"""Diagnostic-only training: energy-free coverage and progressive low-battery starts."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
source=(ROOT/'kaggle/s1-50x50-stability-lr5e5-s0-10m/train.py').read_text()
source=source.replace('class TaskConfig:\n','class TaskConfig:\n    return_curriculum: bool = False\n',1)
source=source.replace('        self.action_space = spaces.Discrete(7)', '''        self.curriculum_radius = 2
        self.dock_distances = {self.dock:0}
        queue = deque([self.dock])
        while queue:
            p=queue.popleft()
            for dr,dc in self.DELTAS:
                q=p[0]+dr,p[1]+dc
                if self._valid(q) and q not in self.dock_distances:
                    self.dock_distances[q]=self.dock_distances[p]+1
                    queue.append(q)
        self.action_space = spaces.Discrete(7)''',1)
source=source.replace('    def reset(self,*,seed=None,options=None):','''    def set_curriculum_progress(self, progress):
        radii = [2,5,10,25,2*(self.rows-1)]
        self.curriculum_radius = min(2*(self.rows-1), radii[min(4,int(progress*5))])

    def reset(self,*,seed=None,options=None):''',1)
source=source.replace('        self.reset_battery = self.battery','''        if c.return_curriculum:
            candidates=[p for p,d in self.dock_distances.items() if 0<d<=self.curriculum_radius]
            self.pos=candidates[int(self.np_random.integers(len(candidates)))]
            # Enough energy for a shortest return, plus 1-3 cleaning actions.
            distance=self.dock_distances[self.pos]
            self.battery=min(c.capacity, distance*c.move_energy[0]+float(self.np_random.uniform(1.,3.))*c.clean_energy[0])
        self.reset_battery = self.battery
        self.reset_position = self.pos''',1)
source=source.replace("'initial_battery':self.reset_battery}","'initial_battery':self.reset_battery, 'initial_position':self.reset_position}")
source=source.replace("self.config, self.out, self.freq = TaskConfig(**{**asdict(config), 'initial_battery':(100.,100.)}), out, freq", "self.config, self.out, self.freq = TaskConfig(**{**asdict(config), 'initial_battery':(100.,100.), 'return_curriculum':False}), out, freq\n        self.use_return_curriculum = config.return_curriculum")
source=source.replace('    def _on_rollout_start(self):\n', '''    def _on_rollout_start(self):
        if self.use_return_curriculum:
            self.training_env.env_method('set_curriculum_progress',self.num_timesteps/self.total_timesteps)
''',1)
source=source.replace('initial_battery=env.reset_battery,horizon=', 'initial_position=env.reset_position,initial_battery=env.reset_battery,horizon=')
helper='''
def standard_config(config, horizon):
    factor=.01 if config.grid_size==50 else 1.
    return TaskConfig(**{**asdict(config),'return_curriculum':False,'initial_battery':(100.,100.),
             'move_energy':(factor,factor),'clean_energy':(2*factor,2*factor),
             'stay_energy':(.1*factor,.1*factor),'max_steps':horizon})

'''
source=source.replace('def write_json(path,value):',helper+'def write_json(path,value):',1)
source=source.replace("common_config = TaskConfig(**{**asdict(config), 'max_steps': 10000, 'initial_battery':(100.,100.)})",'common_config = standard_config(config,10000)')
source=source.replace("conditions={'native':config, 'standard_b100':TaskConfig(**{**asdict(config),\n                    'initial_battery':(100.,100.), 'max_steps':standard_horizon})}","conditions={'native':config, 'standard_b100':standard_config(config,standard_horizon)}")
source=source.replace("manifest = dict(environment_implementation=", "manifest = dict(diagnostic_training=True, curriculum_schedule='20% budget per radius: 2,5,10,25,max; applies at reset' if config.return_curriculum else None, environment_implementation=",1)
compile(source,'diagnostic_training','exec')
# Reuse the validated notebook packaging workflow with different config variants.
builder=(ROOT/'prepare_scale_cost_exploration.py').read_text()
start=builder.index('source=');end=builder.index('jobs=[]')
builder=builder[:start]+"source=diagnostic_source\nvariants=[('noenergy',{'move_energy':[0.,0.],'clean_energy':[0.,0.],'stay_energy':[0.,0.]},.01),('returncurriculum',{'return_curriculum':True},.01)]\n"+builder[end:]
builder=builder.replace('costexp','coveragecurriculum').replace('scale_costexp','scale_coveragecurriculum')
exec(compile(builder,'diagnostic_builder','exec'),dict(__file__=__file__,diagnostic_source=source))

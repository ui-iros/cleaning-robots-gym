import base64, hashlib, json, zlib
from pathlib import Path

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'kaggle/s1-50-local14-alpha40-ent005-rollout1024-s2'
SRC=(BASE/'train.py').read_text()
SRC=SRC.replace('from stable_baselines3.common.vec_env import DummyVecEnv\n',
                'from stable_baselines3.common.vec_env import DummyVecEnv\nfrom stable_baselines3.common.utils import obs_as_tensor\n',1)
SRC=SRC.replace('    replay_probability: float = 0.\n',
                '    replay_probability: float = 0.\n    charging_curriculum: bool = False\n    charge_explore_probability: float = 0.\n',1)
old_reset="        self.reset_battery = self.battery\n        map_rng = np.random.default_rng(c.map_seed)"
new_reset="        if c.charging_curriculum and self.np_random.random() < .8:\n            self.battery = 0. if self.np_random.random() < .25 else float(self.np_random.uniform(1.,20.))\n        self.reset_battery = self.battery\n        map_rng = np.random.default_rng(c.map_seed)"
assert SRC.count(old_reset)==1
SRC=SRC.replace(old_reset,new_reset,1)
SRC=SRC.replace("'replay_probability':0.}","'replay_probability':0., 'charging_curriculum':False, 'charge_explore_probability':0.}")
SRC=SRC.replace("'replay_probability':0., 'max_steps'", "'replay_probability':0., 'charging_curriculum':False, 'charge_explore_probability':0., 'max_steps'")
SRC=SRC.replace("'replay_probability':0., 'initial_battery'", "'replay_probability':0., 'charging_curriculum':False, 'charge_explore_probability':0., 'initial_battery'")
needle='def run(args):\n'
assert needle in SRC
CLASS=r'''
class ChargeForcePPO(PPO):
    """Training-only charge intervention with action/log-prob consistency."""
    def __init__(self, *args, charge_force_probability=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.charge_force_probability = float(charge_force_probability)
        self.charge_forced_count = 0

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps):
        assert self._last_obs is not None
        self.policy.set_training_mode(False)
        n_steps = 0
        rollout_buffer.reset()
        if self.use_sde:
            self.policy.reset_noise(env.num_envs)
        callback.on_rollout_start()
        while n_steps < n_rollout_steps:
            if self.use_sde and self.sde_sample_freq > 0 and n_steps % self.sde_sample_freq == 0:
                self.policy.reset_noise(env.num_envs)
            with torch.no_grad():
                obs_tensor = obs_as_tensor(self._last_obs, self.device)
                actions, values, log_probs = self.policy(obs_tensor)
            actions = actions.cpu().numpy()
            forced = []
            for i, (pos, dock, battery) in enumerate(zip(env.get_attr('pos'), env.get_attr('dock'), env.get_attr('battery'))):
                yes = (self.charge_force_probability > 0 and tuple(pos) == tuple(dock)
                       and float(battery) <= .2 * float(env.get_attr('config')[i].capacity)
                       and np.random.random() < self.charge_force_probability)
                forced.append(bool(yes))
                if yes:
                    actions[i] = 5
            if any(forced):
                with torch.no_grad():
                    forced_actions = torch.as_tensor(actions, device=self.device).long().flatten()
                    _, _, forced_log_probs = self.policy.evaluate_actions(obs_tensor, forced_actions)
                mask = torch.as_tensor(forced, device=self.device)
                log_probs = torch.where(mask, forced_log_probs, log_probs)
                self.charge_forced_count += int(sum(forced))
            clipped_actions = actions
            new_obs, rewards, dones, infos = env.step(clipped_actions)
            self.num_timesteps += env.num_envs
            callback.update_locals(locals())
            if not callback.on_step():
                return False
            self._update_info_buffer(infos, dones)
            n_steps += 1
            if isinstance(self.action_space, spaces.Discrete):
                actions = actions.reshape(-1, 1)
            for idx, done in enumerate(dones):
                if done and infos[idx].get('terminal_observation') is not None and infos[idx].get('TimeLimit.truncated', False):
                    terminal_obs = self.policy.obs_to_tensor(infos[idx]['terminal_observation'])[0]
                    with torch.no_grad():
                        terminal_value = self.policy.predict_values(terminal_obs)[0]
                    rewards[idx] += self.gamma * terminal_value
            rollout_buffer.add(self._last_obs, actions, rewards, self._last_episode_starts, values, log_probs)
            self._last_obs = new_obs
            self._last_episode_starts = dones
        with torch.no_grad():
            values = self.policy.predict_values(obs_as_tensor(new_obs, self.device))
        rollout_buffer.compute_returns_and_advantage(last_values=values, dones=dones)
        callback.update_locals(locals())
        callback.on_rollout_end()
        return True

'''
SRC=SRC.replace(needle,CLASS+needle,1)
SRC=SRC.replace("model = PPO('MlpPolicy', env,", "model = ChargeForcePPO('MlpPolicy', env,",1)
SRC=SRC.replace("n_steps=args.rollout_steps, batch_size=256, n_epochs=1, learning_rate=schedule,",
                "n_steps=args.rollout_steps, batch_size=256, n_epochs=1, learning_rate=schedule, charge_force_probability=config.charge_explore_probability,",1)
compile(SRC,'charge_policyforce','exec')
PARENT=next((ROOT/'logs/kaggle/alpha_entropy/s1-50-local14-alpha40-ent005-s2').rglob('parent_model.zip'))
PARENT_B64=base64.b64encode(PARENT.read_bytes()).decode();PACKED=base64.b64encode(zlib.compress(SRC.encode(),9)).decode();SH=hashlib.sha256(SRC.encode()).hexdigest();BASE_CFG=json.loads((BASE/'task.json').read_text())
for tag,prob,owner in [('pf08',.8,'chevin77'),('pf05',.5,'chevin77'),('pf02',.2,'moochy')]:
 slug=f's1-50-a40-e005-charge-{tag}';dest=ROOT/'kaggle'/slug;dest.mkdir(exist_ok=True)
 cfg=dict(BASE_CFG,charging_curriculum=True,charge_explore_probability=prob,replay_probability=0,charge_gain=[10.,10.],away_charge_penalty=1.)
 args=['--config','/kaggle/working/task.json','--seed','2','--timesteps','2000000','--reward-scale','.01','--gamma','.995','--gae-lambda','.995','--rollout-steps','1024','--ent-coef','.005','--final-ent-coef','.005','--learning-rate','3e-6','--final-learning-rate','3e-7','--clip-range','.05','--eval-freq','250000','--checkpoint-freq','250000','--n-envs','8','--threads','1','--run-name',slug,'--output-root','/kaggle/working/charge_policyforce','--grid','50','--horizon','10000']
 code="import base64,zlib,subprocess,sys,hashlib\nfrom pathlib import Path\n"+"subprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
 code+=f"Path('/kaggle/working/parent_model.zip').write_bytes(base64.b64decode({PARENT_B64!r}))\nPath('/kaggle/working/train.py').write_bytes(zlib.decompress(base64.b64decode({PACKED!r})))\nassert hashlib.sha256(Path('/kaggle/working/train.py').read_bytes()).hexdigest()=={SH!r}\nPath('/kaggle/working/task.json').write_text({json.dumps(cfg)!r})\nsubprocess.run([sys.executable,'-u','/kaggle/working/train.py']+{args!r},check=True)\n"
 nb=dict(cells=[dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=code.splitlines(True))],metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=5);meta=dict(id=f'{owner}/{slug}',title=slug,code_file='run.ipynb',language='python',kernel_type='notebook',is_private=True,enable_gpu=False,enable_tpu=False,enable_internet=True,dataset_sources=[],competition_sources=[],kernel_sources=[])
 for name,obj in [('run.ipynb',nb),('task.json',cfg),('launch_args.json',args),('kernel-metadata.json',meta)]: (dest/name).write_text(json.dumps(obj,indent=2))
 (dest/'train.py').write_text(SRC)
print('source_sha256',SH)

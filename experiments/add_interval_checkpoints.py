"""Add post-update diagnostic checkpoints without changing PPO training."""
def add_checkpoints(source):
    assert 'self.next_checkpoint' not in source
    source=source.replace('evaluate after updates without saving checkpoints.', 'evaluate and save interval checkpoints after updates.')
    source=source.replace('ent_coef_start, ent_coef_end, ent_decay_fraction=1.0):',
        'ent_coef_start, ent_coef_end, ent_decay_fraction=1.0, checkpoint_freq=1000000):',1)
    source=source.replace('        self.next_eval = freq', '''        self.checkpoint_freq = checkpoint_freq
        self.next_checkpoint = checkpoint_freq
        self.checkpoint_records = []
        (self.out/'checkpoints').mkdir(exist_ok=True)
        self.next_eval = freq''',1)
    source=source.replace('    def _on_rollout_start(self):', '''    def save_due_checkpoint(self):
        if self.num_timesteps < self.next_checkpoint:
            return
        crossed = list(range(self.next_checkpoint, self.num_timesteps+1, self.checkpoint_freq))
        filename = f'checkpoint_{self.num_timesteps}.zip'
        self.model.save(self.out/'checkpoints'/filename)
        self.checkpoint_records.append(dict(file=filename,actual_timesteps=self.num_timesteps,
            scheduled_thresholds=crossed,optimizer_updates=int(self.model._n_updates),
            phase='after_completed_PPO_update',selection='diagnostic_only'))
        write_json(self.out/'checkpoints'/'index.json',self.checkpoint_records)
        self.next_checkpoint = (self.num_timesteps//self.checkpoint_freq+1)*self.checkpoint_freq
        print(f'Checkpoint: {filename}',flush=True)

    def _on_rollout_start(self):
        self.save_due_checkpoint()''',1)
    source=source.replace('    def _on_training_end(self):\n        self.file.close()',
        '    def _on_training_end(self):\n        self.save_due_checkpoint()\n        self.file.close()',1)
    source=source.replace("selection='last training update only; no checkpoint selection or early stopping',",
        "selection='last training update is primary; interval checkpoints for diagnosis, no best selection or early stopping',\n                    checkpoints=dict(interval=args.checkpoint_freq, phase='after_completed_PPO_update', actual_steps_in_filename=True),",1)
    source=source.replace('                               args.entropy_decay_fraction)',
        '                               args.entropy_decay_fraction, checkpoint_freq=args.checkpoint_freq)',1)
    source=source.replace("    p.add_argument('--eval-freq'", "    p.add_argument('--checkpoint-freq', type=int, default=1000000)\n    p.add_argument('--eval-freq'",1)
    source=source.replace("    if not 0 < args.gamma < 1", "    if args.checkpoint_freq < 1:\n        p.error('checkpoint-freq must be positive')\n    if not 0 < args.gamma < 1",1)
    compile(source,'checkpoint_source','exec')
    return source

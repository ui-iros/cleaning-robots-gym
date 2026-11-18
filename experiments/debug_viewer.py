"""Experiment analysis UI, configured by the selected checkpoint's run metadata."""
import json
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
from experiments.stage1_debug import DebugSession


class ExperimentViewer:
    def __init__(self, root, model_path, seed=1000000, policy_seed=4242, mode='sampled', debug=True, run_dir=None, spawn_probability=None):
        self.root = root
        self.spawn_probability = spawn_probability
        self.session = DebugSession(model_path,seed,policy_seed,run_dir=run_dir,spawn_probability=spawn_probability)
        self.running = False
        self.timer = None
        self.record = None
        self.mode = tk.StringVar(value=mode)
        self.control = tk.StringVar(value='Policy')
        self.seed = tk.StringVar(value=str(seed))
        self.policy_seed = tk.StringVar(value=str(policy_seed))
        self.speed = tk.DoubleVar(value=4)
        self.debug = tk.BooleanVar(value=debug)
        self.memory_only = tk.BooleanVar(value=False)
        self.break_skip = tk.BooleanVar(value=False)
        self.break_stall = tk.BooleanVar(value=True)
        self.status = tk.StringVar()
        self.cell_detail = tk.StringVar(value='Click a cell to compare actual dirt, memory and visibility.')
        root.title(f'Experiment viewer | {self.session.run_dir.name} | {self.session.path.name}')
        root.geometry(f'{min(1480,root.winfo_screenwidth()-60)}x{min(900,root.winfo_screenheight()-100)}')
        root.minsize(960,650)
        bar = ttk.Frame(root,padding=8)
        bar.pack(fill='x')
        ttk.Button(bar,text='Load model',command=self.load_model).pack(side='left',padx=3)
        for label,var in [('Env seed',self.seed),('Policy seed',self.policy_seed)]:
            ttk.Label(bar,text=label).pack(side='left',padx=(10,3))
            ttk.Entry(bar,textvariable=var,width=10).pack(side='left')
        ttk.Button(bar,text='Reset seeds',command=self.reset).pack(side='left',padx=6)
        ttk.Label(bar,text='Policy').pack(side='left')
        ttk.Combobox(bar,textvariable=self.mode,values=['sampled','argmax'],state='readonly',width=9).pack(side='left',padx=4)
        ttk.Checkbutton(bar,text='Debug',variable=self.debug,command=self.toggle_debug).pack(side='left',padx=5)
        ttk.Button(bar,text='Export trace JSON',command=self.export).pack(side='right')
        controls = ttk.Frame(root,padding=(8,0,8,8))
        controls.pack(fill='x')
        self.play_button = ttk.Button(controls,text='Play',command=self.toggle)
        self.play_button.pack(side='left',padx=3)
        ttk.Button(controls,text='Step',command=self.step).pack(side='left',padx=3)
        ttk.Button(controls,text='Back / undo',command=self.back).pack(side='left',padx=3)
        ttk.Button(controls,text='Inspect next',command=self.inspect_next).pack(side='left',padx=3)
        ttk.Combobox(controls,textvariable=self.control,values=['Policy',*self.session.env.ACTIONS],
                     state='readonly',width=9).pack(side='left',padx=5)
        ttk.Label(controls,text='Manual bypasses masks | steps/s').pack(side='left',padx=5)
        ttk.Scale(controls,from_=1,to=30,variable=self.speed,length=110).pack(side='left')
        ttk.Checkbutton(controls,text='Pause: skips current dirt',variable=self.break_skip).pack(side='left',padx=4)
        ttk.Checkbutton(controls,text='Pause: 50 steps no cleaning',variable=self.break_stall).pack(side='left',padx=4)
        ttk.Label(root,textvariable=self.status,padding=8,wraplength=1350).pack(fill='x')
        if spawn_probability is not None:
            ttk.Label(root,text=f'VIEWER EXPERIMENT: dirt probability = {spawn_probability:g}/cell/step; training config unchanged.',
                      foreground='#a14b00',padding=5).pack(fill='x')
        panes = ttk.Panedwindow(root,orient='horizontal')
        panes.pack(fill='both',expand=True,padx=8,pady=4)
        left = ttk.Frame(panes)
        right = ttk.Frame(panes)
        panes.add(left,weight=4)
        panes.add(right,weight=6)
        ttk.Checkbutton(left,text='Agent view (memory if available, otherwise local only)',variable=self.memory_only,
                        command=self.draw).pack(anchor='w')
        ttk.Label(left,text='Grid = current state AFTER the last step. Blue border = local 3x3.',wraplength=500).pack(anchor='w')
        self.canvas = tk.Canvas(left,background='#f4f6f8',highlightthickness=0)
        self.canvas.pack(fill='both',expand=True)
        self.canvas.bind('<Configure>',lambda _:self.draw())
        self.canvas.bind('<Button-1>',self.inspect_cell)
        ttk.Label(left,textvariable=self.cell_detail,wraplength=500,padding=8).pack(fill='x')
        self.legend = tk.Canvas(left,height=110,background='#f4f6f8',highlightthickness=0)
        self.legend.pack(fill='x')
        self.legend.bind('<Configure>',lambda _:self.draw_legend())
        ttk.Label(left,text='Full grid is analyst-only. Blue outline = local observation.',wraplength=500).pack(fill='x')
        self.tabs = ttk.Notebook(right)
        self.tabs.pack(fill='both',expand=True)
        self.frames,self.texts = {},{}
        for name in ['Decision','Observation','Reward','History','Model']:
            frame = ttk.Frame(self.tabs)
            self.frames[name] = frame
            self.tabs.add(frame,text=name)
            if name == 'History':
                columns = ('step','action','dirt','battery','reward','skip')
                tree = ttk.Treeview(frame,columns=columns,show='headings',selectmode='browse')
                for col in columns:
                    tree.heading(col,text=col.title())
                    tree.column(col,width=72,stretch=True)
                tree.pack(side='left',fill='both',expand=True)
                scroll = ttk.Scrollbar(frame,orient='vertical',command=tree.yview)
                scroll.pack(side='right',fill='y')
                tree.configure(yscrollcommand=scroll.set)
                tree.bind('<<TreeviewSelect>>',self.select_history)
                self.history = tree
            else:
                text = tk.Text(frame,wrap='word',font=('Consolas',10),width=65,state='disabled')
                scroll = ttk.Scrollbar(frame,orient='vertical',command=text.yview)
                text.configure(yscrollcommand=scroll.set)
                scroll.pack(side='right',fill='y')
                text.pack(fill='both',expand=True)
                self.texts[name] = text
        root.protocol('WM_DELETE_WINDOW',self.close)
        self.refresh_model()
        self.inspect_next()
        self.toggle_debug()

    def put(self, name, text):
        widget = self.texts[name]
        widget.configure(state='normal')
        widget.delete('1.0','end')
        widget.insert('1.0',text)
        widget.configure(state='disabled')

    def toggle_debug(self):
        for name in ['Decision','Observation','Reward','History']:
            if self.debug.get():
                self.tabs.add(self.frames[name],text=name)
            else:
                self.tabs.hide(self.frames[name])
        self.tabs.select(self.frames['Decision' if self.debug.get() else 'Model'])

    def refresh_model(self):
        summary = self.session.summary()
        self.put('Model','EXACT TRAINING ENVIRONMENT: source hash verified\n\n'
                 f"Loaded: {self.session.path.name}\nGrid: {self.session.env.rows} x {self.session.env.cols}\n"
                 f"Training horizon: {summary['horizon']} steps / episode\n"
                 f"Training actual: {summary['training_actual_timesteps']} transitions\n"
                 f"Completed training episodes (whole run): {summary['completed_training_episodes']}\n"
                 f"Requested budget: {summary['configured_training_budget']} transitions\n"
                 f"Loaded checkpoint: {summary['loaded_checkpoint_timesteps']} transitions\n"
                 f"Training seed: {summary['training_seed']}\n\n"
                 +('Success = all dirt zero, not necessarily no battery depletion.\n' if self.session.manifest['task']=='episodic_all_clean'
                  else 'Continuing task: assess time-averaged dirt and depletions; horizon ends the rollout.\n')+
                 'Recorded test results below distinguish sampled actions and argmax.\n'
                 'Single-episode playback uses a different RNG sequence from batched evaluation.\n\n'
                 +json.dumps(summary,indent=2))

    def render_record(self, record):
        self.record = record
        before = record['before']
        chosen = record.get('action','(not executed)')
        text = [f"DECISION BEFORE step {before['step']+1}",
                f"Position {before['position']} | battery {before['battery']} | dirt {before['total_dirt']}",
                f"Action: {chosen} | mode: {record.get('control','preview')} | argmax: {record['argmax']}",
                f"V(s): {record['value_estimate']:.4f} (state value, not action Q)", '',
                'Action    valid   raw P     masked P    immediate reward']
        for a in record['alternatives']:
            text.append(f"{a['action']:<8} {str(a['allowed']):<6} {a['raw_probability']:7.2%}   {a['probability']:7.2%}    {a['immediate_reward']:+8.3f}")
        text.extend(['','MASK REASONS',*[f"{a['action']}: {a['mask_reason']}" for a in record['alternatives'] if not a['allowed']]])
        current = next((v for v in record['visible_dirty'] if v['current']),None)
        text.extend(['','DIRT IN LOCAL OBSERVATION',json.dumps(record['visible_dirty']),
                     'Clean affects ONLY the current cell; dirt in a neighbor requires movement first.'])
        if current:
            text.append('Current cell IS dirty. Inspect Clean probability and mask; a sampled policy may choose another valid action.')
        else:
            text.append('Current cell is clean/dock: '+('Clean is masked.' if self.session.masked else 'Clean is selectable but wastes energy and receives a penalty.'))
        text.extend(['','Probabilities and one-step alternatives are evidence, not a causal explanation of the network.',
                     'Immediate reward excludes future consequences. A higher immediate reward need not be the best long-term choice.'])
        self.put('Decision','\n'.join(text))
        obs = record['observation_before']
        labels = ['row','column','battery','self','N','E','S','W','NW','NE','SE','SW','dock row','dock col']
        lines = ['POLICY INPUT BEFORE ACTION (normalized)',*[f'{n:12} {v:+.5f}' for n,v in zip(labels,obs[:14])],
                 '', 'Local raw status: 0 blocked, 1 dock, 2 clean, 3/4/5 dirt 1/2/3',
                 str([round((v+1)*2.5,3) for v in obs[3:12]])]
        n = self.session.env.rows
        if len(obs)>14:
            for k,name in enumerate(['known','blocked','remembered dirt / 3','visited']):
                matrix = np.array(obs[14+k*n*n:14+(k+1)*n*n]).reshape(n,n)
                lines += ['',name,np.array2string(matrix,precision=2,suppress_small=True)]
        lines += ['','Exact observation BEFORE',json.dumps(obs),'','Exact observation AFTER',
                  json.dumps(record.get('observation_after','Not stepped yet'))]
        self.put('Observation','\n'.join(lines))
        self.put('Reward',('ACTUAL LAST TRANSITION\n'+json.dumps({k:record.get(k) for k in
                 ['action','reward','reward_parts','total_reward','info','terminated','truncated']},indent=2)
                 if 'action' in record else 'Preview: no action executed yet.')+
                 '\n\nONE-STEP COUNTERFACTUALS FROM THE SAME BEFORE STATE\n'
                 'These include invalid manual actions. They do not alter the real environment.\n'
                 'For stochastic environments each alternative is one sampled transition, not an expected reward.\n'+
                 json.dumps([{k:a[k] for k in ['action','allowed','immediate_reward','reward_parts','next_position','next_battery','dirt_removed','depleted']}
                             for a in record['alternatives']],indent=2))

    def refresh(self):
        e = self.session.env
        result = 'SUCCESS' if self.session.manifest['task']=='episodic_all_clean' and sum(e.dirt.values())==0 else 'TIME LIMIT' if self.session.finished else 'running' if self.running else 'paused'
        self.status.set(f'{e.rows}x{e.cols} | step {e.steps}/{e.max_steps} | dirt {sum(e.dirt.values()):.3f} / {e.initial_dirt:.3f} '
                        f'| battery {e.battery:.2f} | return {self.session.total_reward:.3f} | depletion {e.depletions} | {result}')
        self.draw()

    def draw(self):
        c,e = self.canvas,self.session.env
        c.delete('all')
        size = max(12,min((c.winfo_width()-50)/e.cols,(c.winfo_height()-50)/e.rows))
        self.grid_geometry = (30,30,size)
        observed = getattr(e,'observed',{p for p in e.cells if max(abs(p[0]-e.pos[0]),abs(p[1]-e.pos[1]))<=1})
        for i in range(1,e.rows+1):
            c.create_text(15,30+(i-.5)*size,text=str(i))
            c.create_text(30+(i-.5)*size,15,text=str(i))
        for r,col in e.cells:
            p = (r,col)
            visible = abs(r-e.pos[0])<=1 and abs(col-e.pos[1])<=1
            unknown = self.memory_only.get() and p not in observed
            obstacle = p in e.obstacles and not unknown
            value = e.memory_dirt[e.index[p]]*3 if self.memory_only.get() and hasattr(e,'memory_dirt') else e.dirt.get(p,0)
            x,y = 30+(col-1)*size,30+(r-1)*size
            level = e._category(value) if hasattr(e,'_category') else int(round(value))
            kind = 'unknown' if unknown else 'obstacle' if obstacle else 'dock' if p==e.dock else str(level)
            self.draw_symbol(c,x+2,y+2,size-4,kind,robot=p==e.pos,
                             intensity=float(value)/getattr(e.config,'dmax',3.) if kind in ('0','1','2','3') else None)
            c.create_rectangle(x+1,y+1,x+size-1,y+size-1,outline='#2878c4' if visible else '#c6d0de',width=3 if visible else 1)

    @staticmethod
    def draw_symbol(canvas,x,y,size,kind,robot=False,intensity=None):
        # Same semantic symbols and dirt palette as the presentation renderer.
        fills = {'0':'#ffffff','1':'#f7cd45','2':'#de4e4f','3':'#703196',
                 'dock':'#d3efdc','obstacle':'#434950','unknown':'#d5dbe3'}
        if kind in ('0','1','2','3'):
            amount = max(0.,min(1.,int(kind)/3 if intensity is None else intensity))
            stops = [(255,255,255),(247,205,69),(222,78,79),(112,49,150)]
            z = amount*3
            j = min(int(z),2)
            background = tuple(round(a+(b-a)*(z-j)) for a,b in zip(stops[j],stops[j+1]))
            fills[kind] = '#%02x%02x%02x' % background
        canvas.create_rectangle(x,y,x+size,y+size,fill=fills[kind],outline='')
        if kind in ('0','1','2','3'):
            amount = max(0.,min(1.,int(kind)/3 if intensity is None else intensity))
            if amount > 0:
                alpha = .15 + .85*amount
                color = '#%02x%02x%02x' % tuple(round(v*(1-alpha)) for v in background)
                points = ((.25,.28),(.65,.65),(.72,.25),(.32,.72),(.48,.46),(.78,.48),(.18,.51),(.52,.20),(.53,.80),(.83,.80))
                for px,py in points:
                    r = max(2,size*.045)
                    cx,cy = x+size*px,y+size*py
                    canvas.create_oval(cx-r,cy-r,cx+r,cy+r,fill=color,outline='')
        elif kind == 'obstacle':
            for a,b in ((.25,.75),(.75,.25)):
                canvas.create_line(x+size*.25,y+size*a,x+size*.75,y+size*b,fill='#dce3ec',width=3)
        elif kind == 'dock':
            canvas.create_rectangle(x+size*.2,y+size*.33,x+size*.75,y+size*.63,outline='#22714a',width=2)
            canvas.create_rectangle(x+size*.25,y+size*.38,x+size*.69,y+size*.58,fill='#1eaa5b',outline='')
            canvas.create_rectangle(x+size*.75,y+size*.42,x+size*.82,y+size*.54,fill='#22714a',outline='')
        elif kind == 'unknown':
            canvas.create_text(x+size/2,y+size/2,text='?',fill='#434f61')
        if robot:
            cx,cy,r = x+size/2,y+size/2,size*.27
            canvas.create_oval(cx-r,cy-r,cx+r,cy+r,fill='#262e38',outline='#0c1219',width=2)
            canvas.create_oval(cx-r*.35,cy-r*.35,cx+r*.35,cy+r*.35,fill='white',outline='')
            if kind == 'dock':
                canvas.create_text(cx,y+size*.88,text='DOCK',fill='#22714a',font=('Segoe UI',max(7,int(size*.12)),'bold'))

    def draw_legend(self):
        self.legend.delete('all')
        items = [('Robot','0',True),('Dock','dock',False),('Obstacle','obstacle',False),
                 ('Clean','0',False),('Low','1',False),('Medium','2',False),('High','3',False),('Unknown','unknown',False)]
        width = max(320,self.legend.winfo_width())/4
        for i,(label,kind,robot) in enumerate(items):
            x,y = (i%4)*width+4,(i//4)*50+5
            self.draw_symbol(self.legend,x,y,28,kind,robot)
            self.legend.create_text(x+34,y+14,text=label,anchor='w',font=('Segoe UI',9))
        width = max(320,self.legend.winfo_width())
        self.legend.create_text(width/2,100,text='Cell heatmap + black dots: faint to opaque as dirt increases',font=('Segoe UI',9))

    def inspect_cell(self,event):
        x,y,size = self.grid_geometry
        p = (int((event.y-y)//size)+1,int((event.x-x)//size)+1)
        e = self.session.env
        if p not in e.cells:
            return
        local = max(abs(p[0]-e.pos[0]),abs(p[1]-e.pos[1]))<=1
        known = p in e.observed if hasattr(e,'observed') else local
        memory = round(float(e.memory_dirt[e.index[p]])*3,3) if known and hasattr(e,'memory_dirt') else 'no memory'
        self.cell_detail.set(f'Cell {p}: actual dirt={e.dirt.get(p,"not cleanable")}; memory={memory}; '
                             f'observed={known}; visited={p in getattr(e,"visited",set())}; local now={local}')

    def inspect_next(self):
        self.pause()
        self.render_record(self.session.inspect())
        self.refresh()

    def advance(self):
        if self.session.finished:
            self.pause()
            return
        try:
            rec = self.session.advance(self.mode.get(),None if self.control.get()=='Policy' else self.control.get())
            self.render_record(rec)
            self.history.insert('', 'end',iid=str(len(self.session.trace)-1),values=(rec['after']['step'],rec['action'],
                rec['after']['total_dirt'],rec['after']['battery'],f"{rec['reward']:+.3f}",rec['skipped_current']))
            self.history.yview_moveto(1)
            last_clean = max((r['after']['step'] for r in self.session.trace if r['info']['dirt_removed']),default=0)
            if self.session.finished or (self.break_skip.get() and rec['skipped_current']) or (
                self.break_stall.get() and self.session.env.steps-last_clean>=50):
                self.pause()
            self.refresh()
        except Exception as exc:
            self.pause()
            messagebox.showerror('Step failed',str(exc),parent=self.root)

    def step(self):
        self.pause()
        self.advance()

    def tick(self):
        self.timer = None
        if self.running:
            self.advance()
        if self.running:
            self.timer = self.root.after(max(1,int(1000/self.speed.get())),self.tick)

    def toggle(self):
        if self.running:
            self.pause()
        elif not self.session.finished:
            self.running = True
            self.play_button.configure(text='Pause')
            self.tick()

    def pause(self):
        self.running = False
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None
        self.play_button.configure(text='Play')

    def back(self):
        self.pause()
        self.session.back()
        for item in self.history.get_children():
            if int(item)>=len(self.session.trace):
                self.history.delete(item)
        self.inspect_next()

    def select_history(self,event=None):
        selection = self.history.selection()
        if selection:
            self.pause()
            self.render_record(self.session.trace[int(selection[0])])
            self.tabs.select(self.frames['Decision'])

    def reset(self):
        self.pause()
        try:
            self.session.reset(int(self.seed.get()),int(self.policy_seed.get()))
            self.history.delete(*self.history.get_children())
            self.inspect_next()
        except Exception as exc:
            messagebox.showerror('Reset failed',str(exc),parent=self.root)

    def load_model(self):
        self.pause()
        path = filedialog.askopenfilename(parent=self.root,filetypes=[('Model ZIP','*.zip')])
        if path:
            try:
                candidate = DebugSession(path,int(self.seed.get()),int(self.policy_seed.get()),spawn_probability=self.spawn_probability)
                self.session.close()
                self.session = candidate
                self.root.title(f'Experiment viewer | {candidate.run_dir.name} | {candidate.path.name}')
                self.history.delete(*self.history.get_children())
                self.refresh_model()
                self.inspect_next()
            except Exception as exc:
                messagebox.showerror('Load failed',str(exc),parent=self.root)

    def export(self):
        self.pause()
        path = filedialog.asksaveasfilename(parent=self.root,defaultextension='.json',
                                          initialfile=f'trace_seed{self.session.seed}.json',filetypes=[('JSON','*.json')])
        if path:
            try:
                self.session.export(path)
            except (OSError,ValueError) as exc:
                messagebox.showerror('Export failed',str(exc),parent=self.root)

    def close(self):
        self.pause()
        self.session.close()
        self.root.destroy()


# Compatibility for older experiment launchers.
Stage1Viewer = ExperimentViewer

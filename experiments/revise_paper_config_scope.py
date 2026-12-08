"""Restore the indexed manuscript narrative and update verified configuration only."""
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[1]
paper = root / 'paper'
def original(name):
    return subprocess.check_output(['git', 'show', ':paper/'+name], cwd=root).decode('utf-8')
def write(name, text):
    (paper/name).write_text(text, encoding='utf-8')

# The index is the author's review baseline; do not alter it.
for name in ['highlights.txt','sections/1_introduction.tex','sections/2_related_work.tex',
             'sections/6_results_analysis.tex','sections/7_conclusion.tex','sections/8_end_matter.tex']:
    write(name, original(name))
main = original('main.tex')
main = main.replace(r'\maketitle', '\\providecommand{\\printorcid}{}\n\\providecommand{\\printresearchgate}{}\n\\maketitle')
write('main.tex', main)
related = original('sections/2_related_work.tex')
# Repair the original duplicate table terminator without rewriting related work.
start = related.find(r'\end{tabularx}')
if start >= 0:
    first = related.find(r'\end{table*}', start)
    second = related.find(r'\end{table*}', first+12)
    if first >= 0 and second >= 0 and r'\begin{table' not in related[first+12:second]:
        related = related[:first]+related[first+12:]
write('sections/2_related_work.tex', related)

mdp = original('sections/3_mdp_modelling.tex')
a = mdp.index('In addition to the local cleaning reward,')
b = mdp.index('The total cleaning-related reward', a)
mdp = mdp[:a]+r'''In addition to the local cleaning reward, every action receives a
global penalty based on the dirt remaining after cleaning and exogenous
dirt accumulation. Let \(D_{\mathrm{env},t+1}\) be that total dirt and
\(N_{\mathrm{clean}}\) the number of non-obstacle, non-dock cells:
\begin{equation}
r_{\mathrm{clean}}^{\mathrm{global}} =
-\alpha_{\mathrm{global}}\frac{D_{\mathrm{env},t+1}}{D_{\max}N_{\mathrm{clean}}}.
\end{equation}
This remaining-dirt penalty is used with discounted PPO. The choice of
discounted return does not require a difference-of-dirt reward. The local
term rewards dirt removal; the global term charges for dirt that remains.
There is no progressive multiplier or completion bonus in the final
\(4\times4\) and \(7\times7\) configurations. Total dirt is maintained
internally for reward computation and is not part of the policy observation.

'''+mdp[b:]
mdp = mdp.replace('change in environmental cleanliness.', 'amount of dirt remaining in the environment.')
mdp = mdp.replace('The specific initial battery distribution used in the experiments is\nreported in the experimental setup.', 'The final Stage 1 and Stage 2 experiments use a fixed initial battery\nlevel of 100; equivalently, \\(P_B\\) places all mass at 100.')
mdp = mdp.replace('The initial dirt levels are sampled independently across cleanable cells.', 'The initial dirt levels are sampled independently across cleanable cells\nwhen the fixed map is generated. The final experiments reuse that map\n(map seed 2026) at every reset; they do not resample initial dirt each episode.')
write('sections/3_mdp_modelling.tex', mdp)

impl = original('sections/4_implementation.tex')
impl = impl.replace('For the benchmark encoding shown here, dirt takes values\n\\(d\\in\\{0,1,2,3\\}\\)', 'Initial dirt is sampled at levels \\(0,1,2,3\\); subsequent Stage 2\ndirt levels are continuous in \\([0,3]\\)')
marker = r'\subsection{Rendering and Rollout Recording}'
addition = r'''The reported PPO runs use the archived standalone environment and its
configuration manifest. Package defaults and viewer settings are not a
substitute for that manifest. The policy receives 14 normalized features:
row, column, battery level, nine local cell statuses and two relative dock
offsets. Position and battery level are mapped to \([-1,1]\), cell status
\(z\) to \(2z/5-1\), and quantized dock offsets to \(\delta/3\).
The policy receives neither a global dirt total nor a visited-cell map.
Training multiplies the complete environment reward by 0.01; episode
reward logs retain the original units. Actor and critic have separate
two-layer networks, each with 128 units per hidden layer and Tanh activation.
The actor outputs seven categorical action probabilities and the critic
outputs one state-value estimate. The policy uses no action mask.

'''
impl = impl.replace(marker, addition+marker)
impl = impl.replace('the initial battery and dirt\nlevels are sampled using the configured distributions.', 'the initial battery level and dirt\nmap follow the configuration. The final PPO runs start at battery level\n100 and reuse a map generated with seed 2026.')
write('sections/4_implementation.tex', impl)

methods = original('sections/5_research_methods.tex')
prefix = methods[:methods.index(r'\subsection{Experimental Setup}')]
prefix = prefix.replace('The main comparison in this work uses five', 'The planned benchmark compares five')
prefix = prefix.replace('and reward shaping for returning to the dock.', 'and costs associated with battery depletion and charging.')
prefix = prefix.replace('All five methods interact with the same Gym\nenvironment, use the same normalized observation wrapper, and use an\n\\texttt{MlpPolicy} with two hidden layers of size \\(128\\) and ReLU activation.', 'The benchmark will use a shared task specification. The verified PPO\nconfiguration uses separate actor and critic networks with two hidden\nlayers of 128 units and Tanh activation; settings for other methods\nremain to be finalized for the benchmark.')
prefix = prefix.replace('The main comparison', 'The planned comparison')
setup = r'''\subsection{Experimental Setup}
\label{subsec:experimental_setup}
The verified configuration below covers PPO on fixed \(4\times4\) and
\(7\times7\) maps. Stage 1 is deterministic with static dirt; Stage 1.5
contains development trials; Stage 2 adds stochastic movement, energy use
and continuous dirt accumulation. The five-method benchmark remains planned
after the \(50\times50\) configuration is established. Historical benchmark
material elsewhere in this working draft is not a result under this updated
configuration and must be replaced when the benchmark is rerun.

\begin{table*}[tb]
\centering\small
\caption{Environment and initial conditions for the final PPO experiments.}
\label{tab:environment_settings}
\begin{tabularx}{\textwidth}{@{}Xll@{}}
\toprule Setting & Stage 1 & Stage 2\\\midrule
Grid sizes & \(4\times4,7\times7\) & \(4\times4,7\times7\)\\
Map seed; initial robot position & 2026; dock & 2026; dock\\
Capacity; initial battery level & 100; 100 & 100; 100\\
Initial dirt probabilities at 0,1,2,3 & 0.45, 0.25, 0.20, 0.10 & same\\
Maximum dirt per cell & 3 & 3\\
Movement success probability & 1 & 0.9\\
Move battery consumption & 1 & Uniform(0.9,1.1)\\
Clean battery consumption & 2 & Uniform(1.8,2.2)\\
Stay battery consumption & 0.1 & Uniform(0.08,0.12)\\
Charge increment at dock & 5 & Uniform(4.5,5.5)\\
Dirt removed per Clean & up to 1 & up to 1\\
Per-cell dirt event probability & 0 & 0.01\\
Base dirt increment per event & 0 & Uniform(0,0.05)\\
Dirt weights: zero, below 1.2, below 2.4, otherwise & inactive & 1, 0.6, 0.3, 0\\
Dirt cooldown; discharge multiplier & 0; 1 & 0; 1\\
Episode horizon & 500 & 500\\
\bottomrule\end{tabularx}
\end{table*}

\begin{table}[tb]
\centering\small
\caption{Reward parameters shared by both stages and grid sizes.}
\label{tab:reward_parameters}
\begin{tabularx}{\linewidth}{@{}Xr@{}}
\toprule Parameter & Value\\\midrule
Global remaining-dirt weight & 20\\
Local cleaning weight & 15\\
Movement cost & 0.005\\
Cleaning cost & 0.1\\
Additional empty-cell / dock cleaning cost & 2 / 2\\
Charging cost & 0.05\\
Additional full-battery / away charging cost & 2 / 5\\
Battery-depletion relocation penalty & 60\\
Stay cost; extra blocked-move penalty & 0; 0\\
Progressive multiplier; completion bonus & none; 0\\
Training reward multiplier & 0.01\\
\bottomrule\end{tabularx}
\end{table}

\begin{table}[tb]
\centering\small
\caption{PPO settings shared by both stages and grid sizes.}
\label{tab:ppo_settings}
\begin{tabularx}{\linewidth}{@{}Xl@{}}
\toprule Setting & Value\\\midrule
Observation features; available actions & 14; 7\\
Actor / critic hidden layers & (128,128) each\\
Activation; initialization & Tanh; orthogonal\\
Parallel environments & 8\\
Rollout steps per environment & 256\\
Minibatch size; update epochs & 256; 4\\
Discount factor; GAE parameter & 0.995; 0.995\\
Clip range; maximum gradient norm & 0.1; 0.5\\
Target KL divergence & 0.01\\
Learning rate, linear start to end & \(10^{-4}\) to \(10^{-6}\)\\
Entropy coefficient, linear start to end & 0.03 to 0.003\\
Training seeds & 0--9\\
\bottomrule\end{tabularx}
\end{table}

Requested training budgets are three million transitions for static
\(4\times4\), five million for dynamic \(4\times4\), and ten million for
each \(7\times7\) condition. One transition is one environment step;
collecting complete rollouts can slightly exceed the requested budget.
All seven actions remain available. Dock distance is an observation, not
a battery threshold or an automatic return-to-dock instruction. Depletion
away from the dock relocates the robot with battery level zero and does
not terminate the episode. Full cleaning does not terminate it either;
the 500-step horizon truncates the rollout.

\subsection{Evaluation protocol}
The final experiments evaluate the last model, with argmax action selection,
without selecting a best checkpoint. Stage 2 remains stochastic despite
deterministic action selection. Each Stage 2 model is evaluated for 100
episodes, giving 1,000 episodes per grid size across ten training seeds.
Static fixed-map success does not establish generalization to new maps.
Metrics include final dirt, time-averaged normalized dirt, depletion count
and the time-averaged fraction of cells with dirt at most 0.15. This last
metric is simulated near-cleanliness, not a measure of food safety or the
percentage of fully successful episodes. Learning curves report episode
reward and its moving average in unscaled reward units.
'''
write('sections/5_research_methods.tex', prefix+setup)
rules = (paper/'REVISION_RULES.md').read_text(encoding='utf-8').replace('Keep paper changes staged locally.', 'Keep all new paper revisions UNSTAGED; preserve the existing index as the review baseline.')
write('REVISION_RULES.md',rules)
print('Configuration edits saved; Git index unchanged.')

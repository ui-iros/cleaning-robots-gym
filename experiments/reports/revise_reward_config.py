from pathlib import Path
import ast

root=Path(__file__).resolve().parents[2]
paper=root/'paper/sections'
p=paper/'3_mdp_modelling.tex'
s=p.read_text(encoding='utf-8')
a=s.index(r'\subsection{Reward Function}')
b=s.index(r'\subsection{Initial State Distribution}',a)
reward=r'''\subsection{Reward Function}
\label{subsec:reward_function}
The environment combines action costs, a reward for dirt removed, a penalty
for dirt remaining, and a penalty for battery-depletion relocation. Let
\(r_t^{\mathrm{act}}\) be the action-specific component and let
\(\eta_t=1\) indicate battery depletion away from the dock after the action.
The unscaled environment reward is
\begin{equation}
R_t = r_t^{\mathrm{act}} + r_t^{\mathrm{global}} - 60\eta_t.
\end{equation}
The relocation penalty is added to the other components; relocation returns
the robot to the dock with battery level zero and does not end the episode.

\subsubsection{Action-specific reward}
Table~\ref{tab:reward_symbolic} gives the numerical reward used in the final
Stage 1 and Stage 2 experiments. Let \(u_t=d_g-d_g^*\) be the dirt removed
from the current cell before exogenous dirt accumulation. The local
cleaning weight is 15 and \(D_{\max}=3\), giving a cleaning benefit of
\(15u_t/3=5u_t\). A Clean action removes at most one dirt unit, so removing
one unit gives an action-specific reward of 4.9. In Stage 2, removal of a
fractional dirt amount produces a proportional benefit.

\begin{table*}[tb]
\centering\small
\caption{Action-specific reward before the global penalty and relocation penalty.}
\label{tab:reward_symbolic}
\begin{tabularx}{\textwidth}{@{}lXr@{}}
\toprule Action & Condition before the action & \(r_t^{\mathrm{act}}\)\\\midrule
N, S, E, W & Any movement outcome, including blocked movement or slip & \(-0.005\)\\
Stay & Any location & \(0\)\\
Clean & Cleanable cell with positive dirt & \(5u_t-0.1\)\\
Clean & Cleanable cell with zero dirt & \(-2.1\)\\
Clean & Dock & \(-2.1\)\\
Charge & Dock; battery level below 100 & \(-0.05\)\\
Charge & Dock; battery level already 100 & \(-2.05\)\\
Charge & Away from dock & \(-5.05\)\\
\bottomrule\end{tabularx}
\end{table*}

Movement incurs its cost whether or not the robot changes position.
There is no extra blocked-movement penalty. Stay has zero direct action
cost, but consumes battery level and still receives the global penalty.
Charging has an operational cost rather than a positive charging reward.
Empty-cell cleaning and dock cleaning each add a cost of 2 to the cleaning
cost of 0.1. Charging at full battery level adds 2 to the charging cost;
charging away from the dock adds 5. These conditions use the position and
battery level before any depletion relocation.

\subsubsection{Global cleanliness penalty}
Let \(D_{\mathrm{env},t+1}\) be the total dirt after the action and subsequent
dirt accumulation, and \(N_{\mathrm{clean}}\) the number of cleanable cells,
excluding obstacles and the dock. With global weight 20, the penalty is
\begin{equation}
r_t^{\mathrm{global}} = -20\frac{D_{\mathrm{env},t+1}}{3N_{\mathrm{clean}}}.
\end{equation}
It applies to every action, including Stay and Charge. It is zero when no
dirt remains and becomes more negative as the remaining dirt increases.
The local component rewards the dirt removed at the current cell; the
global component measures the dirt still present throughout the environment.
Total dirt is used for reward computation, not included in the 14-feature
policy observation. The final configuration uses neither a progressive
penalty nor a terminal completion bonus.

\subsubsection{Training reward scale and return}
PPO receives \(\widetilde R_t=0.01R_t\), while episode reward logs retain
the unscaled values. For example, a relocation contributes \(-0.6\) to
the scaled reward before the other components are added. This multiplier
reduces the numerical size of the critic's training targets without
changing the relative weights of reward components. PPO uses discount
factor 0.995. The remaining-dirt penalty is compatible with discounted
return; it does not require an average-reward algorithm. No separate
difference-of-dirt global term is used in these final experiments.

'''
p.write_text(s[:a]+reward+s[b:],encoding='utf-8')
# Reuse the verified numerical setup, without executing the old revision script.
tree=ast.parse((root/'experiments/revise_paper_config_scope.py').read_text(encoding='utf-8'))
setup=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='setup' for t in n.targets))
setup=setup.replace(r'\subsection{Evaluation protocol}',r'\subsubsection{Evaluation protocol}')
setup=setup.replace('Historical benchmark\nmaterial elsewhere in this working draft is not a result under this updated\nconfiguration and must be replaced when the benchmark is rerun.', 'Algorithm comparisons under this configuration remain future work.')
setup=setup.replace('Training seeds & 0--9', 'Value-loss coefficient & 0.5\\\\\nAdvantage normalization & enabled\\\\\nValue-function clipping & disabled\\\\\nTraining device; CPU threads & CPU; 1\\\\\nReward clipping & disabled\\\\\nTraining seeds & 0--9')
setup+=r'''
\begin{table}[tb]
\centering\small
\caption{Requested transitions per seed and evaluation settings.}
\label{tab:training_budgets}
\begin{tabularx}{\linewidth}{@{}Xll@{}}
\toprule Condition & \(4\times4\) & \(7\times7\)\\\midrule
Stage 1 transitions & 3,000,000 & 10,000,000\\
Stage 2 transitions & 5,000,000 & 10,000,000\\
Training seeds & 0--9 & 0--9\\
Stage 2 test episodes per model & 100 & 100\\
Test horizon & 500 & 500\\
Training reward moving mean & 100 episodes & 100 episodes\\
\bottomrule\end{tabularx}
\end{table}
The actor and critic have separate hidden parameters and orthogonal
initialization. Training samples actions from a categorical distribution;
evaluation chooses its most probable action. Eight environments collect
256 transitions each, giving 2,048 transitions per PPO rollout. Learning
rate and entropy schedules decrease over the full requested budget;
neither freezes the optimizer. No replay buffer or recurrent memory is
used. The Stage 2 test transition seeds are 1,000,000--1,000,099 for each
model. Development trials in Stage 1.5 are not pooled with final evaluation.
'''
p=paper/'4_implementation.tex';s=p.read_text(encoding='utf-8')
if r'\subsection{Experimental Setup}' in s:s=s[:s.index(r'\subsection{Experimental Setup}')]
p.write_text(s.rstrip()+'\n\n'+setup,encoding='utf-8')
# Remove conflicting duplicated numerical setups, retaining algorithm descriptions.
p=paper/'5_research_methods.tex';s=p.read_text(encoding='utf-8')
if r'\subsection{Experimental Setup}' in s:
 s=s[:s.index(r'\subsection{Experimental Setup}')]+r'''\subsection{Experimental protocol}
The verified environment, reward and PPO settings are specified in
Section~\ref{subsec:experimental_setup}. The planned algorithm benchmark
will use a locked task configuration after the larger-grid development
experiments are completed. Historical comparisons are not evaluations of
the revised configuration.
'''
p.write_text(s,encoding='utf-8')
print('Updated reward in Section 3 and numerical configuration in Section 4; removed duplicate old configuration from Section 5. Index untouched.')

"""Build the experiment report DOCX from active logs and verified learning curves."""
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.section import WD_SECTION
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments' / 'reports' / 'Experiment_Report_Static_and_Dynamic_Cleaning.docx'
FIG = ROOT / 'experiments' / 'reports' / 'comparative_learning_curves'


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd'); shd.set(qn('w:fill'), fill); tc_pr.append(shd)


def set_cell_margins(cell, top=72, start=110, bottom=72, end=110):
    tc = cell._tc; tcPr = tc.get_or_add_tcPr(); tcMar = tcPr.first_child_found_in('w:tcMar')
    if tcMar is None:
        tcMar = OxmlElement('w:tcMar'); tcPr.append(tcMar)
    for m, value in [('top',top),('start',start),('bottom',bottom),('end',end)]:
        node = tcMar.find(qn(f'w:{m}'))
        if node is None: node = OxmlElement(f'w:{m}'); tcMar.append(node)
        node.set(qn('w:w'), str(value)); node.set(qn('w:type'),'dxa')


def set_repeat_table_header(row):
    trPr = row._tr.get_or_add_trPr(); tblHeader = OxmlElement('w:tblHeader'); tblHeader.set(qn('w:val'),'true'); trPr.append(tblHeader)


def add_table(doc, headers, rows, widths=None):
    table = doc.add_table(rows=1, cols=len(headers)); table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    hdr = table.rows[0]; set_repeat_table_header(hdr)
    for i, text in enumerate(headers):
        c = hdr.cells[i]; c.text = text; set_cell_shading(c,'17365D'); c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        for run in c.paragraphs[0].runs:
            run.font.bold = True; run.font.color.rgb = RGBColor(255,255,255); run.font.size = Pt(9)
        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER; set_cell_margins(c)
        if widths: c.width = Inches(widths[i])
    for ridx, values in enumerate(rows):
        cells = table.add_row().cells
        for i, value in enumerate(values):
            c = cells[i]; c.text = str(value); c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if ridx % 2: set_cell_shading(c,'EDF3F8')
            for run in c.paragraphs[0].runs: run.font.size = Pt(8.5)
            c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER
            set_cell_margins(c)
            if widths: c.width = Inches(widths[i])
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return table


def add_figure(doc, filename, caption):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(FIG/filename), width=Inches(6.25))
    cp = doc.add_paragraph(caption); cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.style = doc.styles['Caption']; cp.paragraph_format.keep_with_next = False


def add_bullet(doc, text):
    p = doc.add_paragraph(style='List Bullet'); p.add_run(text); return p


doc = Document()
sec = doc.sections[0]; sec.page_width = Inches(8.5); sec.page_height = Inches(11)
sec.top_margin = sec.bottom_margin = Inches(.72); sec.left_margin = sec.right_margin = Inches(.82)

styles = doc.styles
styles['Normal'].font.name = 'Aptos'; styles['Normal'].font.size = Pt(10.5)
styles['Normal'].paragraph_format.space_after = Pt(6); styles['Normal'].paragraph_format.line_spacing = 1.08
styles['Title'].font.name = 'Aptos Display'; styles['Title'].font.size = Pt(27); styles['Title'].font.bold = True; styles['Title'].font.color.rgb = RGBColor(0,0,0)
for style_name in ('Title','Subtitle'):
    pPr = styles[style_name].element.get_or_add_pPr()
    border = pPr.find(qn('w:pBdr'))
    if border is not None:
        pPr.remove(border)
for name, size in [('Heading 1',18),('Heading 2',13),('Heading 3',11)]:
    styles[name].font.name = 'Aptos Display'; styles[name].font.size = Pt(size); styles[name].font.bold = True; styles[name].font.color.rgb = RGBColor(0,0,0)
    styles[name].paragraph_format.space_before = Pt(12); styles[name].paragraph_format.space_after = Pt(5); styles[name].paragraph_format.keep_with_next = True
styles['Caption'].font.name='Aptos'; styles['Caption'].font.size=Pt(9); styles['Caption'].font.italic=True; styles['Caption'].font.color.rgb=RGBColor(65,65,65)

p = doc.add_paragraph(style='Title'); p.alignment = WD_ALIGN_PARAGRAPH.LEFT
p.add_run('Experiments on Static and Dynamic Cleaning Tasks')
p = doc.add_paragraph('PPO with local observations on 4 x 4 and 7 x 7 grids')
p.style = doc.styles['Subtitle']; p.paragraph_format.space_after = Pt(18)

doc.add_heading('Purpose and main finding', level=1)
doc.add_paragraph('This report documents the current experimental setup and results for static and dynamic cleaning tasks. The learning curves are treated as the primary evidence; checkpoint comparisons and behavioral interpretations are used afterward to explain the observed performance.')
doc.add_paragraph('The static sampled policies reached 100% all-clean success in 100 test episodes. The dynamic 4 x 4 average-reward run maintained 1.38% mean normalized dirt, while the dynamic 7 x 7 discounted run maintained 5.41%. These results are descriptive because every configuration currently has one training seed.')

doc.add_heading('Scope of comparison', level=1)
doc.add_paragraph('The transition from static to dynamic changes several factors at once. The dynamic task is therefore a new experimental stage rather than a single-variable extension of the static task. Direct numerical comparisons must account for the following simultaneous changes.')
add_table(doc,['Dimension','Static task','Dynamic task'],[
    ['Dirt state','Discrete levels 0, 1, 2, 3','Continuous values from 0 to 3'],
    ['Dirt evolution','No new dirt after reset','Per-cell event probability 0.05 per step; increment 0 to 0.1'],
    ['Transitions','Deterministic movement and action effects','Movement succeeds with probability 0.9; energy and cleaning are sampled'],
    ['Objective','Discounted PPO with progress reward','Discounted progress or experimental average remaining reward'],
    ['Training budget','2 million transitions','10 million transitions'],
    ['Success measure','All dirt equals zero at episode end','Mean normalized dirt and battery depletion rate'],
], widths=[1.35,2.45,2.65])

doc.add_heading('Experimental setup', level=1)
doc.add_heading('Environment settings', level=2)
add_table(doc,['Setting','Static','Dynamic'],[
    ['Grid sizes','4 x 4 and 7 x 7','4 x 4 and 7 x 7'],
    ['Episode horizon','2,000 steps','2,000 steps'],
    ['Action space','7 discrete actions: N, S, E, W, Clean, Charge, Stay','Same 7 discrete actions'],
    ['Observation','14 values: position, battery, local 3 x 3 view, relative dock direction','Same 14-value local observation'],
    ['Policy memory','None','None'],
    ['Dock position','Cell (1, 1)','Cell (1, 1)'],
    ['Obstacles','4 x 4: (2, 3), (3, 2); 7 x 7: (2, 4), (3, 6), (4, 2), (5, 5), (6, 3)','Same fixed layouts'],
    ['Cleanable cells','13 on 4 x 4; 43 on 7 x 7','13 on 4 x 4; 43 on 7 x 7'],
    ['Dirt state','Discrete levels 0, 1, 2, 3','Continuous range 0 to 3'],
    ['Movement success','1.0','0.9 per movement action'],
    ['Dirt appearance','None after reset','Independent probability 0.05 per cleanable cell per step'],
    ['Dirt increment','0','Uniform 0 to 0.1, multiplied by category weight'],
    ['Stay reward cost','0','0'],
    ['Battery capacity','100','100'],
    ['Move energy','1.0','Uniform 0.8 to 1.2'],
    ['Clean energy','2.0','Uniform 1.6 to 2.4'],
    ['Stay energy','0.1','Uniform 0.05 to 0.15'],
    ['Charge gain','5.0','Uniform 4.0 to 6.0'],
    ['Cleaning amount','1.0 dirt unit','Uniform 0.8 to 1.2'],
], widths=[1.55,2.25,2.65])

doc.add_page_break()
doc.add_heading('Initial episode conditions', level=2)
add_table(doc,['Initial variable','Static','Dynamic'],[
    ['Robot position','Starts at dock (1, 1)','Starts at dock (1, 1)'],
    ['Battery','100 of 100','100 of 100'],
    ['Dirt category probabilities per cleanable cell','Clean 0.45; level 1: 0.25; level 2: 0.20; level 3: 0.10','Clean 0.45; low 0.25; medium 0.20; high 0.10'],
    ['Dirt value after category sampling','Exactly 0, 1, 2, or 3','Clean = 0; low sampled from 0 to 1.2; medium from 1.2 to 2.4; high from 2.4 to 3.0'],
    ['Episode termination','Never terminated by cleaning; truncated only at the 2,000-step horizon','Never terminated by cleaning; truncated only at the 2,000-step horizon'],
], widths=[1.65,2.25,2.55])

doc.add_heading('Reward and cost settings', level=2)
add_table(doc,['Parameter','Static','Dynamic'],[
    ['Move cost','0.05','0.05'],
    ['Stay cost','0','0'],
    ['Clean cost','0.1','0.1'],
    ['Clean reward coefficient','15','15'],
    ['Clean on empty cell penalty','2','2'],
    ['Clean at dock penalty','2','2'],
    ['Charge cost','0.05','0.05'],
    ['Full or away-from-dock charge penalty','2','2'],
    ['Battery-depletion relocation penalty','60','60'],
    ['Global cleanliness coefficient','10','10'],
], widths=[2.65,1.7,2.1])

doc.add_page_break()
doc.add_heading('Algorithm settings', level=2)
add_table(doc,['Parameter','Static','Dynamic'],[
    ['Algorithm','PPO','PPO'],
    ['Parallel environments','8','8'],
    ['Steps per environment per rollout','256','256'],
    ['Transitions per rollout','2,048','2,048'],
    ['Batch size','256','256'],
    ['Epochs per update','4','4'],
    ['Policy class','MlpPolicy actor-critic','MlpPolicy actor-critic'],
    ['Learning rate','3e-4','1e-4'],
    ['GAE lambda','0.95','0.95'],
    ['Entropy coefficient','0.03','0.03'],
    ['Clip range','0.2','0.2'],
    ['Discount factor','0.995','0.995 discounted; 1.0 experimental average'],
], widths=[2.35,1.9,2.3])
doc.add_paragraph('A rollout contains 8 x 256 = 2,048 transitions. PPO finishes a full rollout before stopping, which explains actual totals of 2,000,896 and 10,000,384 transitions. Validation and test interactions are separate and are not included in these training counts.')

doc.add_heading('Actor and critic network', level=2)
add_table(doc,['Component','Architecture','Output'],[
    ['Input and feature extractor','14 normalized observation values; flatten operation; no recurrent state','14 features'],
    ['Actor or policy network','Separate multilayer perceptron: Linear 14 to 128, Tanh, Linear 128 to 128, Tanh','Seven action logits for the categorical action distribution'],
    ['Critic or value network','Separate multilayer perceptron: Linear 14 to 128, Tanh, Linear 128 to 128, Tanh','One scalar state-value estimate V(s)'],
    ['Parameter sharing','Actor and critic receive the same observation but do not share hidden layers','Separate learned hidden representations'],
    ['Initialization','Stable-Baselines3 ActorCriticPolicy defaults, including orthogonal initialization','Applied to actor and critic modules'],
], widths=[1.45,3.35,1.95])
doc.add_paragraph('The critic does not select an action. It estimates the expected return from the current observation and supplies the value baseline used to calculate PPO advantages. The actor uses those advantages to update the probabilities of the seven available actions.')

doc.add_heading('Global cleanliness objectives', level=2)
doc.add_paragraph('For the discounted configuration, the global reward is based on progress: alpha times the reduction in total dirt, normalized by maximum dirt capacity. The discounted return weights immediate reward more strongly than distant reward using gamma = 0.995.')
doc.add_paragraph('For the average configuration, the global reward penalizes dirt remaining after each step. A differential-reward wrapper subtracts an online estimate of the long-run mean reward. This configuration targets ongoing maintenance, but it is experimental and changes both the temporal objective and the global reward formula. It is therefore a comparison of objective-reward pairs, not a pure ablation of discounting alone.')

doc.add_heading('Results and learning curve analysis', level=1)
doc.add_paragraph('The four primary runs are compared by metric rather than placing four different metrics inside each run. Every curve uses the fixed validation set evaluated during training with the sampled policy. The orange vertical line marks the selected checkpoint. Curves are raw validation means with no scaling, clipping, smoothing, or confidence interval.')

add_figure(doc,'01_total_episode_reward.png','Figure 1. Total raw episode reward for the four primary runs.')
doc.add_paragraph('Reward is the direct optimization signal. Static 7 x 7 and dynamic 7 x 7 improve rapidly and then plateau, dynamic 4 x 4 rises gradually, and static 4 x 4 temporarily collapses near 0.65 million transitions. Absolute magnitude is not comparable because the reward laws differ; compare the learning shape within each panel.')

add_figure(doc,'02_primary_task_performance.png','Figure 2. Primary task-performance learning curves for the four runs.')
doc.add_paragraph('The static panels use all-clean success because dirt does not reappear. Both static tasks eventually reach 100% validation success, although their curves are non-monotonic. The dynamic panels use mean normalized dirt because dirt can reappear during the episode. Dynamic 4 x 4 converges to a lower dirt percentage than dynamic 7 x 7, consistent with the smaller search space.')

doc.add_page_break()
add_figure(doc,'03_battery_depletion.png','Figure 3. Battery-depletion learning curves for the four runs.')
doc.add_paragraph('Battery behavior must be read together with task performance. Later dynamic checkpoints can become cleaner while depleting the battery more often. This explains why the selected checkpoint may occur before the final training step and why reward or dirt alone is insufficient for checkpoint selection.')

doc.add_page_break()
add_figure(doc,'04_residual_dirt_state.png','Figure 4. Residual dirt-state learning curves for the four runs.')
doc.add_paragraph('For static tasks, final dirt shows whether the policy leaves any dirt at episode end. For dynamic tasks, near-clean cells measure the fraction of cells at or below 0.15 dirt. Near-clean is a diagnostic measure and is not equivalent to all-clean success.')

doc.add_heading('Selected checkpoint summary', level=1)
add_table(doc,['Task','Objective and reward','Best step','Primary test result','Depletion rate'],[
    ['Static 4 x 4','Discounted + progress','1.15 M','100% all-clean','0.000 / 1k steps'],
    ['Static 7 x 7','Discounted + progress','1.10 M','100% all-clean','0.065 / 1k steps'],
    ['Dynamic 4 x 4','Average + remaining','8.95 M','1.38% mean dirt','0.005 / 1k steps'],
    ['Dynamic 7 x 7','Discounted + progress','1.60 M','5.41% mean dirt','0.025 / 1k steps'],
], widths=[1.2,1.55,0.8,1.65,1.2])

doc.add_heading('Other interpretations', level=1)
doc.add_heading('Sampled and argmax behavior', level=2)
doc.add_paragraph('The reported primary results use sampled actions, meaning actions are drawn from the policy probability distribution. Argmax always chooses the highest-probability action. Static success under sampling does not imply equivalent argmax performance; both modes should remain separately reported.')

doc.add_heading('Why the last checkpoint may be worse', level=2)
doc.add_paragraph('PPO updates the policy from newly collected trajectories. An update can improve one behavior while degrading another, and reward optimization does not perfectly match all-clean success or battery safety. The observed non-monotonic curves support checkpoint selection through validation and motivate reporting both best and final checkpoints.')

doc.add_heading('Stay behavior in static tasks', level=2)
doc.add_paragraph('Static dirt does not reappear, and Stay has zero reward cost. Once the relevant dirt is cleaned, remaining still can conserve movement cost and battery. Occasional Stay actions are also expected under policy sampling. This behavior is appropriate for the static task but should not be interpreted as evidence of long-run maintenance ability.')

doc.add_heading('Small dirt in dynamic tasks', level=2)
doc.add_paragraph('The dynamic policy may pass over very small positive dirt even when it is visible. Cleaning has a fixed cost and energy use, while the cleaning bonus scales with the amount removed. For sufficiently small dirt, the immediate net cleaning reward can be weak or negative. Sampling, local observations, and learned preference for higher-value targets can further contribute to this behavior.')

doc.add_heading('Limitations and next experiments', level=1)
add_bullet(doc,'Run at least three training seeds per configuration and report mean and variation across seeds.')
add_bullet(doc,'Separate the objective and reward ablations: discounted-progress, discounted-remaining, average-progress, and average-remaining under the same environment settings.')
add_bullet(doc,'Revisit the cleaning reward for small dirt, for example with a minimum positive cleaning bonus, then retrain rather than modifying only the viewer.')
add_bullet(doc,'Define a checkpoint score that jointly constrains mean dirt, residual dirty cells, and battery depletion.')
add_bullet(doc,'Compare PPO with additional algorithms under identical observation, environment, evaluation seeds, horizon, and transition budget.')
doc.add_paragraph('The current results establish working static baselines and promising dynamic baselines. They do not yet establish robustness or isolate which individual change from static to dynamic causes the performance difference.')

footer = sec.footer.paragraphs[0]; footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
footer.add_run('Cleaning robot experiments  |  18 November 2026').font.size = Pt(8)

OUT.parent.mkdir(parents=True, exist_ok=True)
doc.save(OUT)
print(OUT)

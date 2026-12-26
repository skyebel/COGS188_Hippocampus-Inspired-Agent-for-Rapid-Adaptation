# Prioritized Replay Meets Predictive Maps: A Hippocampus-Inspired Agent for Rapid Adaptation in Changing Environments
Authors: Elizabeth Kao, Skylar Belsher, Siddhant Bhardwaj

## Abstract
Animals can adjust quickly when a reward moves or a path through their environment changes, while standard reinforcement learning (RL) agents often need many more trials to do the same. We tested whether an agent inspired by the hippocampus adapts faster. Our main agent combines a successor representation (SR), a predictive map of future state visits, with offline replay prioritized by the "need x gain" rule from Mattar and Daw. All data came from simulation in a 29x29 multi-room maze with 738 states, where each move slips 10% of the time. After each agent learned the maze, we either moved a doorway (transition revaluation) or swapped the goal rewards (reward revaluation). We compared the main agent to Q-learning, a model-based planner, SR-TD, and SR-Dyna with uniform replay, using 50 seeds for transition revaluation. Performance was the exact value of each agent's greedy policy, scaled from random (0) to optimal (1). After the layout change, the planner did best (mean AUC 0.98), and SR-Dyna came fairly close (0.87) with about 1.7% as many backups. SR with prioritized replay did worse than both SR-Dyna and Q-learning (0.71 vs. 0.81), so our main hypothesis was not supported.

## Results

All results below come from `models_and_mazes/Evaluation_and_Analysis.ipynb` run in final mode.

### Transition revaluation

The summary table shows performance after the layout change for both tasks. On transition revaluation, the model-based planner had the highest AUC (mean 0.975, 95% CI 0.947 to 0.991), followed by SR-Dyna with uniform replay (0.867, CI 0.807 to 0.918), Q-learning (0.807, CI 0.801 to 0.812), SR with prioritized replay (0.713, CI 0.676 to 0.749), and SR-TD (0.022, CI 0.021 to 0.023).

| task | agent | n_runs | auc | recovered | recovery_time | regret | total_replay_updates | criterion_met |
|---|---|---|---|---|---|---|---|---|
| reward_revaluation | model_based_planner | 5 | 0.689 | 0.400 | 10.000 | 34.587 | 61,687,239.6 | 1.000 |
| reward_revaluation | q_learning | 13 | 0.000 | 0.000 | NaN | 92.406 | 0.0 | 0.000 |
| reward_revaluation | sr_dyna | 5 | 0.589 | 0.400 | 49.000 | 39.900 | 859,400.0 | 0.000 |
| reward_revaluation | sr_prioritized | 5 | 0.000 | 0.000 | NaN | 92.405 | 3,995,040.0 | 0.000 |
| reward_revaluation | sr_td | 5 | 0.000 | 0.000 | NaN | 92.405 | 0.0 | 0.000 |
| transition_revaluation | model_based_planner | 50 | 0.975 | 1.000 | 13.400 | 6.967 | 15,004,942.8 | 1.000 |
| transition_revaluation | q_learning | 50 | 0.807 | 1.000 | 94.560 | 22.726 | 0.0 | 1.000 |
| transition_revaluation | sr_dyna | 50 | 0.867 | 0.740 | 14.405 | 14.029 | 252,392.0 | 1.000 |
| transition_revaluation | sr_prioritized | 50 | 0.713 | 0.640 | 90.625 | 27.228 | 346,926.8 | 1.000 |
| transition_revaluation | sr_td | 50 | 0.022 | 0.000 | NaN | 92.205 | 0.0 | 0.000 |

The learning curves below split the agents into roughly two groups. The planner and SR-Dyna were already close to optimal in the first episode after the change, since the planning or replay they did during that episode was enough to take in the new layout. Q-learning and SR with prioritized replay both started around 0.27 and improved gradually. Q-learning passed the 0.9 threshold around episode 90 and then leveled off near optimal, while SR with prioritized replay leveled off around 0.78 and stayed below 0.85 through the end of the 200 episodes. SR-TD stayed close to zero the whole time.

SR-Dyna's wide confidence interval comes from a handful of seeds that did poorly. In 13 of its 50 runs it never reached the recovery threshold, and two of those runs had an AUC of only about 0.22.

![Transition revaluation learning curve](models_and_mazes/evaluation_outputs/final/transition_revaluation_learning_curve.png)

![Transition revaluation AUC](models_and_mazes/evaluation_outputs/final/transition_revaluation_auc.png)

### Statistical tests

A Kruskal-Wallis test showed that the five agents differed in AUC on transition revaluation ($H = 184.8$, $p < 0.001$, $\epsilon^2 = 0.74$). The table below lists the planned pairwise comparisons with Holm-corrected p-values. SR with prioritized replay had lower AUC than SR-Dyna (mean difference -0.15, rank-biserial $r = -0.57$, $p < 0.001$) and lower AUC than Q-learning (difference -0.09, $r = -0.47$, $p < 0.001$). It was also lower than the planner in all but one seed (difference -0.26, $r = -0.96$, $p < 0.001$) and higher than SR-TD in every seed (difference +0.69, $r = 1.0$, $p < 0.001$). The matched-seed Wilcoxon tests gave the same conclusions for all four comparisons (Holm-corrected $p < 0.001$).

| hypothesis | task | first | second | n_pairs | mean_auc_difference | p_holm | rank_biserial | paired_p_holm |
|---|---|---|---|---|---|---|---|---|
| H1 | reward_revaluation | sr_td | q_learning | 5 | 0.0000 | 1.0000 | 0.4400 | 1.0000 |
| H1 | transition_revaluation | sr_td | q_learning | 50 | -0.7846 | 0.0000 | -1.0000 | 0.0000 |
| H1 | transition_revaluation | sr_dyna | sr_td | 50 | 0.8453 | 0.0000 | 1.0000 | 0.0000 |
| H1 | transition_revaluation | sr_prioritized | sr_td | 50 | 0.6906 | 0.0000 | 1.0000 | 0.0000 |
| H2 | transition_revaluation | sr_prioritized | sr_td | 50 | 0.6906 | 0.0000 | 1.0000 | 0.0000 |
| H2 | transition_revaluation | sr_prioritized | sr_dyna | 50 | -0.1546 | 0.0000 | -0.5736 | 0.0004 |
| H2 | transition_revaluation | sr_prioritized | model_based_planner | 50 | -0.2627 | 0.0000 | -0.9584 | 0.0000 |
| H2 | transition_revaluation | sr_prioritized | q_learning | 50 | -0.0940 | 0.0004 | -0.4656 | 0.0002 |

### Recovery and computational cost

All 50 runs recovered for the planner and for Q-learning, compared to 37 of 50 for SR-Dyna, 32 of 50 for SR with prioritized replay, and none for SR-TD. Among the runs that did recover, the planner and SR-Dyna usually reached the threshold at episode 10, which is the earliest possible value under our 10-episode moving average. A few slower runs pulled their averages up to about 13 and 14 episodes, including one planner run that did not recover until episode 144. Q-learning and SR with prioritized replay took about 95 and 91 episodes. The agents also used very different amounts of computation after the change. The planner performed about 15.0 million backups, SR with prioritized replay about 347,000, and SR-Dyna about 252,000. This means SR-Dyna got most of the planner's performance with roughly 1.7% of its backups.

![Transition revaluation recovery](models_and_mazes/evaluation_outputs/final/transition_revaluation_recovery.png)

![Transition revaluation compute](models_and_mazes/evaluation_outputs/final/transition_revaluation_compute.png)

### Effect of replay on the SR (H1)

Both SR agents with replay did much better than SR-TD, which has no replay (Holm-corrected $p < 0.001$ for both). SR-TD was also worse than Q-learning in every seed (difference -0.78). However, SR-TD never met the pre-change training criterion in any of its 50 runs, so it never learned the original maze to begin with. Its poor result after the change probably says more about its learning rates than about how well it adapts. For comparison, the planner needed about 30 training episodes on average to meet the criterion, SR-Dyna about 68, Q-learning about 277, and SR with prioritized replay about 311.

### Reward revaluation

We ran reward revaluation with 5 seeds per agent (13 runs were available for Q-learning). This task turned out to be harder to learn under our default settings than we expected. Only the planner met the training criterion before the change. Q-learning, SR-TD, SR-Dyna and SR with prioritized replay all hit the 500-episode limit without meeting it on any seed. After the swap, Q-learning, SR-TD and SR with prioritized replay stayed at an AUC of 0. SR-Dyna improved over the first 50 to 75 episodes, reached a mean AUC of 0.59, and recovered in 2 of 5 runs. The planner had a mean AUC of 0.69. It recovered right away in 2 runs, but in the other 3 it stayed at about 0.49 for the whole phase, which suggests it kept going to the goal it already knew and never found out that the other goal had become more valuable. Because most agents did not learn this task before the change, these runs cannot really test the reward revaluation part of H1.

![Reward revaluation learning curve](models_and_mazes/evaluation_outputs/final/reward_revaluation_learning_curve.png)

## Successor Representation Place Fields: Learned and Theoretical

[This notebook](models_and_mazes/Place_Field_Analysis.ipynb) examines the spatial structure of the successor representations (SRs) obtained in the maze experiments. No additional training is performed; all quantities are derived from the saved snapshots and maze layouts.

Two representations are compared. The learned SR (`pre_M`, `post_M`) is the state-level matrix stored by each agent. The theoretical SR is $M^\pi=(I-\gamma P_\pi)^{-1}$, where $\pi$ is the ε-greedy policy derived from the saved action values and $P_\pi$ is the corresponding transition matrix, including the 10% slip probability. The latter describes the converged SR under that policy and should not be interpreted as knowledge acquired by the agent.

Following Stachenfeld et al. (2017), the place field of state s′ is taken to be the column `M[:, s′]`. Goal states are terminal and are not counted as occupied. Replay direction is not analyzed because replay logs were not saved.

### Measures

Field size is the participation ratio, $(\sum x)^2/\sum x^2$, interpreted as the effective number of states in a field.

Backward skew is computed along the greedy, slip-free path from the start state as (behind − ahead)/(behind + ahead), using offsets of one to five steps. It is a model analogue of the asymmetry reported by Mehta et al. (2000), not an equivalent measurement. It is undefined when the path is too short.

### Place field maps

The maps show four reference locations for seed 1000 in the transition revaluation task, before and after the change. Each panel is scaled to its own maximum; extent and shape may therefore be compared, but absolute field strength may not. Walls are shown in black and the reference state is marked in red.

![Place fields, pre-change](models_and_mazes/evaluation_outputs/final/place_fields_pre.png)

![Place fields, post-change](models_and_mazes/evaluation_outputs/final/place_fields_post.png)

### General observations from the maps

In most panels, the learned fields are concentrated near the reference state and are smaller than the corresponding theoretical fields. Fields are generally confined by walls, with any spread into neighboring rooms occurring near doorways. The SR-TD learned fields are compact and roughly symmetric at most locations. Several fields of the two replay agents, particularly SR-Dyna, are elongated or extend predominantly to one side of the reference state. Theoretical fields can span one or more rooms, and their extent varies with the policy from which they were computed.

### Limits of interpretation

The maps represent one seed and four selected locations, and they cannot establish how common any pattern is. The selected locations do not include the doorways altered in the transition revaluation task, so no conclusion can be drawn about remapping in response to that change. Differences between agents cannot be attributed to replay alone, since the agents also differ in their experience and resulting policies. The maps do not show that broader fields lead to better adaptation. Containment by walls in the theoretical fields follows from the transition matrix used to compute them. No neural data were analyzed, and resemblance to hippocampal place fields therefore remains qualitative. Nothing can be said about forward or reverse replay.

### Summary of quantitative results

Values are means across seeds of the median field size, in states.

| Learned SR | Transition revaluation (50 seeds) | Reward revaluation (5 seeds) | Tolman detour (1 seed) |
|---|---|---|---|
| SR-TD | about 1.2 | 1.6–1.8 | 1.5–1.7 |
| SR-prioritized | about 1.4 | 2.1–2.4 | not run |
| SR-Dyna | about 1.6 | 19–21 | 14–30 |

Learned fields remained narrow for SR-TD and SR-prioritized. SR-Dyna produced broader fields in the reward revaluation and Tolman detour tasks, but not in transition revaluation. Theoretical fields were considerably broader than learned fields in most conditions. No statistical tests were performed, and the single-seed Tolman detour results are illustrative only.

Positive backward skew is largely expected by construction, because an SR column under a directed policy weights states from which the reference state will subsequently be reached. It does not constitute independent evidence of hippocampus-like coding.

### References

Mehta, M. R., Quirk, M. C., & Wilson, M. A. (2000). Experience-dependent asymmetric shape of hippocampal receptive fields. *Neuron, 25*, 707–715.

Stachenfeld, K. L., Botvinick, M. M., & Gershman, S. J. (2017). The hippocampus as a predictive map. *Nature Neuroscience, 20*, 1643–1653.

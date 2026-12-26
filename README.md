# Prioritized Replay Meets Predictive Maps: A Hippocampus-Inspired Agent for Rapid Adaptation in Changing Environments
Authors: Elizabeth Kao, Skylar Belsher, Siddhant Bhardwaj

## Abstract
Animals can adjust quickly when a reward moves or a path through their environment changes, while standard reinforcement learning (RL) agents often need many more trials to do the same. We tested whether an agent inspired by the hippocampus adapts faster. Our main agent combines a successor representation (SR), a predictive map of future state visits, with offline replay prioritized by the "need x gain" rule from Mattar and Daw. All data came from simulation in a 29x29 multi-room maze with 738 states, where each move slips 10% of the time. After each agent learned the maze, we either moved a doorway (transition revaluation) or swapped the goal rewards (reward revaluation). We compared the main agent to Q-learning, a model-based planner, SR-TD, and SR-Dyna with uniform replay, using 50 seeds for transition revaluation. Performance was the exact value of each agent's greedy policy, scaled from random (0) to optimal (1). After the layout change, the planner did best (mean AUC 0.98), and SR-Dyna came fairly close (0.87) with about 1.7% as many backups. SR with prioritized replay did worse than both SR-Dyna and Q-learning (0.71 vs. 0.81), so our main hypothesis was not supported.

## Results

The full project report can be found in [Final_Rat-Brained.ipynb](https://github.com/skyebel/COGS188_Hippocampus-Inspired-Agent-for-Rapid-Adaptation/blob/main/Final_Rat-Brained.ipynb). 

The original plan is in [Proposal_Project_Rat-Brained.ipynb](https://github.com/skyebel/COGS188_Hippocampus-Inspired-Agent-for-Rapid-Adaptation/blob/main/Proposal_Project_Rat-Brained.ipynb).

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


## Discussion

### Interpreting the result

Our main hypothesis (H2) was that adding need x gain replay to an SR agent would help it recover from a layout change faster than uniform replay with the same budget, and bring it closer to the model-based planner. The results were counterintuitive. With 50 seeds, SR with prioritized replay had lower AUC than SR-Dyna, and it was the only replay agent that did worse than Q-learning, which does no replay at all. It also learned the original maze about as slowly as Q-learning did. Replay itself did help, since both SR agents with replay did far better than SR-TD, but the way our agent chose what to replay seems to have hurt performance.

One possible reason is how the gain term interacts with our $\epsilon$-greedy policy. Mattar and Daw used a softmax policy, where nearly every backup shifts the action probabilities a little, so gain changes smoothly<sup>[8]</sup>. Under $\epsilon$-greedy, a backup only has nonzero gain if it changes which action is best in a state. Most backups, including the ones that gradually pass new value information back from the goal, therefore have a gain of zero. When that happens our code uses a very small floor value for gain, and the choice of what to replay ends up depending mostly on need. Need is highest for states near the agent, so replay tends to stay close to where the agent currently is instead of spreading the effect of the change across the maze the way uniform replay does. We did not test this directly, so it should be read as a hypothesis for future work and not as a finding.

The comparison between SR-Dyna and the planner was the most encouraging part of our results. SR-Dyna reached a mean AUC of 0.87, compared to 0.98 for the planner, while using about 1.7% as many backups. This is in line with the motivation for our project, which was that a predictive map combined with a modest amount of offline replay might get close to model-based flexibility at a much lower cost<sup>[5]</sup>. SR-Dyna was less reliable than the planner, though. It failed to recover in 13 of 50 runs, while the planner recovered in all of them.

We could only partly test H1. On transition revaluation, SR-TD did worse than Q-learning, which is the direction H1 predicts, but SR-TD also never learned the maze before the change, so we cannot tell whether this reflects a problem with adapting or a problem with learning in general. Reward revaluation was supposed to show the SR's main advantage, but under our default settings most agents never learned the task before the change, so these runs do not tell us much about H1.


## References

1. Sutton, R. S. (1991). Dyna, an integrated architecture for learning, planning, and reacting. *SIGART Bulletin*, 2(4). https://doi.org/10.1145/122344.122377
2. Dayan, P. (1993). Improving generalization for temporal difference learning: The successor representation. *Neural Computation*, 5(4). https://doi.org/10.1162/neco.1993.5.4.613
3. Momennejad, I., Russek, E. M., Cheong, J. H., Botvinick, M. M., Daw, N. D., & Gershman, S. J. (2017). The successor representation in human reinforcement learning. *Nature Human Behaviour*. https://doi.org/10.1038/s41562-017-0180-8
4. Stachenfeld, K. L., Botvinick, M. M., & Gershman, S. J. (2017). The hippocampus as a predictive map. *Nature Neuroscience*. https://doi.org/10.1038/nn.4650
5. Russek, E. M., Momennejad, I., Botvinick, M. M., Gershman, S. J., & Daw, N. D. (2017). Predictive representations can link model-based reinforcement learning to model-free mechanisms. *PLOS Computational Biology*. https://doi.org/10.1371/journal.pcbi.1005768
6. Foster, D. J., & Wilson, M. A. (2006). Reverse replay of behavioural sequences in hippocampal place cells during the awake state. *Nature*. https://doi.org/10.1038/nature04587
7. McClelland, J. L., McNaughton, B. L., & O'Reilly, R. C. (1995). Why there are complementary learning systems in the hippocampus and neocortex. *Psychological Review*.
8. Mattar, M. G., & Daw, N. D. (2018). Prioritized memory access explains planning and hippocampal replay. *Nature Neuroscience*. https://doi.org/10.1038/s41593-018-0232-z
9. Schultz, W., Dayan, P., & Montague, P. R. (1997). A neural substrate of prediction and reward. *Science*, 275(5306). https://doi.org/10.1126/science.275.5306.1593
10. Mnih, V., Kavukcuoglu, K., Silver, D., et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529–533. https://doi.org/10.1038/nature14236
11. Lattimore, T., & Szepesvári, C. (2020). *Bandit Algorithms*. Cambridge University Press. https://doi.org/10.1017/9781108571401
12. Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2). https://www.jstor.org/stable/4615733

## New Exploratory Analysis: Successor Representation Place Fields

This analysis is exploratory and was not one of the tested hypotheses. [This notebook](models_and_mazes/Place_Field_Analysis.ipynb) compares the learned SR stored by each agent with the theoretical SR computed from the saved action values, which should not be interpreted as knowledge acquired by the agent. The place field of state s′ is taken to be the column `M[:, s′]`.

<table>
  <tr>
    <th>Pre-change</th>
    <th>Post-change</th>
  </tr>
  <tr>
    <td width="50%"><img src="exploration_tests/place_fields_pre.png" alt="Place fields, pre-change" width="100%"></td>
    <td width="50%"><img src="exploration_tests/place_fields_post.png" alt="Place fields, post-change" width="100%"></td>
  </tr>
</table>

*Four reference locations (red) for seed 1000, transition revaluation. Each panel is scaled to its own maximum. Click a figure to enlarge.*

In most panels, the learned fields are concentrated near the reference state and are smaller than the corresponding theoretical fields. These maps represent one seed and four selected locations, and resemblance to hippocampal place fields remains qualitative.

| Learned field size (states) | Transition (50 seeds) | Reward (5 seeds) | Tolman detour (1 seed) |
|---|---|---|---|
| SR-TD | about 1.2 | 1.6–1.8 | 1.5–1.7 |
| SR-prioritized | about 1.4 | 2.1–2.4 | not run |
| SR-Dyna | about 1.6 | 19–21 | 14–30 |

*Field size is the effective number of states in a field (participation ratio). No statistical tests were performed.*

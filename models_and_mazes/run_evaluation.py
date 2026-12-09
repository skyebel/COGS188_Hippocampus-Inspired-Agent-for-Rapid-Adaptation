"""Run full-size default-hyperparameter evaluation; save each completed run."""
import os
# Limit numerical library threads before importing NumPy/SciPy.
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(key, '1')
import argparse
from pathlib import Path
from agents import AGENTS
from envs import TASKS
from experiments.config import EVAL_SEEDS, MAX_TRAIN_EPISODES, POST_EPISODES
from experiments.runs import run_grid

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, default=50, choices=range(1, 51), metavar='1-50')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--tasks', nargs='+', choices=TASKS, default=list(TASKS))
    parser.add_argument('--agents', nargs='+', choices=list(AGENTS), default=list(AGENTS))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    root = Path(__file__).resolve().parent / 'runs'
    print(f'Running/resuming {len(args.tasks)*len(args.agents)*args.seeds} requested runs in {root}', flush=True)
    run_grid(args.tasks, args.agents, EVAL_SEEDS[:args.seeds], str(root), n_post=POST_EPISODES,
             n_workers=args.workers, scale='full', max_episodes=MAX_TRAIN_EPISODES, max_steps=1000, slip=0.10)
    print('Requested runs complete.', flush=True)

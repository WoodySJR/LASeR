"""
Main command-line entrypoint for LASeR single-task optimization,
scalability experiments (e.g. 10x10 grids), knowledge-transfer-initialized
evolution, and ablation studies (Song et al., ICLR 2025).

Example usage:
  export OPENAI_API_KEY="sk-..."
  python main.py --tasks Carrier-v0 --seed 0
  python main.py --tasks Walker-v0 --structure-shape 10 10 --seed 0
  python main.py --tasks BridgeWalker-v0 --init-dir saved_transfer/walker_to_bridgewalker
"""

import random
import time

import numpy as np
import torch

from LLM.run_llm import run
from ppo.arguments import get_args


def set_global_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    try:
        torch.multiprocessing.set_start_method("spawn")
    except RuntimeError:
        pass

    args = get_args()
    set_global_seeds(args.seed)

    shape = (int(args.structure_shape[0]), int(args.structure_shape[1]))

    for task in args.tasks:
        if args.experiment_name and len(args.tasks) == 1:
            exp_name = args.experiment_name
        elif args.experiment_name:
            exp_name = "{}_{}".format(args.experiment_name, task)
        else:
            timestamp = time.strftime("%Y-%m-%d-%H_%M_%S", time.localtime())
            exp_name = "{}_LASeR_seed{}_{}".format(task, args.seed, timestamp)

        run(
            args=args,
            experiment_name=exp_name,
            structure_shape=shape,
            pop_size=args.pop_size,
            max_evaluations=args.max_evaluations,
            train_iters=args.train_iters,
            num_cores=args.num_cores,
            env_name=task,
        )


if __name__ == "__main__":
    main()

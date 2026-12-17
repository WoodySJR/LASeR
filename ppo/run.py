"""
Inner-loop PPO controller optimization for VSR fitness evaluation (Section 3.5).

Trains an MLP policy via Proximal Policy Optimization (Schulman et al., 2017)
and returns the best deterministic cumulative episode reward achieved over
`termination_condition` iterations, while saving `robot_<label>_controller.pt`
compatible with EvoGym's `visualize.py` and survivor controller propagation.
"""

import os
import sys
import time
from collections import deque

import numpy as np
import torch

_CURR_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_CURR_DIR, ".."))
for _ext_candidate in (
    os.path.join(_REPO_ROOT, "externals", "pytorch_a2c_ppo_acktr_gail"),
    os.path.abspath(os.path.join(_REPO_ROOT, "..", "externals", "pytorch_a2c_ppo_acktr_gail")),
):
    if os.path.isdir(_ext_candidate) and _ext_candidate not in sys.path:
        sys.path.insert(0, _ext_candidate)

from a2c_ppo_acktr import algo
from a2c_ppo_acktr.model import Policy
from a2c_ppo_acktr.storage import RolloutStorage
import evogym.envs  # noqa: F401 - registers EvoGym gym environments

from ppo import utils
from ppo.evaluate import evaluate
from ppo.envs import make_vec_envs


def _controller_checkpoint_path(args, env_name, saving_convention):
    if saving_convention is not None:
        return os.path.join(
            saving_convention[0],
            "robot_{}_controller.pt".format(saving_convention[1]),
        )
    out_dir = os.path.join(args.save_dir, args.algo)
    os.makedirs(out_dir, exist_ok=True)
    return os.path.join(out_dir, env_name + ".pt")


def run_ppo(
    idd,
    args,
    env_name,
    structure,
    termination_condition,
    saving_convention,
    override_env_name=None,
    verbose=True,
):
    assert (structure is None) == (termination_condition is None) and (
        structure is None
    ) == (saving_convention is None)

    if override_env_name:
        env_name = override_env_name

    if verbose:
        print("Starting training on \n{}\nat {}...\n".format(structure, saving_convention))

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    if args.cuda and torch.cuda.is_available() and args.cuda_deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    if saving_convention is not None:
        # Scope monitor logs inside the experiment directory to prevent `/tmp/gym` collisions
        rel_log = os.path.basename(os.path.normpath(args.log_dir)) or "logs"
        log_dir = os.path.join(
            saving_convention[0], rel_log, "robot_{}".format(saving_convention[1])
        )
    else:
        log_dir = args.log_dir
    eval_log_dir = log_dir + "_eval"
    utils.cleanup_log_dir(log_dir)
    utils.cleanup_log_dir(eval_log_dir)

    torch.set_num_threads(1)
    if args.cuda and torch.cuda.is_available():
        num_gpus = max(1, torch.cuda.device_count())
        device = torch.device("cuda:{}".format(int(idd) % num_gpus))
    else:
        device = torch.device("cpu")

    robot_pair = (
        (structure.body, structure.connections)
        if hasattr(structure, "body")
        else structure
    )

    envs = make_vec_envs(
        env_name,
        robot_pair,
        args.seed,
        args.num_processes,
        args.gamma,
        log_dir,
        device,
        False,
    )

    max_determ_avg_reward = float("-inf")
    try:
        actor_critic = Policy(
            envs.observation_space.shape,
            envs.action_space,
            base_kwargs={"recurrent": args.recurrent_policy},
        )
        actor_critic.to(device)

        if args.algo == "a2c":
            agent = algo.A2C_ACKTR(
                actor_critic,
                args.value_loss_coef,
                args.entropy_coef,
                lr=args.lr,
                eps=args.eps,
                alpha=args.alpha,
                max_grad_norm=args.max_grad_norm,
            )
        elif args.algo == "ppo":
            agent = algo.PPO(
                actor_critic,
                args.clip_param,
                args.ppo_epoch,
                args.num_mini_batch,
                args.value_loss_coef,
                args.entropy_coef,
                lr=args.lr,
                eps=args.eps,
                max_grad_norm=args.max_grad_norm,
            )
        elif args.algo == "acktr":
            agent = algo.A2C_ACKTR(
                actor_critic, args.value_loss_coef, args.entropy_coef, acktr=True
            )
        else:
            raise ValueError("Unsupported RL algorithm: {}".format(args.algo))

        if args.gail:
            from a2c_ppo_acktr.algo import gail

            assert len(envs.observation_space.shape) == 1
            discr = gail.Discriminator(
                envs.observation_space.shape[0] + envs.action_space.shape[0],
                100,
                device,
            )
            file_name = os.path.join(
                args.gail_experts_dir,
                "trajs_{}.pt".format(env_name.split("-")[0].lower()),
            )
            expert_dataset = gail.ExpertDataset(
                file_name, num_trajectories=4, subsample_frequency=20
            )
            drop_last = len(expert_dataset) > args.gail_batch_size
            gail_train_loader = torch.utils.data.DataLoader(
                dataset=expert_dataset,
                batch_size=args.gail_batch_size,
                shuffle=True,
                drop_last=drop_last,
            )

        rollouts = RolloutStorage(
            args.num_steps,
            args.num_processes,
            envs.observation_space.shape,
            envs.action_space,
            actor_critic.recurrent_hidden_state_size,
        )

        obs = envs.reset()
        rollouts.obs[0].copy_(obs)
        rollouts.to(device)

        episode_rewards = deque(maxlen=10)
        start = time.time()
        num_updates = int(args.num_env_steps) // args.num_steps // args.num_processes

        def _evaluate_and_checkpoint():
            nonlocal max_determ_avg_reward
            vec_norm = utils.get_vec_normalize(envs)
            obs_rms = getattr(vec_norm, "obs_rms", None)
            determ_avg_reward = evaluate(
                args.num_evals,
                actor_critic,
                obs_rms,
                env_name,
                robot_pair,
                args.seed,
                args.num_processes,
                eval_log_dir,
                device,
            )
            if verbose:
                if saving_convention is not None:
                    print(
                        "Evaluated {} using {} episodes. Mean reward: {}\n".format(
                            saving_convention[1],
                            args.num_evals,
                            np.mean(determ_avg_reward),
                        )
                    )
                else:
                    print(
                        "Evaluated using {} episodes. Mean reward: {}\n".format(
                            args.num_evals, np.mean(determ_avg_reward)
                        )
                    )

            if determ_avg_reward > max_determ_avg_reward:
                max_determ_avg_reward = determ_avg_reward
                ckpt_path = _controller_checkpoint_path(args, env_name, saving_convention)
                if verbose:
                    print(
                        "Saving {} with avg reward {}\n".format(
                            ckpt_path, max_determ_avg_reward
                        )
                    )
                torch.save([actor_critic, obs_rms], ckpt_path)

        for j in range(num_updates):
            if args.use_linear_lr_decay:
                utils.update_linear_schedule(
                    agent.optimizer,
                    j,
                    num_updates,
                    agent.optimizer.lr if args.algo == "acktr" else args.lr,
                )

            for step in range(args.num_steps):
                with torch.no_grad():
                    (
                        value,
                        action,
                        action_log_prob,
                        recurrent_hidden_states,
                    ) = actor_critic.act(
                        rollouts.obs[step],
                        rollouts.recurrent_hidden_states[step],
                        rollouts.masks[step],
                    )

                obs, reward, done, infos = envs.step(action)

                for info in infos:
                    if "episode" in info:
                        episode_rewards.append(info["episode"]["r"])

                masks = torch.FloatTensor([[0.0] if done_ else [1.0] for done_ in done])
                bad_masks = torch.FloatTensor(
                    [[0.0] if "bad_transition" in info else [1.0] for info in infos]
                )
                rollouts.insert(
                    obs,
                    recurrent_hidden_states,
                    action,
                    action_log_prob,
                    value,
                    reward,
                    masks,
                    bad_masks,
                )

            with torch.no_grad():
                next_value = actor_critic.get_value(
                    rollouts.obs[-1],
                    rollouts.recurrent_hidden_states[-1],
                    rollouts.masks[-1],
                ).detach()

            if args.gail:
                if j >= 10:
                    envs.venv.eval()
                gail_epoch = 100 if j < 10 else args.gail_epoch
                for _ in range(gail_epoch):
                    discr.update(
                        gail_train_loader,
                        rollouts,
                        utils.get_vec_normalize(envs)._obfilt,
                    )
                for step in range(args.num_steps):
                    rollouts.rewards[step] = discr.predict_reward(
                        rollouts.obs[step],
                        rollouts.actions[step],
                        args.gamma,
                        rollouts.masks[step],
                    )

            rollouts.compute_returns(
                next_value,
                args.use_gae,
                args.gamma,
                args.gae_lambda,
                args.use_proper_time_limits,
            )

            agent.update(rollouts)
            rollouts.after_update()

            if j % args.log_interval == 0 and len(episode_rewards) > 1 and verbose:
                total_num_steps = (j + 1) * args.num_processes * args.num_steps
                elapsed = max(time.time() - start, 1e-6)
                print(
                    "Updates {}, num timesteps {}, FPS {} \n"
                    " Last {} training episodes: mean/median reward {:.1f}/{:.1f}, "
                    "min/max reward {:.1f}/{:.1f}\n".format(
                        j,
                        total_num_steps,
                        int(total_num_steps / elapsed),
                        len(episode_rewards),
                        np.mean(episode_rewards),
                        np.median(episode_rewards),
                        np.min(episode_rewards),
                        np.max(episode_rewards),
                    )
                )

            if (
                args.eval_interval is not None
                and len(episode_rewards) > 1
                and j % args.eval_interval == 0
            ):
                _evaluate_and_checkpoint()

            if termination_condition is not None and termination_condition(j):
                if max_determ_avg_reward == float("-inf"):
                    _evaluate_and_checkpoint()
                if verbose:
                    print(
                        "{} has met termination condition ({})...terminating...\n".format(
                            saving_convention, j
                        )
                    )
                return float(max_determ_avg_reward)

        if max_determ_avg_reward == float("-inf"):
            _evaluate_and_checkpoint()
        return float(max_determ_avg_reward)
    finally:
        envs.close()
        if saving_convention is not None:
            utils.remove_temp_log_dir(log_dir)
            utils.remove_temp_log_dir(eval_log_dir)

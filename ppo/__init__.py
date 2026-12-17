"""PPO inner-loop control optimization package for LASeR."""

from typing import Any

from ppo.arguments import get_args


def __getattr__(name: str) -> Any:
    if name == "run_ppo":
        from ppo.run import run_ppo

        return run_ppo
    raise AttributeError("module 'ppo' has no attribute {!r}".format(name))


__all__ = ["get_args", "run_ppo"]

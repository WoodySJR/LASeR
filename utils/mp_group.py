"""
Multiprocessing worker group for parallel PPO controller evaluations.
"""

import multiprocessing
import time
import traceback


def job_wrapper(func, args, data_container, ok_flag):
    try:
        out_value = func(*args)
        if out_value is not None:
            data_container.value = float(out_value)
            ok_flag.value = 1
    except Exception:
        print("ERROR in worker process:\n")
        traceback.print_exc()
        print()


class Group(object):
    """Bounded-concurrency multiprocessing job runner."""

    def __init__(self) -> None:
        self.jobs = []
        self.return_data = []
        self.ok_flags = []
        self.callback = []

    def add_job(self, func, args, callback) -> None:
        val = multiprocessing.Value("d", float("-inf"))
        ok = multiprocessing.Value("i", 0)
        proc = multiprocessing.Process(
            target=job_wrapper, args=(func, args, val, ok)
        )
        self.return_data.append(val)
        self.ok_flags.append(ok)
        self.jobs.append(proc)
        self.callback.append(callback)

    def run_jobs(self, num_proc: int) -> None:
        if not self.jobs:
            return
        num_proc = max(1, int(num_proc))
        next_job = 0
        num_jobs_open = 0
        jobs_finished = 0
        jobs_open = set()

        while jobs_finished != len(self.jobs):
            jobs_closed = []
            for job_index in jobs_open:
                if not self.jobs[job_index].is_alive():
                    self.jobs[job_index].join()
                    num_jobs_open -= 1
                    jobs_finished += 1
                    jobs_closed.append(job_index)

            for job_index in jobs_closed:
                jobs_open.remove(job_index)

            while num_jobs_open < num_proc and next_job != len(self.jobs):
                self.jobs[next_job].start()
                jobs_open.add(next_job)
                next_job += 1
                num_jobs_open += 1

            if jobs_finished != len(self.jobs):
                time.sleep(0.1)

        failed = [i for i, flag in enumerate(self.ok_flags) if flag.value == 0]
        if failed:
            print(
                "Warning: {}/{} evaluation worker(s) failed (indices: {}).".format(
                    len(failed), len(self.jobs), failed
                )
            )

        for i in range(len(self.jobs)):
            self.callback[i](self.return_data[i].value)

# This files is part of the pyTTN package.
# (C) Copyright 2026 NPL Management Limited
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License

from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from .simulation import Simulation


def _run_sample(sample_fn: Callable[[int], Simulation], index: int) -> Dict[str, np.ndarray]:
    """Build and run one sample's :class:`Simulation`, returning only its results."""
    sim = sample_fn(index)
    sim.run()
    return sim.results.as_dict()


class Ensemble:
    """Runs many simulations in parallel.

    :param sample_fn: Function for building simulation objects
    :type sample_fn: Callable[[int], Simulation]
    :param n_samples: The number of samples to run
    :type n_samples: int
    :param n_workers: The number of worker processes to run samples (Default: 1)
    :type n_workers: int, optional
    :param aggregate: If given, applied to the list of per-sample results 
    :type aggregate: Callable[[list[dict[str, np.ndarray]]], Any], optional
    """

    def __init__(self, sample_fn: Callable[[int], Simulation], n_samples: int, n_workers: int = 1, aggregate: Optional[Callable[[List[Dict[str, np.ndarray]]], Any]] = None):
        self.sample_fn = sample_fn
        self.n_samples = n_samples
        self.n_workers = n_workers
        self.aggregate = aggregate

    def run(self) -> Any:
        """Run every sample, returning either the raw list of results, or the aggregated result if requested.

        :return: The per-sample results, or their aggregate
        :rtype: list[dict[str, np.ndarray]] or Any
        """
        if self.n_workers <= 1:
            results = [_run_sample(self.sample_fn, i) for i in range(self.n_samples)]
        else:
            with ProcessPoolExecutor(max_workers=self.n_workers) as executor:
                results = list(executor.map(_run_sample, repeat(self.sample_fn), range(self.n_samples)))

        if self.aggregate is not None:
            return self.aggregate(results)
        return results

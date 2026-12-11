#!/usr/bin/env python3
"""net_extend_nostdp.py on net_resume (2026-10-27: the STDP arrays, switch and weight series are part
of the final state, so a continued run continues the plasticity and the series). The 2026-10-26 docstring follows.

Final states and their continuation, for the IU package iu_hpc_vc2010net_60s_20Hz_2026_10_26 (added 2026-10-26, at
the request that a run save all its state variables at its end, so that it can be continued to a longer time without
running its first part again).

  TIRun   net_resume_nostdp.TIRun (unchanged) with one more method, extend_from. The driver saves each task's
          run once more when it ends: the checkpoint of phase 'done' (every device array of the batch other than its
          static model arrays, i.e. all state variables of every simulation, the event queues, the spikes still to
          be delivered and, with noise, the generator states; see net_resume_nostdp) and the spike segments of
          the whole TI. extend_from loads that final state into a run that is the same except for a longer TI and
          continues it from the old run's last step to its own end. Where a run is split does not change its spikes
          (launch-size independence, gate G1; the checkpoint tests of 2026-10-26), so the continued run gives the
          spikes of a run of the longer TI from the start.
"""
import json

import numpy as np

import net_resume as RS
import net_run as NR


class TIRun(RS.TIRun):
    """net_resume.TIRun with extend_from (module docstring)."""

    def extend_from(self, path):
        """Loads the final state at path (a checkpoint of phase 'done', its spike segments next to it) of a run with
        this run's parameters and a shorter TI; this run then continues from there to its own TI. Returns the old
        run's info (its GPU seconds and jobs)."""
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z['meta']))
        old = dict(meta['par'])
        ti_old = old.pop('ti_s')
        if meta['phase'] != 'done' or old != {k: v for k, v in self.par.items() if k != 'ti_s'}:
            raise ValueError('%s is not the final state of this run with a shorter TI' % path)
        n_old = NR.steps(ti_old, self.par['dt'])
        if n_old >= self.n_ti:
            raise ValueError('%s holds %g s of TI; this run has %g s' % (path, ti_old, self.par['ti_s']))
        ti_new = self.par['ti_s']
        self.par['ti_s'] = ti_old                        # restore compares the parameters with the checkpoint's
        try:
            info = self.restore(path)
        finally:
            self.par['ti_s'] = ti_new
        self.phase, self.left = 'ti', self.n_ti - n_old
        return info

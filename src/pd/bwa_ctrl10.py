"""bwa_ctrl10.py -- X3L: X3 (bwa_ctrl9, not modified) with every probe decision recorded; behaviour identical to X3.

Why (12-05, after 972794 / 973004): in (a) X3 made 0 accepts and ~24 rejects at r1-r13 in both runs while fixed Y1 meets
0.965-1.000 there vs the origin's 0.965-0.977, so @99% loses 10.5-11.0 vs Y1's 15.0. Which branch rejects (UCB <= 0, the flip rule,
the probe-length cap pmax_tech, the rho >= 1 branch, empty population) and on which side (TTFT' or TPOT') is not in the log.
Each finished probe appends one record to self.dlog; the hook pops them into the window log (field xd).
"""
from bwa_ctrl7 import flip_dT
from bwa_ctrl9 import X3


class X3L(X3):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.dlog = []

    def _decide(self, pop, Sv, Sl):
        self.last = None
        r = super()._decide(pop, Sv, Sl)
        if r is None:
            return None
        p = self.probe; n = len(p["pairs"]); L = self.last
        rec = dict(r=r, d=p["d"], i=self.i, n=n, pos=p["pos"], npop=len(self._pop_last or []))
        if L is None:   # empty population or the rho >= 1 branch (X2 returns before setting self.last)
            rho = sum(self.rho) / len(self.rho) if self.rho else 0.0
            rec["why"] = "rho>=1" if (rho >= 1 and self._pop_last) else "nopop"; rec["rho"] = round(rho, 3)
        else:
            rec.update({k: (round(v, 5) if isinstance(v, float) else v) for k, v in L.items()})
            if r == "accept":
                rec["why"] = "lcb>0"
            elif L["ucb"] <= 0:
                rec["why"] = "ucb<=0"
            else:
                fv, fl = flip_dT(self._pop_last, Sv, Sl, L["Tv"], L["Tl"])
                rec["fv"] = round(fv, 5); rec["fl"] = round(fl, 5)
                rec["why"] = "flip" if (L["k"] * L["sv"] < fv and L["k"] * L["sl"] < fl) else "pmax"
        self.dlog.append(rec)
        return r

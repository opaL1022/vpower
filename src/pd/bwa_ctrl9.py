"""bwa_ctrl9.py -- X3: X2 (bwa_ctrl8, not modified) with the decode side measured on its outcome (12-05, after 972546).

972546 (c): X2 drifted to Y4 / Y2 at r4-r5 and lost 4.8% v1 @90% to pd_prio_go, nearly all on TPOT. The decode input of the
counterfactual was busy-time T_v, whose paired change under yielding understates the per-token gap (r4.5: T_v pmoe/Y4 +16%,
decode gap +22%; Y2 T_v +20%, gap +33%). X3 feeds the decode side with the decode gap itself -- the mean interval between
decode steps in the window (raw[0] = gap / TPOT SLO in the hook log): TPOT' = TPOT x mean(gap') / mean(gap). TPOT is the mean of
a request's gaps, so this is the outcome measured directly, not a model.
The probe pairs hold the gap (not 1/gap: per-window 1/gap has heavy tails -- x3 debug on 972546 (c) r4.5 accepted Y4 on
outliers); the ratio of mean gaps is turned into the equivalent T change, its SE by the delta method on the paired gap differences.
Decode guard (X2) tests the same gap signal; thresholds unchanged (z(eps), noise-derived).
"""
import math

from bwa_ctrl7 import flip_dT
from bwa_ctrl8 import X2, dpass_q


class X3(X2):
    def observe(self, tv, tl, pop, Sv, Sl, rho=None, head=None, gap=None):
        g = gap if (gap is not None and gap > 0 and tv is not None) else None
        super().observe(g, tl if g is not None else None, pop, Sv, Sl, rho=rho, head=head, gap=gap)

    def _decide(self, pop, Sv, Sl):
        p = self.probe; pr = p["pairs"]; n = len(pr)
        if n < 2:
            return None
        ga = sum(a for a, _, _, _ in pr) / n; gc = sum(c for _, _, c, _ in pr) / n
        dgs = [c - a for a, _, c, _ in pr]; dg = gc - ga
        sg = math.sqrt(sum((x - dg) ** 2 for x in dgs) / (n - 1) / n)
        Tv = 1.0 / ga; dv = 1.0 / gc - 1.0 / ga; sv = sg / (ga * gc)   # T_v := 1 / mean gap (delta method for the SE)
        Tl = sum(b for _, b, _, _ in pr) / n
        dls = [d - b for _, b, _, d in pr]; dl = sum(dls) / n
        sl = math.sqrt(sum((x - dl) ** 2 for x in dls) / (n - 1) / n)
        P = pop[-self.pop_cap:]; self._pop_last = P
        if not P:
            return "reject"
        rho = sum(self.rho) / len(self.rho) if self.rho else 0.0
        k = self._tq(n - 1)
        if rho >= 1:
            if dl - k * sl < 0:
                return "reject" if (dl + k * sl) <= 0 or n * 2 * self.block >= self.pmax_tech else None
            return "accept"
        s_l = Sl / self.K_V1
        lcb = dpass_q(P, Sv, Sl, s_l, Tv, Tl, rho, dv - k * sv, dl - k * sl)
        ucb = dpass_q(P, Sv, Sl, s_l, Tv, Tl, rho, dv + k * sv, dl + k * sl)
        self.last = dict(Tv=Tv, Tl=Tl, rho=rho, k=k, n=n, dv=dv, dl=dl, sv=sv, sl=sl, lcb=lcb, ucb=ucb, npop=len(P), ga=ga, gc=gc)
        if lcb > 0:
            return "accept"
        if ucb <= 0:
            return "reject"
        fv, fl = flip_dT(P, Sv, Sl, Tv, Tl)
        if (k * sv < fv and k * sl < fl) or n * 2 * self.block >= self.pmax_tech:
            return "reject"
        return None

"""scen_defs.py -- scenario definitions for SCENARIOS.md (shared by scen_all.py and scenarios_table.py).
Each scenario: key -> dict(label, ref=<solo json dir>, arms={arm label: (file stem, [dirs], job ids)}).
Dirs are relative to results/a0/."""
M, ME, P, PE = "mixed4096_p256_v3", "mixed4096_p256_v3_kQ3", "pdpriogo_p256_v3_kE", "pdpriogo_p256_v3_kE_kQ3"
L = dict(m="mixed4096", me="mixed4096+EAGLE3", p="pd_prio_go", pe="pd_prio_go+EAGLE3_sync")

def four(tag, jobs, ref=None, pe_label=L["pe"]):
    """tag: dir prefix like a0q2a1_855448 ; g0..g3 = m, me, p, pe"""
    return {L["m"]: (M, [f"{tag}_g0"], jobs), L["me"]: (ME, [f"{tag}_g1"], jobs),
            L["p"]: (P, [f"{tag}_g2"], jobs), pe_label: (PE, [f"{tag}_g3"], jobs)}

SCEN = {
    "a_poisson_hgpn075": dict(label="(a) Poisson, hgpn075", ref="a0q2a1_855448_g0", arms=four("a0q2a1_855448", "855448")),
    "b_poisson_hgpn075": dict(label="(b) Poisson, hgpn075", ref="a0q2b1_855448_g0", arms=four("a0q2b1_855448", "855448")),
    "c_poisson_hgpn075": dict(label="(c) Poisson, hgpn075", ref="a0q2c1_855449_g0", arms=four("a0q2c1_855449", "855449")),
    "a_poisson_hgpn008": dict(label="(a) Poisson, hgpn008 (replicate, 3 arms)", ref="a0v2a1_853997_g0", arms={
        L["m"]: (M, ["a0v2a1_853997_g0"], "853997"), L["me"]: (ME, ["a0v2ea1_854010_g0"], "854010"),
        L["p"]: (P, ["a0v2a1_853997_g2", "a0v3a1_854092_g2"], "853997+854092")}),
    "b_poisson_hgpn008": dict(label="(b) Poisson, hgpn008 (replicate, 3 arms)", ref="a0v2b1_853997_g0", arms={
        L["m"]: (M, ["a0v2b1_853997_g0", "a0v3b1_854092_g1"], "853997+854092"), L["me"]: (ME, ["a0v2eb1_854010_g0"], "854010"),
        L["p"]: (P, ["a0v2b1_853997_g2", "a0v3b1_854092_g2"], "853997+854092")}),
    "c_poisson_hgpn008": dict(label="(c) Poisson, hgpn008 (replicate, 3 arms)", ref="a0v2c1_853998_g0", arms={
        L["m"]: (M, ["a0v2c1_853998_g0"], "853998"), L["me"]: (ME, ["a0v2ec1_854010_g1"], "854010"),
        L["p"]: (P, ["a0v2c1_853998_g2"], "853998")}),
    "d_poisson": dict(label="(d) Poisson, hgpn027", ref="a0tdm1_856513_g0", arms=four("a0tdm1_856513", "856513")),
    "a_gamma": dict(label="(a) gamma CV4, hgpn072", ref="a0tgaa1_856572_g0", arms={
        L["m"]: (M, ["a0tgaa1_856572_g0", "a0tgaa1_856572_g1"], "856572"), L["me"]: (ME, ["a0tgaa1_856572_g2", "a0tgaa1_856572_g3"], "856572"),
        L["p"]: (P, ["a0tgaa1_856576_g0", "a0tgaa1_856576_g1"], "856576"), L["pe"]: (PE, ["a0tgaa1_856576_g2", "a0tgaa1_856576_g3"], "856576")}),
    "d_gamma": dict(label="(d) gamma CV4, hgpn072", ref="a0tgmm1_856654_g0", arms={
        L["m"]: (M, ["a0tgmm1_856654_g0", "a0tgmm1_856654_g1"], "856654"), L["me"]: (ME, ["a0tgmm1_856654_g2", "a0tgmm1_856654_g3"], "856654"),
        L["p"]: (P, ["a0tgmm1_856752_g0", "a0tgmm1_856752_g1"], "856752"), L["pe"]: (PE, ["a0tgmm1_856752_g2", "a0tgmm1_856752_g3"], "856752")}),
}
# per-cell notes that override the winner column: (scenario key, row-name prefix) -> text
NOTES = {
    ("d_poisson", "joint"): "判不出：colocate 沒量 <6 req/s",
}

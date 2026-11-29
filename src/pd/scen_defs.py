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
    ("d_poisson", "joint"): "判不出：colocate 沒量 <6 req/s（已由 round C (d) 補上，見該節：pd_prio_go 勝）",
}

# ---- round C (2026-11-25 night): same-job scenario jobs; job ids looked up from results/a0q/submitted_pack.txt
import re as _re
def _job(pack):
    j = None
    for l in open("/home/<user>/Documents/vpower/results/a0q/submitted_pack.txt"):
        m = _re.match(r"\S+ (\d+) pack=" + _re.escape(pack) + r" ", l)
        if m: j = m.group(1)
    return j
H, HE = "pdpriogo_p256_v3_kE_kH", "pdpriogo_p256_v3_kE_kQ3_kH_kK"
LC = dict(m="mixed4096", me="mixed4096+EAGLE3", p="pd_prio_go", pe="pd_prio_go+EAGLE3")
def four_c(tag, j):
    return {LC["m"]: (M, [f"{tag}_{j}_g0"], j), LC["me"]: (ME, [f"{tag}_{j}_g1"], j),
            LC["p"]: (H, [f"{tag}_{j}_g2"], j), LC["pe"]: (HE, [f"{tag}_{j}_g3"], j)}
SCEN_C = {}
for wl, tag, pack, node_lab in (("a", "c1a1", "pack_c1a.lst", "(a)"), ("b", "c1b1", "pack_c1b.lst", "(b)"),
                                ("c", "c1c1", "pack_c1c.lst", "(c)"), ("d", "c1m1", "pack_c1d.lst", "(d)")):
    j = _job(pack)
    if j:
        SCEN_C[f"C_{wl}_poisson"] = dict(label=f"{node_lab} Poisson, round C (job {j}, low+v1 grid)", ref=f"{tag}_{j}_g0", arms=four_c(tag, j))
j = _job("pack_ga.lst")
if j:
    SCEN_C["C_a_gamma"] = dict(label=f"(a) gamma CV4, round C (job {j})", ref=f"c6ga1_{j}_g0", arms=four_c("c6ga1", j))
j1, j2 = _job("pack_gd1.lst"), _job("pack_gd2.lst")
if j1 and j2:
    SCEN_C["C_d_gamma"] = dict(label=f"(d) gamma CV4, round C (jobs {j1}+{j2}, same node)", ref=f"c4gm1_{j1}_g0", arms={
        LC["m"]: (M, [f"c4gm1_{j1}_g0", f"c4gm1_{j1}_g1"], j1), LC["me"]: (ME, [f"c4gm1_{j1}_g2", f"c4gm1_{j1}_g3"], j1),
        LC["p"]: (H, [f"c4gm1_{j2}_g0", f"c4gm1_{j2}_g1"], j2), LC["pe"]: (HE, [f"c4gm1_{j2}_g2", f"c4gm1_{j2}_g3"], j2)})
# MuxWise: scored against its own same-job mixed4096 control (separate scenario, merged into the main table as a column)
MW = "muxwise_p256_v3"
for wl, tag, xtag, pack, gi in (("a", "c1a1", "c1xa1", "pack_mux1.lst", 0), ("b", "c1b1", "c1xb1", "pack_mux1.lst", 2),
                                ("c", "c1c1", "c1xc1", "pack_mux2.lst", 0), ("d", "c1m1", "c1xm1", "pack_mux2.lst", 2)):
    j = _job(pack)
    if j:
        SCEN_C[f"C_{wl}_poisson_mux"] = dict(label=f"MuxWise {wl} (job {j})", ref=f"{xtag}_{j}_g{gi+1}", arms={
            "mixed4096 (control)": (M, [f"{xtag}_{j}_g{gi+1}"], j), "muxwise_pub": (MW, [f"{tag}_{j}_g{gi}"], j)})
j = _job("pack_gamux.lst")
if j:
    SCEN_C["C_a_gamma_mux"] = dict(label=f"MuxWise gamma (a) (job {j})", ref=f"c6gxa1_{j}_g1", arms={
        "mixed4096 (control)": (M, [f"c6gxa1_{j}_g1"], j), "muxwise_pub": (MW, [f"c6ga1_{j}_g0"], j)})
CK, CKN, HN = "chunk4096_p256_v3", "chunk4096_p256_v3_kN8", "pdpriogo_p256_v3_kE_kN8_kH"
for wl, pack in (("a", "pack_n1.lst"), ("b", "pack_n1.lst"), ("c", "pack_n2.lst")):
    j = _job(pack)
    if j:
        t = f"c2{wl}1"
        SCEN_C[f"C2_{wl}_ngram"] = dict(label=f"({wl}) Poisson ngram fair rerun (job {j})", ref=f"{t}_{j}_g0", ref_stem=CK, arms={
            "chunk4096": (CK, [f"{t}_{j}_g0"], j), "chunk4096+ngram": (CKN, [f"{t}_{j}_g1"], j),
            "pd_prio_go": (H, [f"{t}_{j}_g2"], j), "pd_prio_go+ngram": (HN, [f"{t}_{j}_g3"], j)})
j, jr = _job("pack_gamux.lst"), _job("pack_c1c.lst")
if j and jr:   # C3: (c) overlap A/B; thresholds from the (c) mixed4096 solo of round C job jr (other node)
    SCEN_C["C3_c_overlap"] = dict(label=f"(c) Poisson overlap A/B (job {j}; thresholds from mixed4096 solo of job {jr})", ref=f"c1c1_{jr}_g0", arms={
        "pd_prio_g": ("pdpriog_p256_v3_kE", [f"c3c1_{j}_g2"], j), "pd_prio_go": (H, [f"c3c1_{j}_g3"], j)})
for wl, wtag, p1, p2, pn in (("a", "a1", "pack_ea1.lst", "pack_ea2.lst", "pack_ean.lst"), ("c", "c1", "pack_ec1.lst", "pack_ec2.lst", "pack_ecn.lst")):
    j1, j2, jn = _job(p1), _job(p2), _job(pn)
    if j1 and j2 and jn:   # E: native SGLang PD on one GPU vs our arms; three jobs pinned to one node (native arms rerun in jn)
        t1, tn = f"e1{wtag}", f"e2{wtag}"
        SCEN_C[f"E_{wl}_native"] = dict(label=f"({wl}) Poisson, native SGLang PD on one GPU (jobs {j1}+{j2}+{jn}, same node)", ref=f"{t1}_{j1}_g0", arms={
            "mixed4096": (M, [f"{t1}_{j1}_g0"], j1), "pd_prio_go": (H, [f"{t1}_{j1}_g1"], j1),
            "mixed4096+EAGLE3": (ME, [f"{t1}_{j2}_g0"], j2), "pd_prio_go+EAGLE3": (HE, [f"{t1}_{j2}_g1"], j2),
            "native_pd_timeslice": ("npd_p256_v3", [f"{tn}_{jn}_g0"], jn), "native_pd_mps50": ("npdmps50_p256_v3", [f"{tn}_{jn}_g1"], jn),
            "native_pd_timeslice+EAGLE3": ("npd_p256_v3_kQ3", [f"{tn}_{jn}_g2"], jn), "native_pd_mps50+EAGLE3": ("npdmps50_p256_v3_kQ3", [f"{tn}_{jn}_g3"], jn)})
# ---- round D (2026-11-26): deferred free replaces fence2 (pd_prio_go: _kL; pd_prio_go+EAGLE3: _kL_kJ, no per-step sync)
HL, HLE = "pdpriogo_p256_v3_kE_kL", "pdpriogo_p256_v3_kE_kQ3_kL_kJ"
for wl, tag, pack in (("a", "h1a1", "pack_ha.lst"), ("b", "h1b1", "pack_hb.lst"), ("c", "h1c1", "pack_hc.lst"), ("d", "h1m1", "pack_hd.lst")):
    j = _job(pack)
    if j:
        SCEN_C[f"D_{wl}_poisson"] = dict(label=f"({wl}) Poisson, round D: deferred free (job {j}, low+v1 grid)", ref=f"{tag}_{j}_g0", arms={
            LC["m"]: (M, [f"{tag}_{j}_g0"], j), LC["me"]: (ME, [f"{tag}_{j}_g1"], j),
            LC["p"]: (HL, [f"{tag}_{j}_g2"], j), LC["pe"]: (HLE, [f"{tag}_{j}_g3"], j)})
j = _job("pack_jc.lst")
if j:   # (c) joint re-check: one job, same node
    SCEN_C["J_c_joint"] = dict(label=f"(c) Poisson, joint re-check (job {j}, low grid)", ref=f"j1c1_{j}_g0", arms={
        "mixed4096": (M, [f"j1c1_{j}_g0"], j), "native_pd_mps50": ("npdmps50_p256_v3", [f"j1c1_{j}_g1"], j),
        "pd_prio_go": (HL, [f"j1c1_{j}_g2"], j), "pd_spread40_go": ("pdspread40go_p256_auto_kE_kL", [f"j1c1_{j}_g3"], j)})
j = _job("pack_ckd.lst")
if j:   # experiment B: chunked PD prefill (+ short-first) on (d)
    SCEN_C["B_d_chunk"] = dict(label=f"(d) Poisson, PD prefill chunking (job {j}, low+v1 grid)", ref=f"ckdm1_{j}_g0", arms={
        "mixed4096": (M, [f"ckdm1_{j}_g0"], j), "pd_prio_go": (HL, [f"ckdm1_{j}_g1"], j),
        "pd_prio_go+chunk4096": ("pdpriogo_p256_v3_kE_kL_kV4096", [f"ckdm1_{j}_g2"], j),
        "pd_prio_go+chunk4096+SJF": ("pdpriogo_p256_v3_kE_kL_kV4096_kO", [f"ckdm1_{j}_g3"], j)})
# ---- FINAL round (2026-11-27): PD default = pyhook40 (T = 5 s) + deferred free + fence4 + pipelined middle chunks
HF, HFE = "pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX3_kC", "pdpriogo_p256_v3_kE_kQ3_kL_kI_kV4096_kO_kX3_kC"
for wl, tag, pack in (("a", "fpa1", "pack_fpa.lst"), ("b", "fpb1", "pack_fpb.lst"), ("c", "fpc1", "pack_fpc.lst"), ("d", "fpm1", "pack_fpd.lst")):
    j = _job(pack)
    if j:
        SCEN_C[f"F_{wl}_poisson"] = dict(label=f"({wl}) Poisson, FINAL (job {j}, low+v1 grid)", ref=f"{tag}_{j}_g0", arms={
            LC["m"]: (M, [f"{tag}_{j}_g0"], j), LC["me"]: (ME, [f"{tag}_{j}_g1"], j),
            LC["p"]: (HF, [f"{tag}_{j}_g2"], j), LC["pe"]: (HFE, [f"{tag}_{j}_g3"], j)})
HG, HGE = "pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC", "pdpriogo_p256_v3_kE_kQ3_kL_kI_kV4096_kO_kX4_kC"
for wl, tag, pack in (("a", "fqa1", "pack_fqa.lst"), ("d", "fqm1", "pack_fqd.lst")):
    j = _job(pack)
    if j:
        _arms = {LC["m"]: (M, [f"{tag}_{j}_g0"], j), LC["me"]: (ME, [f"{tag}_{j}_g1"], j),
                 LC["p"]: (HG, [f"{tag}_{j}_g2"], j), LC["pe"]: (HGE, [f"{tag}_{j}_g3"], j)}
        # port collision between jobs 869840 (a) g1 and 869841 (d) g2 (both on one node, same random port 31383): the
        # (a) mixed4096+EAGLE3 server never bound, its bench traffic went to the (d) pd_prio_go server -> both invalid
        if wl == "a": _arms.pop(LC["me"])
        if wl == "d": _arms.pop(LC["p"])
        SCEN_C[f"F2_{wl}_poisson"] = dict(label=f"({wl}) Poisson, FINAL v2 (pyhook41; job {j}, low+v1 grid)", ref=f"{tag}_{j}_g0", arms=_arms)
# ---- FINAL v3 (2026-11-29): (a)(d) rerun of FINAL v2 with jsrv40 (port = f(job id, GPU slot), checked free before use)
# (d) first went out as 883017 (pack_frd.lst, jsrv40): g0 found its base port busy, stepped +5 onto g1's base, g1 hit
# Errno 98 and its benches went to g0's server -> cancelled after 6.5 min; rerun with jsrv41 (reserved ports) = pack_fsd.lst
for wl, tag, pack, js in (("a", "fra1", "pack_fra.lst", "jsrv40"), ("d", "fsm1", "pack_fsd.lst", "jsrv41")):
    j = _job(pack)
    if j:
        SCEN_C[f"F3_{wl}_poisson"] = dict(label=f"({wl}) Poisson, FINAL v3 (pyhook41, {js} ports; job {j}, low+v1 grid)", ref=f"{tag}_{j}_g0", arms={
            LC["m"]: (M, [f"{tag}_{j}_g0"], j), LC["me"]: (ME, [f"{tag}_{j}_g1"], j),
            LC["p"]: (HG, [f"{tag}_{j}_g2"], j), LC["pe"]: (HGE, [f"{tag}_{j}_g3"], j)})
# ---- FINAL v3 side sections (2026-11-30): gamma / ngram / overlap / native PD rerun with the final PD (pyhook41, jsrv41)
for wl, tag, pack in (("a", "fua1", "pack_fua.lst"), ("d", "ftm1", "pack_ftd.lst")):
    j = _job(pack)
    if j:
        SCEN_C[f"F3_{wl}_gamma"] = dict(label=f"({wl}) gamma CV4, FINAL v3 (pyhook41; job {j})", ref=f"{tag}_{j}_g0", arms={
            LC["m"]: (M, [f"{tag}_{j}_g0"], j), LC["me"]: (ME, [f"{tag}_{j}_g1"], j),
            LC["p"]: (HG, [f"{tag}_{j}_g2"], j), LC["pe"]: (HGE, [f"{tag}_{j}_g3"], j)})
HGN = "pdpriogo_p256_v3_kE_kN8_kL_kI_kV4096_kO_kX4_kC"
for wl, pack in (("a", "pack_fwab.lst"), ("b", "pack_fwab.lst"), ("c", "pack_fwc.lst")):
    j = _job(pack)
    if j:
        t = f"fw{wl}1"
        SCEN_C[f"F3_{wl}_ngram"] = dict(label=f"({wl}) Poisson ngram, FINAL v3 (pyhook41; job {j})", ref=f"{t}_{j}_g0", ref_stem=CK, arms={
            "chunk4096": (CK, [f"{t}_{j}_g0"], j), "chunk4096+ngram": (CKN, [f"{t}_{j}_g1"], j),
            "pd_prio_go": (HG, [f"{t}_{j}_g2"], j), "pd_prio_go+ngram": (HGN, [f"{t}_{j}_g3"], j)})
j = _job("pack_fyc.lst")
if j:   # (c) overlap A/B with a same-job mixed4096 control (thresholds from that control's solo)
    SCEN_C["F3_c_overlap"] = dict(label=f"(c) Poisson overlap A/B, FINAL v3 (pyhook41; job {j})", ref=f"fyc1_{j}_g2", arms={
        "mixed4096": (M, [f"fyc1_{j}_g2"], j), "pd_prio_g": ("pdpriog_p256_v3_kE", [f"fyc1_{j}_g0"], j),
        "pd_prio_go": ("pdpriogo_p256_v3_kE_kL_kI", [f"fyc1_{j}_g1"], j)})
for wl, pack in (("a", "pack_fza.lst"), ("c", "pack_fzc.lst")):
    j = _job(pack)
    if j:
        t = f"fz{wl}1"
        SCEN_C[f"F3_{wl}_native"] = dict(label=f"({wl}) Poisson, native SGLang PD on one GPU, FINAL v3 (pyhook41; job {j})", ref=f"{t}_{j}_g0", arms={
            "mixed4096": (M, [f"{t}_{j}_g0"], j), "pd_prio_go": (HG, [f"{t}_{j}_g1"], j),
            "native_pd_mps50": ("npdmps50_p256_v3", [f"{t}_{j}_g2"], j), "native_pd_timeslice": ("npd_p256_v3", [f"{t}_{j}_g3"], j)})
        j2 = _job("pack_fz2c.lst") if wl == "c" else None
        if j2:   # 885394 hit the time limit before MPS50's 2.25/3 req/s points; filled by a 1-GPU job on another node
            SCEN_C["F3_c_native"]["arms"]["native_pd_mps50"] = ("npdmps50_p256_v3", [f"{t}_{j}_g2", f"fz2c1_{j2}_g0"], f"{j}+{j2}")
SUPERSEDED = {f"C_{w}_poisson": f"> [!superseded] pd_prio_go 與 pd_prio_go+EAGLE3 兩欄被 round D (延後釋放，{w} 見上) 取代：這裡是 fence2 版（prefill 多等一個 decode 步）。mixed4096／mixed4096+EAGLE3／MuxWise 欄仍有效。"
              for w in "abcd"}
for _w in "abcd":
    SUPERSEDED[f"D_{_w}_poisson"] = f"> [!superseded] 本節 pd_prio_go 與 pd_prio_go+EAGLE3 兩欄被 FINAL ({_w}) 取代（PD 預設改為 pyhook40）；mixed4096／mixed4096+EAGLE3 欄仍有效。"
for _w, _bad in (("a", "mixed4096+EAGLE3"), ("d", "pd_prio_go")):
    if f"F2_{_w}_poisson" in SCEN_C:
        SUPERSEDED[f"F2_{_w}_poisson"] = (f"> [!warning] 本節的 {_bad} 臂無效、已移除：兩個 job 落在同一節點，隨機選到同一個 port 31383，"
                                        "(a) 的 mixed4096+EAGLE3 server 沒綁上，它的 bench 流量打到 (d) 的 pd_prio_go server。其餘三臂有效。")
    if f"F2_{_w}_poisson" in SCEN_C:
        SUPERSEDED[f"F_{_w}_poisson"] = f"> [!superseded] 本節（除 FINAL v2 無效的那一臂外）被 FINAL v2 ({_w})（pyhook41）取代：pyhook40 在 ({_w}) 有兩個問題（只有短 prompt 也判成切 chunk 模式；中間 chunk 提早送出擋住短 prompt）。保留作稽核。"
for _w in "ad":
    if f"F3_{_w}_poisson" in SCEN_C:
        SUPERSEDED[f"F2_{_w}_poisson"] = SUPERSEDED.get(f"F2_{_w}_poisson", "") + f"\n\n> [!superseded] 本節被 FINAL v3 ({_w}) 取代（同組態、同節點四臂重跑，job ID＋GPU 序號決定且先檢查／保留的 port）。保留作稽核。"
for _k in ("C_a_gamma", "C_d_gamma", "C2_a_ngram", "C2_b_ngram", "C2_c_ngram", "C3_c_overlap", "E_a_native", "E_c_native"):
    SUPERSEDED[_k] = "> [!note] 本節的 pd_prio_go 系列臂是 fence2 版（round D 只重跑了 Poisson (a)～(d)），TTFT 偏高約一個 decode 步。"
for _old, _new in (("C_a_gamma", "F3_a_gamma"), ("C_d_gamma", "F3_d_gamma"), ("C2_a_ngram", "F3_a_ngram"), ("C2_b_ngram", "F3_b_ngram"),
                   ("C2_c_ngram", "F3_c_ngram"), ("C3_c_overlap", "F3_c_overlap"), ("E_a_native", "F3_a_native"), ("E_c_native", "F3_c_native")):
    if _new in SCEN_C:
        SUPERSEDED[_old] = f"> [!superseded] 本節被 {_new}（FINAL v3，最終 PD 版 pyhook41）取代；這裡的 PD 臂是 fence2 版。保留作稽核。"
SCEN.update(SCEN_C)

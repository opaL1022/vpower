from common import *


def place_code(h, snip, size=22, max_w=12.6, max_h=5.6):
    c, cap = code_block(snip, size, max_w, max_h)
    g = VGroup(c, cap).arrange(DOWN, aligned_edge=LEFT, buff=0.18)
    g.next_to(h, DOWN, buff=0.45).align_to(h, LEFT)
    return c, cap


def walk(scene, c, spans, hold):
    """Move one highlight through line spans; hold[i] seconds on each."""
    hl = line_hl(c, *spans[0])
    scene.play(FadeIn(hl), run_time=0.5)
    scene.wait(hold[0])
    for (i, j), t in zip(spans[1:], hold[1:]):
        scene.play(Transform(hl, line_hl(c, i, j)), run_time=0.5)
        scene.wait(t)
    return hl


class S00Title(Scene):
    def construct(self):
        t = T("vPower", 96, AMBER, BOLD)
        s = T("同一張 GPU 上的 prefill／decode 分離", 40)
        m = Text("Qwen3-30B-A3B FP8 · H200 · SGLang 0.5.19", font=MONO, font_size=26, color=GREY)
        g = VGroup(t, s, m).arrange(DOWN, buff=0.45)
        self.play(Write(t), run_time=1.2)
        self.play(FadeIn(s, shift=UP * 0.2), FadeIn(m, shift=UP * 0.2), run_time=1)
        self.wait(5)
        self.play(FadeOut(g), run_time=0.6)


def blk(w, color, h=0.55, label=None):
    r = Rectangle(width=w, height=h, fill_color=color, fill_opacity=0.9, stroke_width=0)
    if label:
        r = VGroup(r, Text(label, font=MONO, font_size=18, color="#14171d").move_to(r))
    return r


class S01Problem(Scene):
    def construct(self):
        h = header("", "問題：prefill 和 decode 綁在同一步")
        self.play(FadeIn(h), run_time=0.5)
        x0 = -3.6
        # --- mixed: one loop, each step = prefill chunk + decode
        lab1 = T("SGLang 原版", 26, GREY).move_to([-6.0, 1.6, 0]).align_to([-6.9, 0, 0], LEFT)
        seq = ["d", "d", "d", "m", "m", "m", "d", "d", "d"]
        blocks, ticks, x = VGroup(), VGroup(), x0
        for k in seq:
            if k == "d":
                b = blk(0.42, BLUE).move_to([x + 0.21, 1.0, 0]); x += 0.42
            else:
                p = blk(1.25, ORANGE, label="prefill").move_to([x + 0.625, 1.0, 0])
                d = blk(0.42, BLUE).move_to([x + 1.25 + 0.21, 1.0, 0])
                b = VGroup(p, d); x += 1.67
            blocks.add(b)
            ticks.add(Line([x, 0.62, 0], [x, 0.42, 0], color=AMBER, stroke_width=4))
            x += 0.06
        leg = VGroup(blk(0.4, BLUE, 0.3), T("decode", 22, GREY), blk(0.4, ORANGE, 0.3), T("prefill 切塊", 22, GREY),
                     Line(ORIGIN, DOWN * 0.25, color=AMBER, stroke_width=4), T("吐出一個 token", 22, GREY)
                     ).arrange(RIGHT, buff=0.18).to_edge(RIGHT, buff=0.6).set_y(2.55)
        self.play(FadeIn(lab1), FadeIn(leg), run_time=0.5)
        self.play(LaggedStart(*[AnimationGroup(FadeIn(b), FadeIn(t)) for b, t in zip(blocks, ticks)], lag_ratio=0.6), run_time=6)
        br = BraceBetweenPoints(ticks[3].get_bottom(), ticks[2].get_bottom(), direction=DOWN, color=RED)
        brt = T("token 間隔變長", 24, RED).next_to(br, DOWN, buff=0.1)
        self.play(GrowFromCenter(br), FadeIn(brt), run_time=0.8)
        self.wait(3)
        # --- ours: two threads, two streams, same GPU
        lab2 = T("我們", 26, AMBER).move_to([-6.0, -1.0, 0]).align_to([-6.9, 0, 0], LEFT)
        pl = T("prefill（低優先權）", 20, GREY).move_to([-6.0, -1.55, 0]).align_to([-6.9, 0, 0], LEFT)
        dl = T("decode（高優先權）", 20, GREY).move_to([-6.0, -2.35, 0]).align_to([-6.9, 0, 0], LEFT)
        lab2.shift(UP * 0.1)
        x = x0 + 0.42 * 3 + 0.18
        pf = blk(4.3, ORANGE, 0.45, "prefill").move_to([x + 2.15, -1.55, 0])
        dec, dt, xd = VGroup(), VGroup(), x0
        for i in range(14):
            w = 0.42 if not (x < xd + 0.2 < x + 4.3) else 0.5
            dec.add(blk(w, BLUE, 0.45).move_to([xd + w / 2, -2.35, 0])); xd += w
            dt.add(Line([xd, -2.65, 0], [xd, -2.85, 0], color=AMBER, stroke_width=4)); xd += 0.06
        self.play(FadeIn(lab2), FadeIn(pl), FadeIn(dl), run_time=0.5)
        self.play(GrowFromEdge(pf, LEFT), LaggedStart(*[AnimationGroup(FadeIn(b), FadeIn(t)) for b, t in zip(dec, dt)], lag_ratio=0.5), run_time=6)
        ok = T("間隔穩定", 24, GREEN).next_to(dec, RIGHT, buff=0.35)
        ok2 = T("同一張 GPU、不切 SM", 24, GREEN).next_to(pf, RIGHT, buff=0.35)
        self.play(FadeIn(ok), FadeIn(ok2), run_time=0.6)
        self.wait(5)
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.6)


class S02Loop(Scene):
    def construct(self):
        h = header("①", "拆開排程迴圈：prefill 交給另一個執行緒")
        c, cap = place_code(h, S.LOOP, 22)
        self.play(FadeIn(h), FadeIn(c), FadeIn(cap), run_time=0.8)
        walk(self, c, [(2, 8), (9, 12), (13, 16)], [6, 5, 6])
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.6)


class S03Prio(Scene):
    def construct(self):
        h = header("②", "decode 優先：兩條優先權不同的 stream")
        c, cap = place_code(h, S.PRIO)
        self.play(FadeIn(h), FadeIn(c), FadeIn(cap), run_time=0.8)
        walk(self, c, [(2, 2), (4, 5), (7, 8)], [3, 5, 5])
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.6)


class S04Fctx(Scene):
    def construct(self):
        h = header("③", "兩個執行緒共用一個全域變數")
        self.play(FadeIn(h), run_time=0.5)
        box = VGroup(RoundedRectangle(width=3.6, height=1.0, corner_radius=0.1, color=GREY),
                     Text("forward_context", font=MONO, font_size=24)).move_to([0, 0.2, 0])
        box[1].move_to(box[0])
        tp = T("prefill 執行緒", 26, ORANGE).move_to([-4, 1.6, 0])
        td = T("decode 執行緒", 26, BLUE).move_to([4, 1.6, 0])
        a1 = Arrow(tp.get_bottom(), box.get_left() + UP * 0.2, color=ORANGE)
        a2 = Arrow(td.get_bottom(), box.get_right() + UP * 0.2, color=BLUE)
        self.play(FadeIn(box), FadeIn(tp), FadeIn(td), run_time=0.6)
        self.play(GrowArrow(a1), run_time=0.6)
        self.play(GrowArrow(a2), run_time=0.6)
        x = Cross(box, stroke_color=RED, stroke_width=6)
        bad = T("prefill 跑到一半被 decode 蓋掉", 26, RED).next_to(box, DOWN, buff=0.4)
        self.play(Create(x), FadeIn(bad), run_time=0.8)
        self.wait(2.5)
        b1 = VGroup(RoundedRectangle(width=3.2, height=0.9, corner_radius=0.1, color=ORANGE),
                    Text("ctx (prefill)", font=MONO, font_size=22)).move_to([-3, -0.2, 0])
        b2 = VGroup(RoundedRectangle(width=3.2, height=0.9, corner_radius=0.1, color=BLUE),
                    Text("ctx (decode)", font=MONO, font_size=22)).move_to([3, -0.2, 0])
        b1[1].move_to(b1[0]); b2[1].move_to(b2[0])
        good = T("threading.local()：每個執行緒各一份", 26, GREEN).move_to([0, -1.6, 0])
        self.play(FadeOut(x), FadeOut(bad), FadeOut(a1), FadeOut(a2), ReplacementTransform(box, VGroup(b1, b2)), run_time=1)
        self.play(GrowArrow(Arrow(tp.get_bottom(), b1.get_top(), color=ORANGE)), GrowArrow(Arrow(td.get_bottom(), b2.get_top(), color=BLUE)), FadeIn(good), run_time=0.8)
        self.wait(2.5)
        self.play(*[FadeOut(m) for m in self.mobjects if m is not h], run_time=0.5)
        c, cap = place_code(h, S.FCTX, 21)
        self.play(FadeIn(c), FadeIn(cap), run_time=0.6)
        walk(self, c, [(1, 1), (3, 7), (14, 15)], [3, 4, 5])
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.6)


class S05Defer(Scene):
    def construct(self):
        h = header("④", "共用 KV cache：還在用的格子不能先還")
        self.play(FadeIn(h), run_time=0.5)
        yd, yp = 0.9, -0.6
        dl = T("decode stream", 22, BLUE).move_to([-5.6, yd, 0])
        pl = T("prefill", 22, ORANGE).move_to([-5.6, yp, 0])
        step = blk(4.0, BLUE, 0.5, "decode 這一步還在讀這些 KV").move_to([-0.6, yd, 0])
        self.play(FadeIn(dl), FadeIn(pl), FadeIn(step), run_time=0.6)
        ft = Line([-2.2, 1.6, 0], [-2.2, -1.3, 0], color=GREY, stroke_width=3)
        fl = T("request 結束，free()", 20, GREY).next_to(ft, UP, buff=0.05)
        self.play(Create(ft), FadeIn(fl), run_time=0.6)
        bad = blk(2.6, RED, 0.5, "立刻配給 prefill").move_to([-0.6, yp, 0])
        x = T("覆寫還在用的 KV", 22, RED).next_to(bad, DOWN, buff=0.15)
        self.play(FadeIn(bad), FadeIn(x), run_time=0.6)
        self.wait(2.5)
        ev = Dot([1.4, yd, 0], color=AMBER, radius=0.12)
        evl = T("記一個 GPU event", 20, AMBER).next_to(ev, UP, buff=0.35)
        good = blk(2.6, ORANGE, 0.5, "event 完成後才配").move_to([2.9, yp, 0])
        self.play(FadeOut(bad), FadeOut(x), run_time=0.4)
        self.play(FadeIn(ev), FadeIn(evl), run_time=0.6)
        self.play(FadeIn(good, shift=RIGHT * 0.3), Create(DashedLine(ev.get_center(), good.get_left() + UP * 0.25, color=AMBER)), run_time=0.8)
        nw = T("prefill 不用等 decode stream", 22, GREEN).move_to([1.5, -1.8, 0])
        self.play(FadeIn(nw), run_time=0.5)
        self.wait(2.5)
        self.play(*[FadeOut(m) for m in self.mobjects if m is not h], run_time=0.5)
        c, cap = place_code(h, S.DEFER, 20)
        self.play(FadeIn(c), FadeIn(cap), run_time=0.6)
        walk(self, c, [(0, 3), (5, 9), (12, 18)], [3, 3, 5])
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.6)


class S06Pgraph(Scene):
    def construct(self):
        h = header("⑤", "prefill 也錄成 CUDA graph")
        c, cap = place_code(h, S.PGRAPH, 21)
        self.play(FadeIn(h), FadeIn(c), FadeIn(cap), run_time=0.8)
        walk(self, c, [(0, 3), (6, 9), (11, 15)], [4, 4, 5])
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.6)


class S07Bwa(Scene):
    def construct(self):
        h = header("⑥", "BWA：看哪一邊超標，就把 GPU 讓給哪一邊")
        c, cap = code_block(S.BWA, 22, 7.2, 5.6)
        g = VGroup(c, cap).arrange(DOWN, aligned_edge=LEFT, buff=0.18).next_to(h, DOWN, buff=0.45).align_to(h, LEFT)
        self.play(FadeIn(h), FadeIn(c), FadeIn(cap), run_time=0.8)
        # right side: a block of finished requests, classified
        import random
        random.seed(3)
        kinds = ["ok"] * 24 + ["a"] * 14 + ["b"] * 1 + ["c"] * 1
        random.shuffle(kinds)
        col = {"ok": GREY, "a": ORANGE, "b": BLUE, "c": RED}
        dots = VGroup(*[Dot(radius=0.1, color=GREY) for _ in kinds]).arrange_in_grid(5, 8, buff=0.16)
        dots.move_to([3.3, 1.4, 0])
        self.play(FadeIn(dots), run_time=0.6)
        hl = line_hl(c, 2, 6)
        self.play(FadeIn(hl), *[d.animate.set_color(col[k]) for d, k in zip(dots, kinds)], run_time=1.5)
        legend = VGroup(*[VGroup(Dot(radius=0.09, color=col[k]), T(s, 20, GREY)).arrange(RIGHT, buff=0.12)
                          for k, s in [("a", "只有 TTFT 超標  a=14"), ("b", "只有 TPOT 超標  b=1"), ("c", "兩個都超標  c=1")]]
                        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).next_to(dots, DOWN, buff=0.3)
        demo = T("示意；實際每批 500 個請求", 18, GREY).next_to(dots, UP, buff=0.2)
        self.play(FadeIn(legend), FadeIn(demo), run_time=0.6)
        self.wait(3)
        test = MathTex(r"a-(b+c)=12\;>\;2\sqrt{16}=8", font_size=36, color=AMBER).next_to(legend, DOWN, buff=0.3)
        self.play(Transform(hl, line_hl(c, 7, 10)), Write(test), run_time=1)
        self.wait(2)
        # ladder
        rungs = VGroup(*[Rectangle(width=0.5, height=0.22, fill_opacity=0.25, fill_color=GREY, stroke_width=1, stroke_color=GREY) for _ in range(7)]
                       ).arrange(DOWN, buff=0.06).move_to([6.1, 0.6, 0])
        top = T("讓 prefill", 18, ORANGE).next_to(rungs, UP, buff=0.1)
        bot = T("保護 decode", 18, BLUE).next_to(rungs, DOWN, buff=0.1)
        mk = Triangle(color=AMBER, fill_opacity=1).scale(0.12).rotate(-PI / 2).next_to(rungs[3], LEFT, buff=0.08)
        self.play(FadeIn(rungs), FadeIn(top), FadeIn(bot), FadeIn(mk), run_time=0.6)
        self.play(mk.animate.next_to(rungs[2], LEFT, buff=0.08), rungs[2].animate.set_fill(AMBER, 0.6), run_time=0.8)
        self.wait(4)
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.6)


class S08Eagle(Scene):
    def construct(self):
        h = header("⑦", "開 EAGLE3 後，prefill 走的是另一個入口")
        c, cap = place_code(h, S.EAGLE, 21)
        self.play(FadeIn(h), FadeIn(c), FadeIn(cap), run_time=0.8)
        walk(self, c, [(4, 6), (7, 7)], [6, 5])
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.6)


class S09Kernel(Scene):
    def construct(self):
        h = header("⑧", "自寫 decode attention kernel（Triton）")
        c, cap = place_code(h, S.KERNEL, 19)
        self.play(FadeIn(h), FadeIn(c), FadeIn(cap), run_time=0.8)
        walk(self, c, [(3, 4), (5, 5), (7, 11)], [4, 3, 4])
        self.play(FadeOut(c), FadeOut(cap), *[FadeOut(m) for m in self.mobjects if isinstance(m, VGroup) and m is not h], run_time=0.5)
        ax_l = Line([-4, -2, 0], [4.5, -2, 0], color=GREY)
        unit = 6.5 / 217.1
        bars = VGroup()
        for i, (name, v, colr) in enumerate([("FA3", 217.1, GREY), ("我們的 kernel", 158.9, AMBER)]):
            y = 0.6 - i * 1.4
            nm = T(name, 26, colr).move_to([-5.2, y, 0])
            r = Rectangle(width=v * unit, height=0.7, fill_color=colr, fill_opacity=0.85, stroke_width=0)
            r.move_to([-4 + v * unit / 2, y, 0])
            val = Text(f"{v} µs", font=MONO, font_size=26, color=colr).next_to(r, RIGHT, buff=0.15)
            bars.add(VGroup(nm, r, val))
        note = T("40 個 SM、batch 128、context 1536（microbench）", 22, GREY).move_to([0, -1.6, 0])
        for b in bars:
            self.play(FadeIn(b[0]), GrowFromEdge(b[1], LEFT), FadeIn(b[2]), run_time=0.8)
        self.play(FadeIn(note), run_time=0.4)
        self.wait(4)
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.6)


class S11Results(Scene):
    def construct(self):
        h = header("", "正式實驗：goodput（req/s，90% 請求達標）")
        self.play(FadeIn(h), run_time=0.5)
        data = {"(a) 2048/256": (15.85, 20.15, 20.15), "(b) 512/512": (24.15, 28.84, 29.78),
                "(c) 8192/256": (3.15, 4.05, 3.82), "(d) 混合": (8.20, 8.17, 10.82)}
        names = [("SGLang 原版", GREY), ("原版＋EAGLE3", BLUE), ("我們 L4S", AMBER)]
        groups = VGroup()
        for gi, (wl, vals) in enumerate(data.items()):
            m = max(vals)
            g = VGroup()
            for k, (v, (nm, colr)) in enumerate(zip(vals, names)):
                hgt = 3.6 * v / m
                r = Rectangle(width=0.56, height=hgt, fill_color=colr, fill_opacity=0.9, stroke_width=0)
                r.move_to([-5.2 + gi * 3.4 + k * 0.82, -2.4 + hgt / 2, 0])
                t = Text(f"{v:.2f}", font=MONO, font_size=17, color=colr).next_to(r, UP, buff=0.08)
                g.add(VGroup(r, t))
            lab = T(wl, 22, GREY).next_to(g, DOWN, buff=0.15).set_y(-2.75)
            groups.add(VGroup(g, lab))
        leg = VGroup(*[VGroup(Square(0.25, fill_color=c_, fill_opacity=0.9, stroke_width=0), T(n, 22, GREY)).arrange(RIGHT, buff=0.12)
                       for n, c_ in names]).arrange(RIGHT, buff=0.5).next_to(h, DOWN, buff=0.3).align_to(h, LEFT)
        self.play(FadeIn(leg), run_time=0.4)
        for g in groups:
            self.play(*[GrowFromEdge(b[0], DOWN) for b in g[0]], *[FadeIn(b[1]) for b in g[0]], FadeIn(g[1]), run_time=0.9)
        note = T("每組柱子以該負載最高者為滿格", 18, GREY).to_corner(DR, buff=0.4)
        self.play(FadeIn(note), run_time=0.3)
        self.wait(11)
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.6)


class S12AI(Scene):
    def construct(self):
        h = header("", "AI 怎麼用")
        rows = [("我們", "定方向、做取捨、判讀結果"), ("Claude Code", "寫程式、投 Slurm job、計分、記帳"),
                ("規則先凍結", "計分規則和判準在看結果之前寫好"), ("錯了就改", "+17% 是測試點太稀造成的，已撤回")]
        g = VGroup(*[VGroup(T(a, 30, AMBER, BOLD), T(b, 30)).arrange(RIGHT, buff=0.6) for a, b in rows])
        for r in g:
            r[0].set_width(r[0].width)
        g.arrange(DOWN, aligned_edge=LEFT, buff=0.55).next_to(h, DOWN, buff=0.8).align_to(h, LEFT).shift(RIGHT * 0.4)
        for r in g:
            r[1].align_to(g, LEFT).shift(RIGHT * 3.6)
        self.play(FadeIn(h), run_time=0.4)
        for r in g:
            self.play(FadeIn(r, shift=RIGHT * 0.2), run_time=0.6)
            self.wait(4.5)
        self.wait(2)
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.6)


class S13End(Scene):
    def construct(self):
        u = Text("github.com/opaL1022/vpower", font=MONO, font_size=44, color=BLUE)
        s = Text("docs/final-results.md · results/final/ · run/", font=MONO, font_size=26, color=GREY)
        g = VGroup(u, s).arrange(DOWN, buff=0.4)
        self.play(FadeIn(g), run_time=0.8)
        self.wait(7)
        self.play(FadeOut(g), run_time=0.8)


class S10LiveRes(Scene):
    def construct(self):
        h = header("", "剛才實跑的結果（負載 d，9.5 req/s，bench_serving 輸出）")
        self.play(FadeIn(h), run_time=0.5)
        rows = [("TPOT 中位數", 19.47, 6.74, "ms"), ("ITL P99", 79.02, 35.61, "ms"), ("TTFT 中位數", 54.73, 83.20, "ms")]
        unit = 4.2 / 85
        allg = VGroup()
        for i, (nm, b0, us, u) in enumerate(rows):
            y = 1.75 - i * 1.55
            lab = T(nm, 28).move_to([-5.3, y, 0])
            g = VGroup(lab)
            for j, (v, colr, who) in enumerate([(b0, GREY, "原版"), (us, AMBER, "我們")]):
                yy = y + 0.3 - j * 0.6
                r = Rectangle(width=v * unit, height=0.45, fill_color=colr, fill_opacity=0.9, stroke_width=0)
                r.move_to([-3.4 + v * unit / 2, yy, 0])
                w = T(who, 20, colr).next_to(r, LEFT, buff=0.15).set_x(-3.75)
                val = Text(f"{v:g} {u}", font=MONO, font_size=24, color=colr).next_to(r, RIGHT, buff=0.15)
                g.add(VGroup(w, r, val))
            allg.add(g)
        for g in allg:
            self.play(FadeIn(g[0]), *[AnimationGroup(FadeIn(x[0]), GrowFromEdge(x[1], LEFT), FadeIn(x[2])) for x in g[1:]], run_time=0.9)
            self.wait(1.2)
        gp = VGroup(T("goodput（90% 達標）", 26), Text("原版 <8", font=MONO, font_size=26, color=GREY),
                    Text("我們 9.97", font=MONO, font_size=26, color=AMBER), T("（req/s；測試點 8／9.5／11）", 20, GREY)
                    ).arrange(RIGHT, buff=0.45).move_to([0, -2.6, 0])
        self.play(FadeIn(gp), run_time=0.6)
        self.wait(7)
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.6)

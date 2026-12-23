from manim import *
import snippets as S

config.pixel_width, config.pixel_height, config.frame_rate = 1920, 1080, 30
config.background_color = "#14171d"
CJK = "Noto Sans CJK TC"
MONO = "JetBrainsMonoNL NF"
AMBER, BLUE, ORANGE, RED, GREY, GREEN = "#E5C07B", "#61AFEF", "#D19A66", "#E06C75", "#7F848E", "#98C379"

def T(s, size=30, color=WHITE, weight=NORMAL):
    return Text(s, font=CJK, font_size=size, color=color, weight=weight)

def code_block(snip, size=22, max_w=12.6, max_h=5.8):
    path, src = snip
    c = Code(code_string=src, language="python", formatter_style="one-dark", add_line_numbers=False,
             background="rectangle",
             background_config={"fill_color": "#1e222a", "stroke_width": 0, "corner_radius": 0.12, "buff": 0.3},
             paragraph_config={"font": MONO, "font_size": size, "line_spacing": 0.75})
    s = min(1, max_w / c.width, max_h / c.height)
    c.scale(s)
    cap = Text(path + "（精簡）", font=MONO, font_size=18, color=GREY)
    return c, cap

def line_hl(code, i, j=None, color=AMBER):
    j = i if j is None else j
    lines = code.code_lines
    top, bot = lines[i].get_top()[1], lines[j].get_bottom()[1]
    bg = code.background
    r = Rectangle(width=bg.width - 0.1, height=top - bot + 0.12, fill_color=color, fill_opacity=0.14, stroke_width=0)
    r.move_to([bg.get_center()[0], (top + bot) / 2, 0])
    bar = Rectangle(width=0.06, height=r.height, fill_color=color, fill_opacity=1, stroke_width=0).next_to(r, LEFT, buff=0)
    return VGroup(r, bar)

def header(no, title):
    t = T(title, 30, AMBER, BOLD)
    n = T(no, 30, AMBER, BOLD)
    g = VGroup(n, t).arrange(RIGHT, buff=0.25).to_corner(UL, buff=0.55)
    return g

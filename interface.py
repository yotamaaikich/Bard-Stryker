"""Shared type, mouse controls, and hangar screens in aspect2d space."""

from pathlib import Path
from functools import partial
from direct.gui.DirectGui import DGG, DirectButton
from direct.gui.OnscreenText import OnscreenText
from panda3d.core import (
    CardMaker,
    Filename,
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexData,
    GeomVertexFormat,
    GeomVertexWriter,
    SamplerState,
    TextNode,
    TransparencyAttrib,
)
from game_logic import BIRD_SPECS, BOMB_LOAD_SPECS, BATTERY_CAP_SPECS, compute_energy_drain_rate

WHITE = (0.956, 0.965, 0.95, 1)
STEEL = (0.68, 0.752, 0.795, 1)
GOLD = (1.0, 0.704, 0.255, 1.0)
INK = (0.047, 0.062, 0.075, 1.0)
HAIR = (0.77, 0.84, 0.87, 0.27)
CLEAR = (0, 0, 0, 0)
RIGHT, CENTER = TextNode.A_right, TextNode.A_center
WIDTH = 16 / 9


def load_font(loader, *faces, default=None):
    for name in faces:
        path = Path("C:/Windows/Fonts") / name
        if path.exists():
            font = loader.load_font(
                Filename.from_os_specific(str(path)).get_fullpath(),
                pixelsPerUnit=80,
                okMissing=True,
                minFilter=SamplerState.FT_linear_mipmap_linear,
                magFilter=SamplerState.FT_linear,
            )
            if font:
                font.set_page_size(1024, 1024)
                return font
    return default


def rect(parent, x, z, w, h, color):
    """Rectangle specified from the left and lower edges."""
    cm = CardMaker("rule")
    cm.set_frame(0, w, 0, h)
    card = parent.attach_new_node(cm.generate())
    card.set_color(*color)
    card.set_pos(x, 0, z)
    card.set_transparency(TransparencyAttrib.M_alpha)
    return card


def polygon(parent, points, colors):
    data = GeomVertexData("ui", GeomVertexFormat.get_v3c4(), Geom.UH_static)
    vert = GeomVertexWriter(data, "vertex")
    rgba = GeomVertexWriter(data, "color")
    tris = GeomTriangles(Geom.UH_static)
    for i, ((x, z), color) in enumerate(zip(points, colors)):
        vert.add_data3(x, 0, z)
        rgba.add_data4(*color)
        if i >= 2:
            tris.add_vertices(0, i - 1, i)
    geom = Geom(data)
    geom.add_primitive(tris)
    model = GeomNode("mark")
    model.add_geom(geom)
    node = parent.attach_new_node(model)
    node.set_two_sided(True)
    node.set_transparency(TransparencyAttrib.M_alpha)
    return node


def fade(parent, x1, x2, z1, z2, a, b, vertical=False):
    start, end = (0.017, 0.033, 0.052, a), (0.017, 0.033, 0.052, b)
    return polygon(
        parent,
        [(x1, z1), (x2, z1), (x2, z2), (x1, z2)],
        (start, start, end, end) if vertical else (start, end, end, start),
    )


def word(parent, font, text, x, z, size, color=WHITE, align=TextNode.A_left, shadow=False):
    return OnscreenText(
        text=text,
        parent=parent,
        font=font,
        pos=(x, z),
        scale=size,
        fg=color,
        align=align,
        mayChange=True,
        shadow=(0.005, 0.017, 0.032, 0.75) if shadow else None,
        shadowOffset=(0.035, 0.04),
    )


def wing(parent, left, bottom, scale):
    # Three feather tips, cut in the same direction as the logotype.
    for coords in (
        [(0, 0.35), (0.22, 0.70), (1.23, 0.98), (0.92, 0.70)],
        [(0.08, 0.16), (0.23, 0.36), (0.87, 0.60), (0.65, 0.37)],
        [(0.14, 0.01), (0.24, 0.16), (0.61, 0.29), (0.42, 0.09)],
    ):
        polygon(parent, [(left + x * scale, bottom + z * scale) for x, z in coords], [GOLD] * 4)


class Interface:
    def __init__(self, app):
        self.app = app
        self.jp = app.font
        self.digits = load_font(app.loader, "bahnschrift.ttf", "arialbd.ttf", default=self.jp)
        self.display = load_font(app.loader, "impact.ttf", "ARIALNB.TTF", default=self.digits)
        self.buttons = {}
        self.popup = None

    def clear(self, root):
        for button in self.buttons.pop(root, []):
            button.destroy()
        root.node().remove_all_children()

    def button(
        self, root, title, x, z, w, h, command, primary=False, active=False, size=0.047, align=TextNode.A_left
    ):
        if primary:
            bg, over, fg = GOLD, (1.0, 0.81, 0.45, 1.0), INK
        else:
            bg = (0.16, 0.21, 0.255, 0.92) if active else (0.08, 0.12, 0.16, 0.22)
            over, fg = (0.18, 0.26, 0.32, 0.90), WHITE
        btn = DirectButton(
            parent=root,
            text=title,
            text_font=self.jp,
            text_scale=size,
            text_fg=fg,
            text_align=align,
            text_pos=(0.049 if align != CENTER else w / 2, -size * 0.32),
            frameSize=(0, w, -h / 2, h / 2),
            pos=(x, 0, z),
            relief=DGG.FLAT,
            frameColor=(bg, (0.38, 0.46, 0.49, 0.96), over, bg),
            command=command,
            pressEffect=False,
            rolloverSound=None,
            clickSound=None,
        )
        self.buttons.setdefault(root, []).append(btn)
        if active:
            rect(root, x, z - h / 2, 0.009, h, GOLD)
        if primary and align != CENTER:
            xx = x + w - 0.075
            rect(root, xx - 0.044, z - 0.003, 0.076, 0.006, INK)
            for s in (-1, 1):
                polygon(
                    root,
                    [
                        (xx + 0.028, z),
                        (xx + 0.002, z + s * 0.027),
                        (xx + 0.012, z + s * 0.027),
                        (xx + 0.04, z),
                    ],
                    [INK] * 4,
                )
        return btn

    def toggle(self, panel):
        self.popup = None if self.popup == panel else panel
        self.hangar()

    def hangar(self):
        a, root = self.app, self.app.hangar_ui
        self.clear(root)
        step = a.hangar_step
        if not step:
            self._title(root)
        else:
            self._setup(root, step)

    def _title(self, root):
        a = self.app
        x, w = -1.555, 0.925
        if self.popup:
            self._details(root, x, w)
            return
        # Shear the condensed lettering around its own baseline.
        logo = root.attach_new_node("bird striker")
        logo.set_pos(x - 0.013, 0, 0.307)
        logo.set_shear(0.0, 0.143, 0.0)
        word(logo, self.display, "BIRD", 0, 0.247, 0.287)
        word(logo, self.display, "STRIKER", 0, 0, 0.287)
        wing(logo, 0.567, 0.248, 0.24)
        word(root, self.jp, "バ ー ド ス ト ラ イ カ ー", x + 0.005, 0.207, 0.037, STEEL)
        self.button(root, "出撃準備", x, 0.014, w, 0.146, a._next_hangar_step, primary=True, size=0.054)
        for i, (label, cmd) in enumerate(
            (
                ("操作方法", partial(self.toggle, "controls")),
                ("設定", partial(self.toggle, "settings")),
                ("飛行記録", partial(self.toggle, "records")),
                ("終了", a.userExit),
            )
        ):
            z = -0.153 - i * 0.133
            self.button(root, label, x, z, w, 0.131, cmd)
            rect(root, x, z - 0.067, w, 0.0025, HAIR)
        word(root, self.jp, "最高記録", x, -0.848, 0.037, STEEL)
        word(root, self.digits, f"{max(a.high_scores.values()):,}  pt", x + w, -0.85, 0.06, WHITE, RIGHT)
        word(
            root,
            self.digits,
            f"BS-0{a.bird_idx + 1}     {a.selected_bird.name_en}",
            1.601,
            -0.896,
            0.04,
            WHITE,
            RIGHT,
            True,
        )

    def _details(self, root, x, w):
        a = self.app
        title = {"controls": "操作方法", "settings": "設定", "records": "飛行記録"}[self.popup]
        word(root, self.jp, title, x, 0.648, 0.087)
        rect(root, x, 0.55, w, 0.005, GOLD)
        if self.popup == "settings":
            self.button(
                root,
                "上下反転    " + ("オン" if a.invert_y else "オフ"),
                x,
                0.354,
                w,
                0.175,
                a._toggle_invert_y,
                active=True,
            )
        elif self.popup == "controls":
            for i, (key, action) in enumerate(
                (
                    ("マウス移動", "機体の向きを変える"),
                    ("左ボタン長押し", "ブーストで加速・上昇"),
                    ("滑空中の上昇", "降下で得た速度を使う"),
                    ("右クリック", "次の旅客機へ進む"),
                    ("衝突後のクリック", "結果に進む"),
                )
            ):
                word(root, self.jp, key, x, 0.422 - i * 0.215, 0.041, STEEL)
                word(root, self.jp, action, x, 0.338 - i * 0.215, 0.053)
        else:
            for i, spec in enumerate(BIRD_SPECS):
                word(root, self.jp, spec.name_jp, x, 0.386 - i * 0.34, 0.049, STEEL)
                word(root, self.digits, f"{a.high_scores[spec.id]:,}  pt", x, 0.254 - i * 0.34, 0.087)
        self.button(root, "戻る", x, -0.746, w, 0.146, partial(self.toggle, None), primary=True)

    def _setup(self, root, step):
        a, x, w = self.app, -1.57, 1.05
        b, load, cell = a.selected_bird, a.selected_bomb, a.selected_battery
        drain = compute_energy_drain_rate(b, load, False)
        boost_seconds = cell.capacity / compute_energy_drain_rate(b, load, True)
        fade(root, -1.78, -0.26, -2.0, 2.0, 0.78, 0.0)
        fade(root, -4, 4, -1.0, -0.48, 0.89, 0.0, True)
        fade(root, -4, 4, -3.0, -1.0, 0.91, 0.89, True)
        title = ("機体選択", "搭載量", "バッテリー", "出撃確認")[step - 1]
        word(root, self.jp, title, x, 0.635, 0.093)
        word(root, self.digits, f"0{step}    /    04", x + w, 0.65, 0.047, STEEL, RIGHT)
        for i in range(4):
            rect(root, x + i * w / 4, 0.544, w / 4 - 0.012, 0.009, GOLD if i < step else HAIR)
        if step < 4:
            choices, selection, select = (
                (BIRD_SPECS, a.bird_idx, a._select_bird),
                (BOMB_LOAD_SPECS, a.bomb_idx, a._select_bomb),
                (BATTERY_CAP_SPECS, a.battery_idx, a._select_battery),
            )[step - 1]
            for i, item in enumerate(choices):
                z = 0.374 - i * 0.226
                if step == 1:
                    name = item.name_jp
                    detail = f"最高記録   {a.high_scores[item.id]:,} pt"
                elif step == 2:
                    name = item.name_jp
                    detail = f"消費電力   ×{item.energy_multiplier:.2f}"
                else:
                    name = item.name_jp.split(" ")[0] + f"     {item.capacity:.0f} Wh"
                    detail = f"スコア   ×{item.score_bonus:.2f}"
                self.button(root, "", x, z, w, 0.21, partial(select, i), active=selection == i)
                word(root, self.jp, name, x + 0.05, z + 0.014, 0.049)
                word(root, self.jp, detail, x + 0.05, z - 0.058, 0.034, GOLD if i == selection else STEEL)
                rect(root, x, z - 0.106, w, 0.002, HAIR)
            if step == 1:
                word(root, self.jp, b.description, x, -0.33, 0.041, STEEL)
            if step == 3:
                word(root, self.jp, f"連続ブースト   約 {boost_seconds:.1f} 秒", x, -0.326, 0.043, GOLD)
                word(root, self.jp, "電力が切れても滑空できます", x, -0.427, 0.039, STEEL)
        else:
            for i, (key, value) in enumerate(
                (
                    ("機体", b.name_jp),
                    ("搭載量", load.name_jp),
                    ("バッテリー", f"{cell.capacity:.0f} Wh"),
                    ("連続ブースト", f"約 {boost_seconds:.1f} 秒"),
                    ("通常消費", f"{drain:.2f} Wh/s"),
                )
            ):
                z = 0.382 - i * 0.183
                word(root, self.jp, key, x, z, 0.041, STEEL)
                word(root, self.jp, value, x + w, z, 0.047, WHITE, RIGHT)
                rect(root, x, z - 0.069, w, 0.0025, HAIR)
        self.button(root, "戻る", x, -0.769, 0.312, 0.153, a._prev_hangar_step, align=CENTER)
        self.button(
            root,
            ("この機体に決定", "次へ", "次へ", "出撃する")[step - 1],
            x + 0.339,
            -0.769,
            w - 0.339,
            0.153,
            a._next_hangar_step,
            primary=True,
        )
        word(root, self.digits, f"BS-0{a.bird_idx + 1}", -0.23, -0.753, 0.042, GOLD)
        word(root, self.digits, b.name_en, -0.23, -0.872, 0.084)
        stats = (
            (
                ("最高速度", f"{b.max_speed:.0f} m/s"),
                ("旋回速度", f"{b.turn_rate:.0f}°/s"),
                ("耐久値", f"{b.max_durability:.0f}"),
            )
            if step == 1
            else (
                ("消費電力", f"{drain:.1f} Wh/s"),
                ("搭載量", f"{load.bomb_count}"),
                ("電力上限", f"{cell.capacity:.0f} Wh"),
            )
        )
        for i, (label, value) in enumerate(stats):
            right = 0.821 + 0.38 * i
            word(root, self.jp, label, right, -0.753, 0.035, STEEL, RIGHT)
            word(root, self.digits, value, right, -0.867, 0.060, WHITE, RIGHT)

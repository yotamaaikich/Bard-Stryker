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
from game_logic import (
    BATTERY_CAP_SPECS,
    BIRD_SPECS,
    BOMB_LOAD_SPECS,
    FLIGHT_TERRAIN,
    FLIGHT_WEATHER,
    compute_energy_drain_rate,
)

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


def lettering(parent, font, text, x, z, size, tracking, color=WHITE):
    """Space the two title lines using the actual advances of the installed font."""
    metrics = TextNode("title metrics")
    metrics.set_font(font)
    for char in text:
        if not char.isspace():
            word(parent, font, char, x, z, size, color)
        metrics.set_text(char)
        x += metrics.get_width() * size + tracking


def paper_glider(parent):
    """A folded wing seen edge-on, pointing towards the selected flight."""
    plane = parent.attach_new_node("menu glider")
    tip = (0.091, 0.012)
    fold = (0.024, 0.001)
    for points, color in (
        ([(0, 0.024), tip, fold], (1.0, 0.94, 0.77, 1)),
        ([fold, tip, (0.032, -0.025)], (0.98, 0.73, 0.35, 1)),
        ([fold, (0.032, -0.025), (0.014, -0.013)], (0.61, 0.40, 0.18, 1)),
    ):
        polygon(plane, points, [color] * 3)
    return plane


class Interface:
    def __init__(self, app):
        self.app = app
        self.jp = app.font
        self.digits = load_font(app.loader, "bahnschrift.ttf", "arialbd.ttf", default=self.jp)
        self.mincho = load_font(app.loader, "yumindb.ttf", "msmincho.ttc", default=self.jp)
        self.roman = load_font(app.loader, "times.ttf", "georgia.ttf", default=self.digits)
        self.menu_font = load_font(app.loader, "YuGothM.ttc", "meiryo.ttc", default=self.jp)
        self.buttons = {}
        self.popup = None
        self.focus = {}
        self.cursor = None
        for key, step in (("arrow_up", -1), ("arrow_down", 1), ("arrow_left", -1), ("arrow_right", 1)):
            app.accept(key, self._move_focus, [step])
        app.accept("enter", self._confirm)

    def clear(self, root):
        for button in self.buttons.pop(root, []):
            button.destroy()
        root.node().remove_all_children()

    def button(
        self, root, title, x, z, w, h, command, primary=False, active=False, size=0.047, align=TextNode.A_left
    ):
        if root == self.app.hangar_ui:
            if title:
                rect(root, x, z - h / 2, w, 0.0025, HAIR)
            elif active:
                rect(root, x, z - h / 2, w, h, (0.27, 0.36, 0.43, 0.22))
            return self._menu_item(root, title, x, z, w, h, command, max(size, 0.052), primary)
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

    def _menu_item(self, root, label, x, z, w, h, command, size, bold):
        item = DirectButton(
            parent=root,
            text=label,
            text_font=self.jp if bold else self.menu_font,
            text_scale=size,
            text_fg=(1, 1, 1, 1),
            text_align=TextNode.A_left,
            text_pos=(0.114, -size * 0.33),
            pos=(x, 0, z),
            frameSize=(0, w, -h / 2, h / 2),
            relief=None,
            command=command,
            pressEffect=False,
            rolloverSound=None,
            clickSound=None,
        )
        items = self.buttons.setdefault(root, [])
        item.bind(DGG.ENTER, self._select, [len(items)])
        items.append(item)
        return item

    def hangar(self):
        a, root = self.app, self.app.hangar_ui
        self.cursor = None
        self.clear(root)
        step = a.hangar_step
        # Continue the shade past the 16:9 menu area on tall or wide screens.
        fade(root, -4, -2.15, -4, 4, 0.72, 0.72)
        fade(root, -2.15, -0.34, -4, 4, 0.72, 0.0)
        shade, edge = (0.89, -0.48) if step else (0.64, -0.67)
        fade(root, -4, 4, -4, -1.02, shade, shade, True)
        fade(root, -4, 4, -1.02, edge, shade, 0.0, True)
        if not step:
            self._title(root)
        else:
            self._setup(root, step)
        self.cursor = paper_glider(root)
        self.page = (step, self.popup)
        default = -1 if step or self.popup == "free" else 0
        self._select(self.focus.get(self.page, default))

    def _select(self, index, event=None):
        if self.cursor is None or self.app.mode != "HANGAR":
            return
        items = self.buttons[self.app.hangar_ui]
        index %= len(items)
        self.focus[self.page] = index
        for i, item in enumerate(items):
            item.set_color_scale(WHITE if i == index else (0.73, 0.79, 0.84, 1))
        self.cursor.set_pos(items[index].get_pos())

    def _move_focus(self, step):
        if self.cursor is not None:
            self._select(self.focus[self.page] + step)

    def _confirm(self):
        if self.cursor is not None and self.app.mode == "HANGAR":
            self.buttons[self.app.hangar_ui][self.focus[self.page]]["command"]()

    def _title(self, root):
        a = self.app
        x, w = -1.555, 0.925
        if self.popup == "free":
            self._free_setup(root)
            return
        if self.popup:
            self._details(root, x, w)
            return
        lettering(root, self.mincho, "バードストライカー", x - 0.009, 0.644, 0.155, -0.009)
        lettering(root, self.roman, "BIRD STRIKER", x + 0.01, 0.528, 0.054, 0.026, STEEL)

        entries = (
            ("出撃準備", a._next_hangar_step),
            ("自由飛行", partial(self.toggle, "free")),
            ("操作方法", partial(self.toggle, "controls")),
            ("設定", partial(self.toggle, "settings")),
            ("飛行記録", partial(self.toggle, "records")),
            ("終了", a.userExit),
        )
        for i, (label, command) in enumerate(entries):
            flight = i < 2
            size = 0.068 if flight else 0.055
            z = 0.235 - i * 0.145 if flight else -0.116 - (i - 2) * 0.129
            self._menu_item(root, label, x - 0.009, z, 0.72, 0.128, command, size, flight)

        word(root, self.menu_font, "最高記録", x, -0.85, 0.043, STEEL)
        word(root, self.digits, f"{max(a.high_scores.values()):,}  pt", x + 0.237, -0.854, 0.063)
        spec = f"BS-{a.bird_idx + 1:02}     {a.selected_bird.name_en}"
        word(root, self.digits, spec, 1.57, -0.85, 0.044, STEEL, RIGHT)

    def _free_setup(self, root):
        a, x, w = self.app, -1.57, 1.05
        word(root, self.mincho, "自由飛行", x, 0.638, 0.105)
        word(root, self.menu_font, "電力無制限     輸送機・採点なし", x, 0.48, 0.046, STEEL)
        for i, (label, val_txt) in enumerate(
            (
                ("機体", a.selected_bird.name_jp),
                ("地形", FLIGHT_TERRAIN.name_jp),
                ("天候", FLIGHT_WEATHER.name_jp),
            )
        ):
            z = 0.185 - 0.135 * i
            word(root, self.jp, label, x, z, 0.041, STEEL)
            word(root, self.jp, val_txt, x + w, z, 0.049, WHITE, RIGHT)
            rect(root, x, z - 0.046, w, 0.0025, HAIR)
        word(root, self.jp, "W / S  上下     A / D  ロール     Space  加速", x, -0.385, 0.04, STEEL)
        word(root, self.jp, "S 長押し  宙返り     V  視点変更     C 長押し  軌跡", x, -0.51, 0.042, GOLD)
        self.button(root, "戻る", x, -0.746, 0.312, 0.153, partial(self.toggle, "free"), align=CENTER)
        self.button(
            root,
            "飛び立つ",
            x + 0.339,
            -0.746,
            w - 0.339,
            0.153,
            partial(a.start_mission, free_flight=True),
            primary=True,
        )

    def flight_menu(self, root, finished=False):
        a = self.app
        self.clear(root)
        fade(root, -4, 4, -2, 2, 0.91, 0.56, True)
        word(root, self.jp, "飛行終了" if finished else "一時停止", 0, 0.469, 0.088, WHITE, CENTER)
        free = a.state.free_flight
        name = "自由飛行" if free else "通常飛行"
        region = FLIGHT_TERRAIN if free else a.target.terrain
        word(
            root,
            self.jp,
            f"{name}    /    {region.name_jp}    /    {a.weather.name_jp}",
            0,
            0.317,
            0.042,
            STEEL,
            CENTER,
        )
        word(
            root,
            self.digits,
            f"{a.state.flight_time}      {a.state.distance_m / 1000:.2f} km",
            0,
            0.157,
            0.082,
            GOLD,
            CENTER,
        )
        if finished:
            word(root, self.jp, "地表に接触しました", 0, 0.028, 0.043, WHITE, CENTER)
        else:
            self.button(root, "飛行を続ける", -0.42, -0.074, 0.84, 0.14, a.toggle_pause, primary=True)
        self.button(
            root,
            "もう一度飛ぶ",
            -0.42,
            -0.255,
            0.84,
            0.14,
            partial(a.start_mission, free_flight=free),
            primary=finished,
        )
        self.button(root, "格納庫へ戻る", -0.42, -0.436, 0.84, 0.14, a.enter_hangar)

    def _details(self, root, x, w):
        a = self.app
        title = {"controls": "操作方法", "settings": "設定", "records": "飛行記録"}[self.popup]
        word(root, self.mincho, title, x, 0.638, 0.105)
        if self.popup == "settings":
            self.button(
                root,
                "マウス上下反転    " + ("オン" if a.invert_y else "オフ"),
                x,
                0.354,
                w,
                0.175,
                a._toggle_invert_y,
                active=True,
            )
            self.button(
                root,
                "マウス感度    " + ("低め", "標準", "高め")[a.sensitivity],
                x,
                0.136,
                w,
                0.175,
                a._cycle_sensitivity,
                active=True,
            )
            word(root, self.menu_font, "マウスを中央に戻すと操舵が止まります", x, -0.108, 0.043, STEEL)
        elif self.popup == "controls":
            for i, (key, action) in enumerate(
                (
                    ("マウス", "上下左右に操縦"),
                    ("W  /  S", "機首を下げる / 上げる"),
                    ("A  /  D", "左 / 右にロール"),
                    ("Q  /  E", "左 / 右に旋回"),
                    ("Space・左長押し", "ブースト"),
                    ("右クリック", "通常は通過、自由は休止"),
                    ("V・中央クリック", "自由飛行の視点変更"),
                    ("C 長押し", "自由飛行の軌跡を見る"),
                )
            ):
                z = 0.434 - 0.113 * i
                word(root, self.jp, key, x, z, 0.04, STEEL)
                word(root, self.jp, action, x + 0.385, z, 0.045)
            word(root, self.jp, "S 長押し  宙返り      Esc  一時停止", x, -0.534, 0.042, GOLD)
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
        title = ("搭載量", "バッテリー", "出撃確認")[step - 1]
        word(root, self.mincho, title, x, 0.638, 0.105)
        word(root, self.digits, f"0{step}    /    03", x + w, 0.65, 0.047, STEEL, RIGHT)
        for i in range(3):
            rect(root, x + i * w / 3, 0.544, w / 3 - 0.012, 0.009, GOLD if i < step else HAIR)
        if step < 3:
            choices, selection, select = (
                (BOMB_LOAD_SPECS, a.bomb_idx, a._select_bomb),
                (BATTERY_CAP_SPECS, a.battery_idx, a._select_battery),
            )[step - 1]
            for i, item in enumerate(choices):
                z = 0.374 - i * 0.226
                if step == 1:
                    name = item.name_jp
                    detail = f"消費電力   ×{item.energy_multiplier:.2f}"
                else:
                    name = item.name_jp.split(" ")[0] + f"     {item.capacity:.0f} Wh"
                    detail = f"スコア   ×{item.score_bonus:.2f}"
                self.button(root, "", x, z, w, 0.21, partial(select, i), active=selection == i)
                word(root, self.jp, name, x + 0.114, z + 0.014, 0.049)
                word(
                    root,
                    self.menu_font,
                    detail,
                    x + 0.114,
                    z - 0.058,
                    0.038,
                    GOLD if i == selection else STEEL,
                )
                rect(root, x, z - 0.106, w, 0.002, HAIR)
            if step == 2:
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
            word(root, self.jp, "第七刑務所の重犯罪者が集団脱獄", x, -0.516, 0.042, GOLD)
            word(root, self.jp, "自動輸送機の搭乗者は全員が脱獄犯", x, -0.606, 0.041, WHITE)
        self.button(root, "戻る", x, -0.769, 0.312, 0.153, a._prev_hangar_step, align=CENTER)
        self.button(
            root,
            ("次へ", "次へ", "出撃する")[step - 1],
            x + 0.339,
            -0.769,
            w - 0.339,
            0.153,
            a._next_hangar_step,
            primary=True,
        )
        word(root, self.digits, "BS-01", -0.23, -0.753, 0.042, GOLD)
        word(root, self.digits, b.name_en, -0.23, -0.872, 0.084)
        stats = (
            ("通常消費", f"{drain:.2f} Wh/s"),
            ("搭載量", f"{load.bomb_count}"),
            ("電力上限", f"{cell.capacity:.0f} Wh"),
        )
        for i, (label, value) in enumerate(stats):
            right = 0.821 + 0.38 * i
            word(root, self.jp, label, right, -0.753, 0.035, STEEL, RIGHT)
            word(root, self.digits, value, right, -0.867, 0.060, WHITE, RIGHT)

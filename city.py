"""Repeatable city blocks, shared by the street shader and the building meshes."""

from array import array
from dataclasses import dataclass
from functools import lru_cache
import math
import random

# Road centerlines and carriageway half widths in metres. The first road is
# repeated on the far edge so both the layout and shader agree at tile seams.
PERIOD = 1110
STREETS = ((-555, 5), (-388, 7.6), (-240, 4.3), (-137, 4.3), (0, 11.2), (191, 5), (365, 7.6), (555, 5))
CROSSINGS = ((-555, 5), (-429, 4.3), (-251, 7.6), (-98, 4.3), (86, 11.2), (254, 5), (425, 7.6), (555, 5))
STOREY = 3.25
LAMP_STEP = 37
DETAIL_RADIUS = 440

# Vertex attributes are a face direction, a material number plus a fractional
# building tint, and local UVs in window bays and metres respectively.
MATERIALS = (
    "ROOF",
    "HOME",
    "SIDE",
    "OFFICE",
    "SLAB",
    "GUARD",
    "METAL",
    "SERVICE",
    "LAMP",
    "CURB",
    "SIGNAL",
    "LOBBY",
    "PLANTER",
    "HEDGE",
    "CANOPY",
)
MATERIAL = {name: i for i, name in enumerate(MATERIALS, 1)}


class Batch:
    def __init__(self):
        self.points = array("f")
        self.indices = array("I")

    def quad(self, corners, nx, ny, tag, width=1, height=1):
        start = len(self.points) // 8
        for p, (u, v) in zip(corners, ((0, 0), (width, 0), (width, height), (0, height))):
            self.points.extend((*p, nx, ny, tag, u, v))
        self.indices.extend((start, start + 1, start + 2, start, start + 2, start + 3))

    def box(self, x, y, z, w, d, h, tag, *, underside=False, apartments=False):
        """Full dimensions, with z at the base. Negative tags mark soffits."""
        u, v = w / 2, d / 2
        xy = ((x - u, y - v), (x + u, y - v), (x + u, y + v), (x - u, y + v))
        top = [(a, b, z + h) for a, b in xy]
        bottom = [(a, b, z) for a, b in xy]
        building = apartments or int(tag) == MATERIAL["OFFICE"]
        self.quad(top, 0, 0, MATERIAL["ROOF"] + tag % 1 if building else tag, w, d)
        if underside:
            self.quad(bottom[::-1], 0, 0, -tag, w, d)
        for i, (nx, ny) in enumerate(((-1, 0), (0, -1), (1, 0), (0, 1))):
            length = d if nx else w
            finish = tag
            if apartments and (w >= d) == bool(nx):
                finish = MATERIAL["SIDE"] + tag % 1
            bays = max(1, round(length / (4.3 if apartments else 2.35))) if building else length
            self.quad((bottom[i - 1], bottom[i], top[i], top[i - 1]), nx, ny, finish, bays, h)

    def oriented_box(self, across_x, x, y, z, width, depth, height, tag, **kwargs):
        w, d = (width, depth) if across_x else (depth, width)
        self.box(x, y, z, w, d, height, tag, **kwargs)


@dataclass(frozen=True)
class Lot:
    x: float
    y: float
    w: float
    d: float
    floors: int
    apartment: bool
    tint: float

    def build(self, shells, close, shade):
        x, y, w, d, tint = self.x, self.y, self.w, self.d, self.tint
        height = self.floors * STOREY
        kind = "HOME" if self.apartment else "OFFICE"
        shells.box(x, y, 0, w, d, height, MATERIAL[kind] + tint, apartments=self.apartment)
        # Soft contact shadow, including the narrow space between neighbours.
        u, v = w / 2 + 5, d / 2 + 5
        shade.quad(
            [(x + a * u, y + b * v, 0.04) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))],
            u * 2,
            v * 2,
            0,
            u * 2,
            v * 2,
        )

        # A stair / lift core, weather coping and louvred rooftop chillers.
        service = MATERIAL["SERVICE"] + tint
        concrete = MATERIAL["SLAB"] + tint
        cx = x + w * (0.07 + 0.18 * tint)
        cy = y - d * (0.17 if tint > 0.48 else -0.16)
        cw, cd = w * (0.22 + tint * 0.17), d * (0.42 - tint * 0.2)
        shells.box(cx, cy, height, cw, cd, 2.85, service)
        close.box(cx, cy, height + 2.85, cw + 0.3, cd + 0.3, 0.16, concrete)
        if self.floors > 9:
            close.box(cx, cy, height + 3, 0.16, 0.16, 3.75, MATERIAL["METAL"] + tint)
            for j in range(3):
                close.box(cx, cy, height + 5.53 + j * 0.54, 1.64 - j * 0.24, 0.09, 0.067, service)
        for side in (-1, 1):
            close.box(x, y + side * (d / 2 - 0.09), height, w, 0.18, 0.52, concrete)
            close.box(x + side * (w / 2 - 0.09), y, height, 0.18, d - 0.36, 0.52, concrete)
        for j in range(min(4, int(d / 4))):
            close.box(x - w * 0.29, y - d * 0.25 + j * 2.45, height, 1.9, 1.65, 1.18, service)
        if self.apartment:
            self.balconies(close)

    def balconies(self, batch):
        across_x = self.w >= self.d
        length, depth = max(self.w, self.d), min(self.w, self.d)
        bays = max(1, round(length / 4.3))
        concrete = MATERIAL["SLAB"] + self.tint
        metal = MATERIAL["METAL"] + self.tint
        for side in (-1, 1):

            def part(u, offset, z, w, d, h, tag, underside=False):
                v = side * (depth / 2 + offset)
                dx, dy = (u, v) if across_x else (v, u)
                batch.oriented_box(across_x, self.x + dx, self.y + dy, z, w, d, h, tag, underside=underside)

            # Glazed ground-floor entrance with a projecting canopy.
            part(0, 0.07, 0.13, min(6.5, length * 0.55), 0.2, 2.67, MATERIAL["LOBBY"] + self.tint)
            part(0, 1.1, 2.8, min(7.1, length * 0.62), 2.25, 0.18, metal, True)
            for floor in range(1, self.floors + 1):
                z = floor * STOREY
                part(0, 0.76, z - 0.19, length, 1.56, 0.19, concrete, True)
                if floor < self.floors:
                    part(0, 1.44, z, length - 0.08, 0.095, 1.02, MATERIAL["GUARD"] + self.tint)
                    part(0, 1.44, z + 1.02, length, 0.13, 0.075, metal)
            # Full-height returns and dividing walls give real parallax along
            # the facade without a separate scene node for every apartment.
            for j in range(bays + 1):
                outer = j in (0, bays)
                u = (j / bays - 0.5) * (length - 0.16)
                height = (self.floors - 1) * STOREY
                part(u, 0.69, STOREY, 0.16 if outer else 0.095, 1.37, height, concrete)
                part(u, 1.49, STOREY, 0.10, 0.13, height, metal)


def lots(rng, left, right, bottom, top):
    """Subdivide the inside of each pavement. Reserve space for balconies."""
    x0, x1 = left[0] + left[1] + 5, right[0] - right[1] - 5
    y0, y1 = bottom[0] + bottom[1] + 5, top[0] - top[1] - 5
    cols = max(2, round((x1 - x0) / rng.uniform(28, 44)))
    rows = max(2, round((y1 - y0) / rng.uniform(27, 43)))
    sx, sy = (x1 - x0) / cols, (y1 - y0) / rows
    district = rng.random()
    for i in range(cols):
        for j in range(rows):
            avenue = (i == 0 and left[0] == 0) or (i == cols - 1 and right[0] == 0)
            if not avenue and rng.random() < 0.12:
                continue
            x = x0 + sx * (i + 0.5)
            y = y0 + sy * (j + 0.5)
            centre = math.exp(-((x - 15) ** 2 + (y - 325) ** 2) / 47000)
            apartment = rng.random() < 0.37 + district * 0.45 or (avenue and j % 3 != 1)
            floors = rng.choice((3, 4, 4, 5, 6, 8, 9, 11)) + int(centre * rng.uniform(6, 25))
            if avenue:
                floors += rng.randint(3, 8)
            w, d = sx - rng.uniform(5, 9), sy - rng.uniform(5, 9)
            if apartment:
                if avenue or (sy > sx and rng.random() < 0.75):
                    w = min(w, rng.uniform(14, 22), d - 0.5)
                    if avenue:
                        x += (-1 if left[0] == 0 else 1) * ((sx - w) / 2 - 2.6)
                else:
                    d = min(d, rng.uniform(14, 22), w - 0.5)
            yield Lot(x, y, w, d, floors, apartment, rng.uniform(0.02, 0.98))


def street_tree(batch, x, y):
    # Layer foliage at different inclinations so crowns read from above too.
    rng = random.Random(round(x * 383 + y * 197))
    height = rng.uniform(3.9, 5.7)
    batch.box(x, y, 1, 0.25, 0.25, height - 1, MATERIAL["METAL"] + 0.25)
    for j in range(9):
        a = j * 2.4
        dx, dy = math.sin(a), math.cos(a)
        size = rng.uniform(1.4, 2.09)
        shift = rng.uniform(-0.53, 0.53)
        lift = rng.uniform(-0.4, 0.4)
        points = []
        for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            offset = shift + v * (j % 3 - 1) * 1.43
            points.append(
                (
                    x + dx * u * size + dy * offset,
                    y + dy * u * size - dx * offset,
                    height + lift + v * size * 1.25,
                )
            )
        batch.quad(points, dy, -dx, MATERIAL["CANOPY"] + rng.uniform(0.05, 0.95))
        batch.quad(points[::-1], -dy, dx, MATERIAL["CANOPY"] + rng.uniform(0.05, 0.95))


def pavement(batch, vertical, road, side, start, end):
    center, half = road
    a = start[0] + start[1]
    b = end[0] - end[1]

    def place(u, offset, z, length, depth, height, kind, tint=0.5, underside=False):
        v = center + side * (half + offset)
        x, y = (v, u) if vertical else (u, v)
        batch.oriented_box(
            not vertical, x, y, z, length, depth, height, MATERIAL[kind] + tint, underside=underside
        )

    place((a + b) * 0.5, 0.12, 0, b - a, 0.24, 0.155, "CURB")
    for i in range(math.ceil((a + 9) / LAMP_STEP), math.floor((b - 9) / LAMP_STEP) + 1):
        u = i * LAMP_STEP
        place(u, 0.84, 0, 0.33, 0.33, 0.78, "METAL")
        place(u, 0.84, 0.76, 0.14, 0.14, 7.21, "METAL")
        place(u, -0.21, 7.82, 0.14, 2.14, 0.15, "METAL")
        place(u, -1.32, 7.73, 0.48, 1.14, 0.24, "LAMP", underside=True)
        if half > 7:
            place(u, 2.5, 0, 10, 1.45, 0.44, "PLANTER")
            place(u, 2.5, 0.44, 9.8, 1.28, 0.71, "HEDGE")
            v = center + side * (half + 2.5)
            offset = u + 2.7 * side
            street_tree(batch, v if vertical else offset, offset if vertical else v)
    # Signals hang over the left-hand approach at larger intersections.
    if max(half, start[1] if side < 0 else end[1]) >= 7:
        u = a + 0.84 if side < 0 else b - 0.84
        place(u, 0.72, 0, 0.19, 0.19, 6.2, "METAL")
        place(u, -1.54, 6.02, 0.16, 4.62, 0.16, "METAL")
        place(u, -3.6, 5.41, 0.32, 2.06, 0.63, "SIGNAL", 0.8 if vertical else 0.2)


@lru_cache(maxsize=1)
def build_city(mesh):
    # Share the skyline across tiles. Only the closest copy of each detailed
    # street block can fall inside DETAIL_RADIUS, even across a tile boundary.
    rng = random.Random(415)
    shells, shade = Batch(), Batch()
    details = []
    for left, right in zip(STREETS, STREETS[1:]):
        for bottom, top in zip(CROSSINGS, CROSSINGS[1:]):
            batch = Batch()
            for lot in lots(rng, left, right, bottom, top):
                lot.build(shells, batch, shade)
            for road, sign in ((left, 1), (right, -1)):
                pavement(batch, True, road, sign, bottom, top)
            for road, sign in ((bottom, 1), (top, -1)):
                pavement(batch, False, road, sign, left, right)
            cx = (left[0] + right[0]) / 2
            cy = (bottom[0] + top[0]) / 2
            radius = math.hypot(right[0] - left[0], top[0] - bottom[0]) / 2
            details.append((mesh("street", batch.points, batch.indices, True), cx, cy, radius))
    return (
        mesh("facades", shells.points, shells.indices, True),
        mesh("shade", shade.points, shade.indices, True),
        details,
    )

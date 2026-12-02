"""Plot renderer helpers (kept separate from calculation and persistence)."""


import numpy as np
from matplotlib.artist import Artist
from matplotlib.patches import Polygon, Rectangle
from matplotlib.ticker import MaxNLocator


def update_formula_titles(solver):
    formulas = getattr(solver, 'formula_titles', ())
    if not formulas:
        return
    renderer = solver.fig.canvas.get_renderer()
    for (ax, _, _), formula in zip(solver.result_axes, formulas):
        heading = ax.get_title(loc='left')
        right = ax.set_title('', fontsize=8.5, loc='right', pad=4, color='#172b43')
        font = right.get_fontproperties()
        title_width = renderer.get_text_width_height_descent(heading, font, False)[0]
        available = ax.bbox.width - title_width - renderer.points_to_pixels(12)
        text = formula
        while text and renderer.get_text_width_height_descent(text, font, False)[0] > available:
            text = text[:-2].rstrip() + '…' if len(text) > 2 else ''
        right.set_text(text)


class LoadLabelLayout(Artist):
    """Place load labels before they are drawn at the current size and DPI."""

    def __init__(self, labels, obstacles):
        super().__init__()
        self.labels = [(label, label.get_position()) for label in labels]
        self.obstacles = obstacles
        self.set_zorder(2.9)
        self.set_in_layout(False)

    def draw(self, renderer):
        gap = renderer.points_to_pixels(2)
        occupied = []
        for artist in self.obstacles:
            patch = getattr(artist, 'get_bbox_patch', lambda: None)()
            if patch is not None:
                artist.update_bbox_position_size(renderer)
                artist = patch
            occupied.append(artist.get_window_extent(renderer).padded(gap))

        for label, original_position in self.labels:
            label.set_position(original_position)
            box = label.get_window_extent(renderer)
            nearby = [other for other in occupied
                      if box.x0 < other.x1 and other.x0 < box.x1]
            # Each interval describes offsets that would overlap an obstacle.
            blocked = [(other.y0 - box.y1, other.y1 - box.y0) for other in nearby]
            candidates = [0, *(edge for interval in blocked for edge in interval)]
            clear = [offset for offset in candidates
                     if not any(low < offset < high for low, high in blocked)]
            inside = [offset for offset in clear
                      if self.axes.bbox.y0 <= box.y0 + offset
                      and box.y1 + offset <= self.axes.bbox.y1]
            direction = -1 if label.get_va() == 'top' else 1
            offset = min(inside or clear, key=lambda dy: (abs(dy), dy * direction < 0))
            transform = label.get_transform()
            x, y = transform.transform(original_position)
            label.set_position(transform.inverted().transform((x, y + offset)))
            occupied.append(label.get_window_extent(renderer).padded(gap))


def draw_beam_schematic(solver):
    ax = solver.ax_beam
    ax.clear()
    ax.set_title(
        "Beam schematic\n"
        f"L={solver.L}m, E={solver.E_GPa}GPa, I={solver.I_mm4:.3g}mm^4, y [mm]",
        fontsize=9, fontweight='bold', loc='left', color='#172b43'
    )

    margin = max(0.14 * solver.L, 0.6)
    ax.set_xlim(-margin, solver.L + margin)
    ax.set_ylim(-2.5, 2.5)
    ax.axhline(0, color='lightgray', linestyle='--', linewidth=0.8)
    ax.set_xlabel("Position x [m]", fontsize=8, labelpad=2)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.tick_params(axis='x', labelsize=8)
    ax.set_yticks([])

    beam_h = 0.16
    rect = Rectangle((0, -beam_h / 2), solver.L, beam_h,
                         facecolor='#4472c4', edgecolor='#1f3864', linewidth=1.5, zorder=3)
    ax.add_patch(rect)

    bc_by_x = {}
    for bc in solver.bcs:
        key = bc['x']
        bc_by_x.setdefault(key, []).append(bc)

    for x_pos, items in bc_by_x.items():
        types = {item['type'] for item in items}
        if 'dirichlet' in types and 'neumann' in types:
            wall_width = 0.025 * solver.L
            offset = -wall_width if x_pos <= solver.L / 2 else 0.0
            wall = Rectangle((x_pos + offset, -0.55), wall_width, 1.1,
                             facecolor='#7f7f7f', edgecolor='black', hatch='///', zorder=4)
            ax.add_patch(wall)
        elif 'dirichlet' in types:
            triangle_width = 0.03 * solver.L
            triangle_height = 0.35
            support = Polygon([
                [x_pos, -beam_h / 2],
                [x_pos - triangle_width, -beam_h / 2 - triangle_height],
                [x_pos + triangle_width, -beam_h / 2 - triangle_height],
            ], closed=True, facecolor='#ed7d31', edgecolor='black', zorder=4)
            ax.add_patch(support)
        elif 'neumann' in types:
            box_width = 0.03 * solver.L
            box = Rectangle((x_pos - box_width / 2, -0.35), box_width, 0.7,
                            facecolor='none', edgecolor='#7030a0', linewidth=2)
            ax.add_patch(box)

        labels = [
            f"y({item['x']:.2g})={item['val']:.2g}mm"
            if item['type'] == 'dirichlet'
            else f"y'({item['x']:.2g})={item['val']:.2g}rad"
            for item in items
        ]
        reactions = solver.reactions.get(x_pos, {})
        if reactions.get('Ry') is not None:
            labels.append(f"Ry = {reactions['Ry']:.4g} N")
        if reactions.get('RM') is not None:
            labels.append(f"RM = {reactions['RM']:.4g} N·m")
        horizontal_reaction = getattr(solver, 'horizontal_reactions', {}).get(x_pos)
        if horizontal_reaction is not None:
            labels.append(f"Rx = {horizontal_reaction:.4g} N")
        ax.text(x_pos, -0.78, "\n".join(labels), ha='center', va='top',
                fontsize=7.6, color='#833c0c', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.22', facecolor='#fff2cc', edgecolor='#d6b656'))

    max_w_mag = max(
        [1.0] + [abs(ld['w1']) for ld in solver.loads if ld['type'] in ('dist_load', 'varying_dist')] +
        [abs(ld['w2']) for ld in solver.loads if ld['type'] in ('dist_load', 'varying_dist')]
    )

    load_labels = []
    for ld in solver.loads:
        val = ld['val']
        if ld['type'] in ('point_force', 'vector_force') and (abs(val) > 1e-12 or abs(ld.get('fx', 0)) > 1e-12):
            x = ld['x1']
            direction = 1 if val > 0 else -1
            y_start = -1.2 if direction > 0 else 1.2
            y_end = -beam_h / 2 - 0.05 if direction > 0 else beam_h / 2 + 0.05
            if ld['type'] == 'vector_force':
                fx, fy = ld.get('fx', 0), ld.get('fy', val)
                scale = 0.5 / max(abs(fx), abs(fy), 1e-12)
                ax.annotate("", xy=(x + fx * scale, fy * scale), xytext=(x, 0),
                            arrowprops=dict(arrowstyle="->", color='#c00000', lw=2.2))
            else:
                ax.annotate("", xy=(x, y_end), xytext=(x, y_start),
                            arrowprops=dict(arrowstyle="->", color='#c00000', lw=2.2))
            txt_y = y_start - 0.15 if direction > 0 else y_start + 0.15
            label = (f"Fx={ld.get('fx', 0):.2g}, Fy={ld.get('fy', val):.2g}N"
                     if ld['type'] == 'vector_force' else f"P={val:.2g}N")
            artist = ax.text(x, txt_y, label, ha='center',
                             va='top' if direction > 0 else 'bottom',
                             fontsize=8.3, color='#c00000', fontweight='bold')
            load_labels.append(artist)

        elif ld['type'] == 'moment' and abs(val) > 1e-12:
            x = ld['x1']
            rad = 0.35 if val > 0 else -0.35
            ax.annotate("", xy=(x + 0.02 * solver.L, 0.55), xytext=(x - 0.02 * solver.L, -0.55),
                        arrowprops=dict(arrowstyle="->", color='#008000', lw=2.0,
                                        connectionstyle=f"arc3,rad={rad}"))
            load_labels.append(ax.text(
                x, 0.72, f"M0={val:.2g}N·m", ha='center', va='bottom',
                fontsize=8.3, color='#008000', fontweight='bold'
            ))

        elif ld['type'] in ('dist_load', 'varying_dist'):
            x1, x2 = ld['x1'], ld['x2']
            w1, w2 = ld['w1'], ld['w2']
            if abs(w1) < 1e-12 and abs(w2) < 1e-12:
                continue

            def w_to_tail_y(wv):
                if abs(wv) < 1e-12:
                    return 0.0
                scale = 0.95 * (abs(wv) / max_w_mag)
                scale = max(scale, 0.25)
                return (-beam_h / 2 - 0.05 - scale) if wv > 0 else (beam_h / 2 + 0.05 + scale)

            y1_tail = w_to_tail_y(w1)
            y2_tail = w_to_tail_y(w2)
            ax.plot([x1, x2], [y1_tail, y2_tail], color='#0070c0', lw=1.8)

            n_arrows = max(4, int((x2 - x1) / solver.L * 16))
            xs = np.linspace(x1, x2, n_arrows)
            ws = np.linspace(w1, w2, n_arrows)
            for xa, wa in zip(xs, ws):
                if abs(wa) < 1e-12:
                    continue
                yt = w_to_tail_y(wa)
                yb = (-beam_h / 2 - 0.04) if wa > 0 else (beam_h / 2 + 0.04)
                ax.annotate("", xy=(xa, yb), xytext=(xa, yt),
                            arrowprops=dict(arrowstyle="->", color='#0070c0', lw=1.1))

            lbl = f"w={w1:.2g}N/m" if ld['type'] == 'dist_load' else f"w:{w1:.2g}->{w2:.2g}N/m"
            rep_w = w1 if abs(w1) >= abs(w2) else w2
            if rep_w > 0:
                txt_y = min(y1_tail, y2_tail) - 0.14
                va_align = 'top'
            else:
                txt_y = max(y1_tail, y2_tail) + 0.12
                va_align = 'bottom'
            load_labels.append(ax.text(
                0.5 * (x1 + x2), txt_y, lbl, ha='center', va=va_align,
                fontsize=8.0, color='#0070c0', fontweight='bold'
            ))

    if load_labels:
        fixed_text = [artist for artist in ax.texts if artist not in load_labels]
        ax.add_artist(LoadLabelLayout(load_labels, [*ax.patches, *ax.lines, *fixed_text]))


def draw_result_plots(solver):
    data_list = [solver.w_arr, solver.V_arr, solver.M_arr, solver.theta_arr, solver.y_arr]
    colors = ['#0070c0', '#c00000', '#7030a0', '#008000', '#ed7d31']

    solver.probe_guides = []
    for (ax, title, ylabel), data, col in zip(solver.result_axes, data_list, colors):
        ax.clear()
        ax.axhline(0, color='black', linewidth=0.8, alpha=0.6)
        plotted_data = -data if ax is solver.ax_w else data
        ax.plot(solver.x_grid, plotted_data, color=col, linewidth=1.8)
        ax.fill_between(solver.x_grid, 0, plotted_data, color=col, alpha=0.15)
        ax.set_ylabel(ylabel, fontsize=9, fontweight='bold')
        ax.set_title(title, fontsize=8.5, loc='left', pad=4, color='#172b43')
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.tick_params(axis='x', labelbottom=ax is solver.ax_y)
        ax.yaxis.get_offset_text().set_fontsize(7)
        ax.grid(True, linestyle=':', alpha=0.6)
        ax.tick_params(labelsize=8)
        ax.set_xlim(0, solver.L)
        solver.probe_guides.append(ax.axvline(
            0, color='#334960', linestyle='--', linewidth=1, visible=False
        ))

        max_v = float(np.max(plotted_data)) if len(plotted_data) > 0 else 0.0
        min_v = float(np.min(plotted_data)) if len(plotted_data) > 0 else 0.0

        if max(abs(max_v), abs(min_v)) == 0.0:
            ax.set_ylim(-1.0, 1.0)
            max_v, min_v = 0.0, 0.0

        ax.text(
            0.99, 0.85, f"max: {max_v:.3g} | min: {min_v:.3g}",
            transform=ax.transAxes, ha='right', va='top', fontsize=7.5,
            bbox=dict(boxstyle='round,pad=0.15', facecolor='white', alpha=0.8, edgecolor='lightgray')
        )

    solver.ax_y.set_xlabel("Position x [m]", fontsize=9)
    update_formula_titles(solver)

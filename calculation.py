import math
import os
from textwrap import fill
import numpy as np
import sympy as sp
from sympy import SingularityFunction as SF
from sympy.printing.str import StrPrinter
import matplotlib.pyplot as plt
from matplotlib.widgets import TextBox, RadioButtons, Button

if __package__:
    from .output import draw_beam_schematic, draw_result_plots, update_formula_titles
    from .storage import export_csv_zip, export_jpg_zip
else:
    from output import draw_beam_schematic, draw_result_plots, update_formula_titles
    from storage import export_csv_zip, export_jpg_zip


X = sp.Symbol("x", real=True)


class BeamFormulaPrinter(StrPrinter):
    def _print_SingularityFunction(self, expr):
        variable, origin, power = expr.args
        base = self._print(variable - origin)
        superscript = str(power).translate(str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'))
        return f'⟨{base}⟩{superscript}'


class TerminalBeamFormulaPrinter(BeamFormulaPrinter):
    def _print_Float(self, expr):
        return str(expr).rstrip('0').rstrip('.') if '.' in str(expr) else str(expr)

    _print_Rational = _print_Float

    def _print_Mul(self, expr):
        coefficient, factors = expr.as_coeff_Mul()
        singularities = list(factors.atoms(sp.SingularityFunction))
        if len(singularities) == 1 and factors == singularities[0]:
            if coefficient.is_Rational:
                numerator, denominator = int(coefficient.p), int(coefficient.q)
                coefficient_text = str(numerator)
                if denominator != 1:
                    coefficient_text += f'/{denominator}'
                if numerator == 1 and denominator == 1:
                    return self._print(singularities[0])
                return f'({coefficient_text})*{self._print(singularities[0])}'
            return f'({self._print(coefficient)})*{self._print(singularities[0])}'
        return super()._print_Mul(expr)

def value_at(expr, position, side='right'):
    """Evaluate the regular part of an expression at a one-sided position."""
    terms = {}
    for term in expr.atoms(sp.SingularityFunction):
        _, origin, power = term.args
        distance = position - origin
        terms[term] = (distance**power if distance > 0 or
                       (distance == 0 and side == 'right') else sp.S.Zero)
    return expr.xreplace(terms).subs(X, position)


def solve_analytic(length, e_gpa, i_mm4, bcs, loads):
    """Return exact w, V, M, theta, y(mm), reactions, and load/support knots."""
    length, e_gpa, i_mm4 = (sp.Rational(str(v)) for v in (length, e_gpa, i_mm4))
    if min(length, e_gpa, i_mm4) <= 0:
        raise ValueError("L, E, and I must be positive.")
    ei = e_gpa * i_mm4 / 1000
    knots = {sp.S.Zero, length}
    w = point_loads = sp.S.Zero

    for load in loads:
        a = sp.Rational(str(load['x1']))
        knots.add(a)
        if load['type'] in ('dist_load', 'varying_dist'):
            b, wa, wb = (sp.Rational(str(load[key])) for key in ('x2', 'w1', 'w2'))
            knots.add(b)
            slope = (wb - wa) / (b - a)
            w += wa * SF(X, a, 0) + slope * SF(X, a, 1)
            w -= wb * SF(X, b, 0) + slope * SF(X, b, 1)
        else:
            magnitude = sp.Rational(str(load['val']))
            if load['type'] == 'moment':
                point_loads -= magnitude * SF(X, a, -2)
            else:
                point_loads += magnitude * SF(X, a, -1)

    conditions = {
        (bc['type'], sp.Rational(str(bc['x']))): sp.Rational(str(bc['val']))
        for bc in bcs
    }
    format_formula = TerminalBeamFormulaPrinter().doprint
    print(f"\n=== SymPy beam solve | L = {format_formula(length)} m, EI = {format_formula(ei)} N·m² ===")
    print(f"[Applied loads] w(x) [N/m] = {format_formula(-w)}")
    print(f"[Applied loads] concentrated terms = {format_formula(point_loads)}")
    for (kind, position), prescribed in conditions.items():
        label = "y [mm]" if kind == 'dirichlet' else "theta [rad]"
        print(f"[Constraint] {label} at x = {format_formula(position)} m: {format_formula(prescribed)}")
    if len(conditions) < 2:
        print("[Pending] Add independent constraints to solve for the reactions.")
        raise ValueError("Add independent displacement and/or rotation constraints.")
    reaction_symbols = {}
    for kind, position in conditions:
        knots.add(position)
        reaction = sp.Dummy('R')
        reaction_symbols[kind, position] = reaction
        if kind == 'dirichlet':
            point_loads += reaction * SF(X, position, -1)
        else:
            point_loads -= reaction * SF(X, position, -2)

    rotation, displacement = sp.symbols('C_theta C_y')
    generalized_shear = sp.integrate(w + point_loads, X)
    moment = sp.integrate(generalized_shear, X)
    # A point couple jumps M. Its Dirac delta in generalized shear is
    # excluded from the regular, plottable shear field.
    shear = generalized_shear.xreplace({
        term: sp.S.Zero for term in generalized_shear.atoms(SF) if term.args[2] < 0
    })
    theta = sp.integrate(moment, X) / ei + rotation
    y_mm = 1000 * (sp.integrate(theta, X) + displacement)

    print(f"[With unknown reactions] q(x) = {format_formula(-w + point_loads)}")
    print(f"[Integrate 1] Generalized shear = {format_formula(-generalized_shear)}")
    print(f"[Integrate 1] Regular V(x) [N] = {format_formula(shear)}")
    print(f"[Integrate 2] M(x) [N·m] = {format_formula(moment)}")
    print(f"[Integrate 3] theta(x) [rad] = {format_formula(theta)}")
    print(f"[Integrate 4] y(x) [mm] = {format_formula(y_mm)}")

    equations = [value_at(shear, length), value_at(moment, length)]
    for (kind, position), prescribed in conditions.items():
        field = y_mm if kind == 'dirichlet' else theta
        equations.append(value_at(field, position) - prescribed)

    unknowns = (*reaction_symbols.values(), rotation, displacement)
    solution_set = sp.linsolve(equations, unknowns)
    if not solution_set:
        print("[Unsolved] The prescribed constraints are inconsistent.")
        raise ValueError("The prescribed constraints are inconsistent.")
    solution = next(iter(solution_set))
    if any(value.free_symbols for value in solution):
        print("[Unsolved] The constraints do not prevent rigid body motion.")
        raise ValueError("The constraints do not prevent rigid body motion.")

    substitutions = dict(zip(unknowns, solution))
    fields = tuple(sp.expand(field.xreplace(substitutions))
                   for field in (w, shear, moment, theta, y_mm))
    reactions = {key: substitutions[symbol] for key, symbol in reaction_symbols.items()}
    for (kind, position), value in reactions.items():
        label, unit = ('Ry', 'N') if kind == 'dirichlet' else ('RM', 'N·m')
        print(f"[Solved] {label} at x = {format_formula(position)} m: {format_formula(value)} {unit}")
    print(f"[Solved] C_theta = {format_formula(substitutions[rotation])}, C_y = {format_formula(substitutions[displacement])}")
    for label, field in zip(
        ('w(x) [N/m]', 'V(x) [N]', 'M(x) [N·m]', 'theta(x) [rad]', 'y(x) [mm]'), fields
    ):
        print(f"[Solved] {label} = {format_formula(-field if label == 'w(x) [N/m]' else field)}")
    return fields, reactions, sorted(knots)


class BeamInteractiveSolver:
    """Original SymPy based calculation engine for simple loads."""
    def __init__(self):
        # 기본 물성: L [m], E [GPa], I [mm^4]
        self.L = 5.7
        self.E_GPa = 200.0
        self.I_mm4 = 300.0e6
        self.EI = self._compute_EI(self.E_GPa, self.I_mm4)
        self.n_elem = 200

        # BC: {'type': 'dirichlet' | 'neumann', 'x': float, 'val': float}
        #   - dirichlet일 때 'val'은 [mm] 단위
        #   - neumann일 때 'val'은 기울기 theta = dy/dx [rad] 단위
        self.bcs = []
        self.loads = []
        self.reactions = {}

        self.bc_type = 'dirichlet'
        self.load_type = 'point_force'

        self.x_grid = None
        self.w_arr = None
        self.V_arr = None
        self.M_arr = None
        self.theta_arr = None
        self.y_arr = None  # [mm] 단위로 저장

        self.advanced_mode = False
        self.vector_coordinates = 'xy'
        self._setup_figure()
        self._setup_widgets()
        self._layout_figure()
        self.fig.canvas.mpl_connect('resize_event', self._layout_figure)
        self.fig.canvas.mpl_connect('button_press_event', self._on_result_click)
        self.solve_and_update()
        plt.show()

    @staticmethod
    def _compute_EI(E_GPa, I_mm4):
        return (E_GPa * 1e9) * (I_mm4 * 1e-12)

    def _setup_figure(self):
        self.fig = plt.figure(figsize=(14.5, 9), facecolor='#f5f7fa')
        title = "Beam Solver — simple"
        self.fig.canvas.manager.set_window_title(title)
        self.heading = self.fig.text(0, 0, title, fontsize=15, weight='bold',
                                     color='#172b43', va='top')
        self.status_message = "Ready (L [m], E [GPa], I [mm^4], y [mm], θ [rad])"
        self.status_text = self.fig.text(
            0, 0, '', va='bottom', fontsize=9, color='#204970',
            bbox=dict(boxstyle='round,pad=0.35', facecolor='#e9f1f9', edgecolor='none')
        )

        self.model_axes = []
        self.model_headings = []
        self.ax_beam = self._model_axes((24, 374, 312, 145))
        self.ax_w = self.fig.add_axes([0, 0, 1, 1])
        self.ax_V = self.fig.add_axes([0, 0, 1, 1], sharex=self.ax_w)
        self.ax_M = self.fig.add_axes([0, 0, 1, 1], sharex=self.ax_w)
        self.ax_theta = self.fig.add_axes([0, 0, 1, 1], sharex=self.ax_w)
        self.ax_y = self.fig.add_axes([0, 0, 1, 1], sharex=self.ax_w)
        self.result_axes = [
            (self.ax_w, "Distributed Load w(x) [N/m] (Downward +)", "w"),
            (self.ax_V, "Shear Force V(x) [N] (dV/dx = -w)", "V"),
            (self.ax_M, "Bending Moment M(x) [N·m]", "M"),
            (self.ax_theta, "Slope θ(x) = y'(x) [rad]", "θ"),
            (self.ax_y, "Deflection y(x) [mm]", "y [mm]"),
        ]
        self.active_view = 'model'

    def _model_axes(self, bounds):
        ax = self.fig.add_axes([0, 0, 1, 1])
        self.model_axes.append((ax, bounds))
        return ax

    def _setup_widgets(self):
        def heading(y, title):
            text = self.fig.text(0, 0, title, fontsize=10, weight='bold',
                                 color='#172b43', va='bottom')
            self.model_headings.append((text, y))
            return text

        def field(bounds, label, initial):
            ax = self._model_axes(bounds)
            ax.set_title(label, loc='center', fontsize=8, pad=3, color='#334960')
            widget = TextBox(ax, '', initial=initial, color='white', hovercolor='#eaf2fb')
            widget.text_disp.set_fontsize(9)
            for spine in ax.spines.values():
                spine.set_color('#aab9cb')
            return widget

        def button(ax, label, callback, primary=False):
            color, hover = ('#245888', '#19426a') if primary else ('#e2e9f1', '#ccd9e8')
            widget = Button(ax, label, color=color, hovercolor=hover)
            widget.label.set(fontsize=8.5, color='white' if primary else '#172b43')
            widget.on_clicked(callback)
            for spine in ax.spines.values():
                spine.set_visible(False)
            return widget

        def radio(bounds, labels, callback, **kwargs):
            ax = self._model_axes(bounds)
            ax.set_facecolor('#f5f7fa')
            for spine in ax.spines.values():
                spine.set_visible(False)
            widget = RadioButtons(ax, labels, activecolor='#245888', **kwargs)
            for label in widget.labels:
                label.set(fontsize=8.5, color='#172b43')
            widget.on_clicked(callback)
            return widget

        heading(327, 'Geometry & material')
        self.btn_advanced = button(self.fig.add_axes([0, 0, 1, 1]),
                                   'advanced', self.on_toggle_advanced)
        self.tb_length = field((0, 275, 72, 25), 'L [m]', f'{self.L:g}')
        self.tb_e = field((82, 275, 72, 25), 'E [GPa]', '200.0')
        self.tb_i = field((164, 275, 83, 25), 'I [mm^4]', '300e6')
        self.btn_set_len = button(self._model_axes((257, 275, 103, 25)),
                                  'Apply L/E/I', self.on_apply_props, primary=True)

        heading(246, 'Boundary conditions')
        self.radio_bc = radio(
            (0, 156, 121, 72),
            ('Dirichlet: y [mm]', "Neumann: y' [rad]"),
            self.on_bc_radio
        )
        self.tb_bc_x = field((128, 198, 55, 25), 'x', '0.0')
        self.tb_bc_val = field((193, 198, 54, 25), 'y', '0.0')
        self.btn_add_bc = button(self._model_axes((257, 198, 103, 25)),
                                 'Add BC', self.on_add_bc, primary=True)
        self.btn_undo_bc = button(self._model_axes((257, 156, 49, 25)),
                                  'Undo', self.on_undo_bc)
        self.btn_clr_bc = button(self._model_axes((311, 156, 49, 25)),
                                 'Clear', self.on_clear_bc)

        self.load_heading = heading(126, 'Loads (Upward +, CCW +)')
        self.radio_load = radio(
            (0, 41, 121, 78),
            ('Point Force P', 'Moment M0', 'Dist. Load w', 'Varying w1 → w2'),
            self.on_load_radio
        )
        self.tb_ld_x1 = field((128, 82, 55, 25), 'x', '0.0')
        self.tb_ld_x2 = field((193, 82, 54, 25), 'x2', f'{self.L:g}')
        self.tb_ld_val = field((128, 41, 55, 25), 'P', '0.0')
        self.tb_ld_w2 = field((193, 41, 54, 25), 'w2', '100.0')
        self.btn_add_ld = button(self._model_axes((257, 82, 103, 25)),
                                 'Add Load', self.on_add_load, primary=True)
        self.btn_undo_ld = button(self._model_axes((257, 41, 49, 25)),
                                  'Undo', self.on_undo_load)
        self.btn_clr_ld = button(self._model_axes((311, 41, 49, 25)),
                                 'Clear', self.on_clear_load)

        # Blitting can draw the radio circles even when their axes are hidden.
        self.radio_vector_coordinates = radio(
            (128, 39, 124, 40), ('x, y', 'r, θ'), self.on_vector_coordinates,
            useblit=False
        )
        self.tb_vector_position = field((128, 82, 40, 25), 'x [m]', '2.5')
        self.tb_vector_fx = field((170, 82, 40, 25), 'Fx [N]', '0')
        self.tb_vector_fy = field((212, 82, 40, 25), 'Fy [N]', '1000')
        self.tb_vector_magnitude = field((170, 82, 40, 25), 'r [N]', '1000')
        self.tb_vector_angle = field((212, 82, 40, 25), 'θ [deg]', '90')
        self.advanced_axes = [self.radio_vector_coordinates.ax, self.tb_vector_position.ax,
                              self.tb_vector_fx.ax, self.tb_vector_fy.ax,
                              self.tb_vector_magnitude.ax, self.tb_vector_angle.ax]
        self.btn_reset = button(self._model_axes((0, 0, 155, 25)),
                                'Reset BCs & Loads', self.on_reset_all)
        self.btn_export = button(self._model_axes((165, 0, 92, 25)),
                                 'Export JPG ZIP', self.on_export_zip)
        self.btn_export_csv = button(self._model_axes((267, 0, 93, 25)),
                                     'Export CSV ZIP', self.on_export_csv_zip)

        probe_ax = self.fig.add_axes([0, 0, 1, 1])
        self.tb_probe = TextBox(probe_ax, 'x [m]  ', color='white')
        self.tb_probe.label.set_fontsize(8)
        self.tb_probe.text_disp.set_fontsize(9)
        self.tb_probe.on_submit(self._update_probe)
        self.probe_text = self.fig.text(0, 0, '', fontsize=8, va='center', color='#172b43')
        self.probe_value = ''

        self.view_buttons = {
            view: button(self.fig.add_axes([0, 0, 1, 1]), view.title(),
                         lambda event, view=view: self._select_view(view))
            for view in ('model', 'results')
        }

    def _select_view(self, view):
        self.active_view = view
        self._layout_figure()

    def _layout_figure(self, _event=None):
        # Work in points so spacing stays consistent on high DPI displays.
        width, height = self.fig.get_size_inches() * 72
        margin = min(24, width * 0.05)
        content_width = width - 2 * margin
        compact = content_width < 740
        show_model = not compact or self.active_view == 'model'
        show_results = not compact or self.active_view == 'results'

        self.heading.set_position((margin / width, 1 - 15 / height))
        status = fill(f"Status: {self.status_message}", width=max(15, int(content_width / 5.4)))
        self.status_text.set_text(status)
        self.status_text.set_position((margin / width, 11 / height))
        bottom = 32 + 12 * status.count('\n')
        top = height - (78 if compact else 48)
        vector_space = 0
        row_scale = max(1, top - bottom) / (540 + vector_space)

        def place(ax, x, y, w, h):
            ax.set_position([x / width, y / height, w / width, h / height])

        renderer = self.fig.canvas.get_renderer()
        button_left = self.heading.get_window_extent(renderer).x1 / renderer.points_to_pixels(1) + 12
        place(self.btn_advanced.ax, min(button_left, width - margin - 80), height - 36, 80, 22)

        for index, (view, button) in enumerate(self.view_buttons.items()):
            tab_width = min(88, (content_width - 8) / 2)
            place(button.ax, margin + index * (tab_width + 8), height - 65, tab_width, 22)
            active = view == self.active_view
            button.color = '#245888' if active else '#e2e9f1'
            button.hovercolor = '#19426a' if active else '#ccd9e8'
            button.ax.set_facecolor(button.color)
            button.label.set_color('white' if active else '#172b43')
            button.ax.set_visible(compact)
            button.set_active(compact)

        model_width = min(content_width, 450) if compact else min(450, content_width * 0.44)
        model_left = (width - model_width) / 2 if compact else margin
        model_scale = model_width / 360
        for ax, (x, y, w, h) in self.model_axes:
            if y > 0 and ax not in self.advanced_axes:
                y += vector_space
            place(ax, model_left + x * model_scale, bottom + y * row_scale,
                  w * model_scale, h * row_scale)
            ax.set_visible(show_model and (self.advanced_mode or ax not in self.advanced_axes))
        for heading, y in self.model_headings:
            heading.set_position((model_left / width, (bottom + y * row_scale) / height))
            heading.set_visible(show_model)
        # In vector mode, reuse the Loads row for the coordinate and component fields.
        for ax, x, y, w, h in (
            (self.radio_vector_coordinates.ax, 128, 39, 124, 40),
            (self.tb_vector_position.ax, 128, 82, 40, 25),
            (self.tb_vector_fx.ax, 170, 82, 40, 25),
            (self.tb_vector_fy.ax, 212, 82, 40, 25),
            (self.tb_vector_magnitude.ax, 170, 82, 40, 25),
            (self.tb_vector_angle.ax, 212, 82, 40, 25),
        ):
            place(ax, model_left + x * model_scale, bottom + y * row_scale,
                  w * model_scale, h * row_scale)
        self._update_load_fields()
        for widget in (self.tb_length, self.tb_e, self.tb_i, self.tb_bc_x, self.tb_bc_val,
                       self.tb_ld_x1, self.tb_ld_x2, self.tb_ld_val, self.tb_ld_w2,
                       self.tb_vector_position, self.tb_vector_fx, self.tb_vector_fy,
                       self.tb_vector_magnitude, self.tb_vector_angle):
            if not widget.ax.get_visible() and widget.capturekeystrokes:
                widget.stop_typing()

        gutter = min(63, content_width * 0.18)
        chart_left = margin + gutter if compact else model_left + model_width + gutter + 20
        chart_width = width - margin - chart_left
        place(self.tb_probe.ax, chart_left, bottom + 3, min(64, chart_width * 0.23), 22)
        self.probe_text.set_position(
            ((chart_left + min(64, chart_width * 0.23) + 9) / width, (bottom + 14) / height)
        )
        self.probe_text.set_wrap(True)
        self.probe_text.set_visible(show_results)
        self.tb_probe.ax.set_visible(show_results)
        if not show_results and self.tb_probe.capturekeystrokes:
            self.tb_probe.stop_typing()

        result_scale = max(1, top - bottom - 31) / 540
        for index, (ax, _, _) in enumerate(reversed(self.result_axes)):
            place(ax, chart_left, bottom + (index * 101 + 34) * result_scale + 31,
                  chart_width, 73 * result_scale)
            ax.set_visible(show_results)

        update_formula_titles(self)
        self.fig.canvas.draw_idle()

    def _update_load_fields(self):
        vector_mode = self.load_type == 'vector_force'
        show_regular = self.ax_beam.get_visible() and not vector_mode
        distributed = self.load_type in ('dist_load', 'varying_dist')
        varying = self.load_type == 'varying_dist'
        self.load_heading.set_text(
            'Loads (Distributed input: Downward +)' if distributed
            else 'Loads (Upward +, CCW +)'
        )
        labels = {'point_force': 'P', 'moment': 'M0', 'dist_load': 'w', 'varying_dist': 'w1'}
        self.tb_ld_x1.ax.title.set_text('x1' if distributed else 'x')
        if not vector_mode:
            self.tb_ld_val.ax.title.set_text(labels[self.load_type])
        for widget, relevant in ((self.tb_ld_x1, True), (self.tb_ld_val, True),
                                 (self.tb_ld_x2, distributed), (self.tb_ld_w2, varying)):
            visible = show_regular and relevant
            widget.ax.set_visible(visible)
            widget.active = visible
            if not visible and widget.capturekeystrokes:
                widget.stop_typing()
        self.btn_add_ld.label.set_text('Add Vector' if vector_mode else 'Add Load')
        self._update_vector_fields()

    def on_toggle_advanced(self, event):
        self.advanced_mode = not self.advanced_mode
        mode = 'advanced' if self.advanced_mode else 'simple'
        title = f'Beam Solver — {mode}'
        self.heading.set_text(title)
        self.fig.canvas.manager.set_window_title(title)
        self.active_view = 'model'
        self.btn_advanced.label.set_text('simple' if self.advanced_mode else 'advanced')
        self._rebuild_load_radio()
        if not self.advanced_mode and self.load_type == 'vector_force':
            self.load_type = 'point_force'
        self._layout_figure()

    def _rebuild_load_radio(self):
        old = self.radio_load
        bounds = next(bounds for ax, bounds in self.model_axes if ax is old.ax)
        self.model_axes = [(ax, item_bounds) for ax, item_bounds in self.model_axes if ax is not old.ax]
        old.disconnect_events()
        old.ax.remove()
        if self.advanced_mode:
            bounds = (bounds[0], 29, bounds[2], 90)
        labels = ['Point Force P', 'Moment M0', 'Dist. Load w', 'Varying w1 → w2']
        if self.advanced_mode:
            labels.append('Vector Point Force')
        ax = self._model_axes(bounds)
        ax.set_facecolor('#f5f7fa')
        for spine in ax.spines.values():
            spine.set_visible(False)
        self.radio_load = RadioButtons(ax, labels, activecolor='#245888')
        for label in self.radio_load.labels:
            label.set(fontsize=8.5, color='#172b43')
        self.radio_load.on_clicked(self.on_load_radio)
        active_label = {
            'point_force': 'Point Force P', 'moment': 'Moment M0',
            'dist_load': 'Dist. Load w', 'varying_dist': 'Varying w1 → w2',
            'vector_force': 'Vector Point Force'
        }[self.load_type]
        self.radio_load.set_active(labels.index(active_label) if active_label in labels else 0)

    def on_vector_coordinates(self, label):
        self.vector_coordinates = 'xy' if label == 'x, y' else 'polar'
        self._update_vector_fields()
        self.fig.canvas.draw_idle()

    def _update_vector_fields(self):
        show_panel = self.advanced_mode and self.load_type == 'vector_force' and self.ax_beam.get_visible()
        xy = self.vector_coordinates == 'xy'
        # Hidden TextBoxes can still intercept clicks in overlapping fields.
        for widget, show in ((self.tb_vector_position, True),
                             (self.tb_vector_fx, xy), (self.tb_vector_fy, xy),
                             (self.tb_vector_magnitude, not xy),
                             (self.tb_vector_angle, not xy)):
            visible = show_panel and show
            widget.ax.set_visible(visible)
            widget.active = visible
            if not visible and widget.capturekeystrokes:
                widget.stop_typing()
        self.radio_vector_coordinates.ax.set_visible(show_panel)
        self.radio_vector_coordinates.active = show_panel

    def _read_vector_components(self):
        try:
            position = float(self.tb_vector_position.text)
            if self.vector_coordinates == 'xy':
                fx, fy = float(self.tb_vector_fx.text), float(self.tb_vector_fy.text)
            else:
                magnitude = float(self.tb_vector_magnitude.text)
                angle_deg = float(self.tb_vector_angle.text)
                if not math.isfinite(magnitude) or magnitude < 0 or not math.isfinite(angle_deg):
                    raise ValueError('Enter a finite, nonnegative magnitude and a finite angle.')
                angle_deg %= 360
                cardinal = {0: (1, 0), 90: (0, 1), 180: (-1, 0), 270: (0, -1)}
                if angle_deg in cardinal:
                    cos_angle, sin_angle = cardinal[angle_deg]
                else:
                    angle = math.radians(angle_deg)
                    cos_angle, sin_angle = math.cos(angle), math.sin(angle)
                fx, fy = magnitude * cos_angle, magnitude * sin_angle
            return position, fx, fy
        except ValueError:
            raise

    # =========================================================================
    # UI 콜백 핸들러
    # =========================================================================
    def _set_status(self, msg, is_error=False):
        self.status_message = msg
        if is_error:
            self.status_text.set_color('#9c0006')
            self.status_text.get_bbox_patch().set_facecolor('#ffc7ce')
            self.status_text.get_bbox_patch().set_edgecolor('#9c0006')
        else:
            self.status_text.set_color('#1f4e78')
            self.status_text.get_bbox_patch().set_facecolor('#eef4fa')
            self.status_text.get_bbox_patch().set_edgecolor('#b8cce4')
        self._layout_figure()

    def on_apply_props(self, event):
        try:
            new_L = float(self.tb_length.text)
            new_E = float(self.tb_e.text)
            new_I = float(self.tb_i.text)
            if not all(math.isfinite(value) and value > 0 for value in (new_L, new_E, new_I)):
                raise ValueError("L, E, and I must be positive.")
            self.L = new_L
            self.E_GPa = new_E
            self.I_mm4 = new_I
            self.EI = self._compute_EI(self.E_GPa, self.I_mm4)

            self.bcs = [bc for bc in self.bcs if 0.0 <= bc['x'] <= self.L]
            self.loads = [
                ld for ld in self.loads
                if (ld['type'] in ('point_force', 'vector_force', 'moment') and 0.0 <= ld['x1'] <= self.L)
                or (ld['type'] in ('dist_load', 'varying_dist') and 0.0 <= ld['x1'] < ld['x2'] <= self.L)
            ]
            self._set_status(f"Updated: L={self.L}m, E={self.E_GPa}GPa, I={self.I_mm4:.3g}mm^4 (EI={self.EI:.4g} N·m^2)")
            self.solve_and_update()
        except ValueError as e:
            self._set_status(f"Invalid L/E/I input: {e}", is_error=True)

    def on_bc_radio(self, label):
        self.bc_type = 'dirichlet' if label.startswith('Dirichlet') else 'neumann'
        self.tb_bc_val.ax.title.set_text('y' if self.bc_type == 'dirichlet' else "y'")
        self.fig.canvas.draw_idle()

    def on_add_bc(self, event):
        try:
            x_val = float(self.tb_bc_x.text)
            bc_val = float(self.tb_bc_val.text)
            if not math.isfinite(bc_val):
                raise ValueError('Boundary value must be finite.')
            if not (0.0 <= x_val <= self.L):
                raise ValueError(f"x must be within [0, {self.L}].")

            self.bcs = [
                bc for bc in self.bcs
                if not (bc['type'] == self.bc_type and abs(bc['x'] - x_val) < 1e-6)
            ]
            self.bcs.append({'type': self.bc_type, 'x': x_val, 'val': bc_val})
            unit_str = "mm" if self.bc_type == 'dirichlet' else "rad"
            self._set_status(f"Added {self.bc_type} BC at x={x_val}m, val={bc_val} {unit_str}")
            self.solve_and_update()
        except ValueError as e:
            self._set_status(f"BC Input Error: {e}", is_error=True)

    def on_undo_bc(self, event):
        if not self.bcs:
            self._set_status("No boundary conditions to undo.", is_error=True)
            return
        removed = self.bcs.pop()
        self._set_status(f"Removed last BC: {removed['type']} at x={removed['x']}")
        self.solve_and_update()

    def on_clear_bc(self, event):
        self.bcs.clear()
        self._set_status("All boundary conditions cleared.")
        self.solve_and_update()

    def on_load_radio(self, label):
        if label.startswith('Point'):
            self.load_type = 'point_force'
        elif label.startswith('Moment'):
            self.load_type = 'moment'
        elif label.startswith('Dist.'):
            self.load_type = 'dist_load'
        elif label.startswith('Vector'):
            self.load_type = 'vector_force'
        else:
            self.load_type = 'varying_dist'
        self._update_load_fields()
        self.fig.canvas.draw_idle()

    def on_add_load(self, event):
        try:
            if self.load_type == 'vector_force':
                position, fx, fy = self._read_vector_components()
                self.add_vector_load(position, fx, fy)
                return

            x1 = float(self.tb_ld_x1.text)
            val1 = float(self.tb_ld_val.text)
            if not math.isfinite(val1):
                raise ValueError('Load must be finite.')

            # Distributed inputs are downward-positive. The solver and plots use upward-positive values.
            if self.load_type == 'varying_dist':
                x2 = float(self.tb_ld_x2.text)
                w2 = float(self.tb_ld_w2.text)
                if not math.isfinite(w2):
                    raise ValueError('w2 must be finite.')
                if not (0.0 <= x1 < x2 <= self.L):
                    raise ValueError(f"Need 0 <= x1 < x2 <= {self.L}.")
                self.loads.append({
                    'type': 'varying_dist', 'x1': x1, 'x2': x2,
                    'w1': -val1, 'w2': -w2, 'val': -val1
                })
                self._set_status(f"Added Varying Load w: {val1} -> {w2} N/m on [{x1}, {x2}]")

            elif self.load_type == 'dist_load':
                x2 = float(self.tb_ld_x2.text)
                if not (0.0 <= x1 < x2 <= self.L):
                    raise ValueError(f"For dist. load, need 0 <= x1 < x2 <= {self.L}.")
                self.loads.append({
                    'type': 'dist_load', 'x1': x1, 'x2': x2,
                    'w1': -val1, 'w2': -val1, 'val': -val1
                })
                self._set_status(f"Added Dist. Load w={val1} N/m on [{x1}, {x2}]")

            else:
                if not (0.0 <= x1 <= self.L):
                    raise ValueError(f"x1 must be within [0, {self.L}].")
                self.loads.append({
                    'type': self.load_type, 'x1': x1, 'x2': x1,
                    'w1': 0.0, 'w2': 0.0, 'val': val1
                })
                self._set_status(f"Added {self.load_type} = {val1} at x={x1}")

            self.solve_and_update()
        except ValueError as e:
            self._set_status(f"Load Input Error: {e}", is_error=True)

    def on_undo_load(self, event):
        if not self.loads:
            self._set_status("No external forces to undo.", is_error=True)
            return
        removed = self.loads.pop()
        self._set_status(f"Removed last load: {removed['type']} at x={removed['x1']}")
        self.solve_and_update()

    def on_clear_load(self, event):
        self.loads.clear()
        self._set_status("All external forces cleared.")
        self.solve_and_update()

    def on_reset_all(self, event):
        self.bcs.clear()
        self.loads.clear()
        self._set_status("Reset all BCs and Loads.")
        self.solve_and_update()

    # =========================================================================
    # SymPy 해석 결과를 기존 화면의 데이터 형식에 연결
    # =========================================================================
    def add_vector_load(self, position, fx, fy):
        raise ValueError('Vector loads require AdvancedBeamInteractiveSolver.')

    def _bending_loads(self):
        return self.loads

    def solve_beam(self):
        self.reactions.clear()
        self.analytic_fields = None
        try:
            fields, reactions, knots = solve_analytic(
                self.L, self.E_GPa, self.I_mm4, self.bcs, self._bending_loads()
            )
        except (ValueError, TypeError, ZeroDivisionError) as error:
            self.x_grid = np.linspace(0, self.L, self.n_elem + 1)
            self.w_arr, self.V_arr, self.M_arr, self.theta_arr, self.y_arr = (
                np.zeros_like(self.x_grid) for _ in range(5)
            )
            return False, str(error)

        self.analytic_fields = fields
        self.analytic_knots = dict(zip(map(float, knots), knots))
        self.horizontal_reactions = {}
        vector_loads = [load for load in self.loads if load['type'] == 'vector_force']
        if any(abs(float(load.get('fx', 0))) > 1e-12 for load in vector_loads):
            axial_supports = sorted({float(bc['x']) for bc in self.bcs
                                     if bc['type'] == 'dirichlet'})
            if axial_supports:
                self.horizontal_reactions[axial_supports[0]] = -sum(
                    float(load.get('fx', 0)) for load in vector_loads
                )
        for (kind, position), value in reactions.items():
            entry = self.reactions.setdefault(float(position), {'Ry': None, 'RM': None})
            entry['Ry' if kind == 'dirichlet' else 'RM'] = float(value)

        length = knots[-1]
        samples = sorted(set(knots) | {length * i / self.n_elem for i in range(self.n_elem + 1)})
        positions = [(p, side) for p in samples for side in self._sample_sides(p, length, knots)]
        self.x_grid = np.array([float(p) for p, _ in positions])
        self.w_arr, self.V_arr, self.M_arr, self.theta_arr, self.y_arr = (
            np.array([float(value_at(field, p, side)) for p, side in positions])
            for field in fields
        )
        return True, "Solved with SymPy singularity functions."

    @staticmethod
    def _sample_sides(position, length, knots):
        if position == length:
            return ('left',)
        if position != 0 and position in knots:
            return ('left', 'right')
        return ('right',)

    # =========================================================================
    # 그래프 및 보 도식화 렌더링
    # =========================================================================
    def solve_and_update(self):
        ok, msg = self.solve_beam()
        self.solution_available = ok
        if not ok and (len(self.bcs) > 0 or len(self.loads) > 0):
            self._set_status(msg, is_error=True)

        draw_beam_schematic(self)
        printer = TerminalBeamFormulaPrinter()
        self.formula_titles = tuple(
            printer.doprint(-field if index == 0 else field)
            for index, field in enumerate(self.analytic_fields)
        ) if self.analytic_fields is not None else ()
        draw_result_plots(self)
        self._update_probe(self.probe_value)

    def _on_result_click(self, event):
        if event.button != 1 or event.xdata is None:
            return
        if not any(event.inaxes is ax and ax.get_visible() for ax, _, _ in self.result_axes):
            return
        toolbar = self.fig.canvas.toolbar
        if toolbar is not None and toolbar.mode:
            return
        if 0 <= event.xdata <= self.L:
            value = f'{event.xdata:.8g}'
            if float(value) > self.L:
                value = str(event.xdata)
            self.tb_probe.set_val(value)

    def _update_probe(self, value):
        self.probe_value = value
        probe_x = None
        if not value.strip():
            message = 'Enter a position and press Enter'
        else:
            try:
                x = float(value)
            except ValueError:
                x = float('nan')
            if not 0 <= x <= self.L:
                message = f'Enter x between 0 and {self.L:g} m'
            else:
                probe_x = x
        if probe_x is not None:
            if not self.solution_available:
                message = 'Solve the beam to see values'
            else:
                position = self.analytic_knots.get(x, sp.Rational(str(x)))
                length = sp.Rational(str(self.L))
                sides = self._sample_sides(position, length, self.analytic_knots.values())
                readings = []
                for field, (label, unit) in zip(self.analytic_fields[1:], (
                    ('V', 'N'), ('M', 'N·m'), ('θ', 'rad'), ('y', 'mm'),
                )):
                    values = [value_at(field, position, side) for side in sides]
                    if len(values) == 2 and values[0] == values[1]:
                        values.pop()
                    numbers = ' → '.join(f'{float(v):.5g}' for v in values)
                    readings.append(f'{label} {numbers} {unit}')
                message = '   '.join(readings[:2]) + '\n' + '   '.join(readings[2:])
        for guide in self.probe_guides:
            guide.set_visible(probe_x is not None)
            if probe_x is not None:
                guide.set_xdata([probe_x, probe_x])
        self.probe_text.set_text(message)
        self.fig.canvas.draw_idle()

    # =========================================================================
    # 해석 결과를 JPG 또는 CSV로 ZIP에 내보내기
    # =========================================================================
    def on_export_zip(self, event):
        try:
            filename = export_jpg_zip(self)
            self._set_status(f"Exported JPG ZIP to '{os.path.abspath(filename)}'")
        except Exception as error:
            self._set_status(f"Export failed: {error}", is_error=True)

    def on_export_csv_zip(self, event):
        try:
            filename = export_csv_zip(self)
            self._set_status(f"Exported CSV ZIP to '{os.path.abspath(filename)}'")
        except Exception as error:
            self._set_status(f"CSV export failed: {error}", is_error=True)


class AdvancedBeamInteractiveSolver(BeamInteractiveSolver):
    """Adds vector point loads while reusing the original solver mechanism."""

    def add_vector_load(self, position, fx, fy):
        position, fx, fy = map(float, (position, fx, fy))
        if not math.isfinite(fx) or not math.isfinite(fy):
            raise ValueError('Force components must be finite.')
        if not 0 <= position <= self.L:
            raise ValueError(f'Position must be within [0, {self.L}].')
        self.loads.append({'type': 'vector_force', 'x1': position, 'x2': position,
                           'val': fy, 'fx': fx, 'fy': fy})
        has_horizontal_load = any(
            load['type'] == 'vector_force' and abs(float(load.get('fx', 0))) > 1e-12
            for load in self.loads
        )
        fixed_positions = sorted({float(bc['x']) for bc in self.bcs
                                  if bc['type'] == 'dirichlet'})
        self.horizontal_reactions = {}
        if has_horizontal_load and fixed_positions:
            total_fx = sum(float(load.get('fx', 0)) for load in self.loads
                           if load['type'] == 'vector_force')
            self.horizontal_reactions[fixed_positions[0]] = -total_fx
        self._set_status(f'Added vector at x={position:g} m: Fx={fx:.5g} N, Fy={fy:.5g} N')
        self.solve_and_update()

    def _bending_loads(self):
        return [
            {**load, 'type': 'point_force', 'val': load['fy']}
            if load['type'] == 'vector_force' else load
            for load in super()._bending_loads()
        ]

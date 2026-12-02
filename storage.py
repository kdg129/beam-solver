"""Persistence and ZIP export helpers for the beam calculation results."""

import datetime
import zipfile
from io import BytesIO, StringIO

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def export_jpg_zip(solver):
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f'beam_analytic_{timestamp}.zip'
    targets = [
        ('0_beam_schematic.jpg', None, 'Beam Schematic', ''),
        ('1_distributed_load_w.jpg', solver.w_arr, 'Distributed Load w(x) [N/m]', 'w [N/m]'),
        ('2_shear_force_V.jpg', solver.V_arr, 'Shear Force V(x) [N]', 'V [N]'),
        ('3_bending_moment_M.jpg', solver.M_arr, 'Bending Moment M(x) [N·m]', 'M [N·m]'),
        ('4_slope_theta.jpg', solver.theta_arr, 'Slope theta(x) [rad]', 'theta [rad]'),
        ('5_deflection_y.jpg', solver.y_arr, 'Deflection y(x) [mm]', 'y [mm]'),
    ]
    colors = ['#1f3864', '#0070c0', '#c00000', '#7030a0', '#008000', '#ed7d31']
    images = {}
    for (path, values, title, ylabel), color in zip(targets, colors):
        buffer = BytesIO()
        if values is None:
            bbox = solver.ax_beam.get_tightbbox(solver.fig.canvas.get_renderer())
            bbox = bbox.transformed(solver.fig.dpi_scale_trans.inverted()).padded(0.15)
            solver.fig.savefig(buffer, format='jpg', dpi=150, bbox_inches=bbox)
        else:
            fig = Figure(figsize=(8, 4.5), dpi=150)
            FigureCanvasAgg(fig)
            ax = fig.add_subplot()
            ax.axhline(0, color='black', linewidth=0.9, alpha=0.6)
            ax.plot(solver.x_grid, values, color=color, linewidth=2)
            ax.fill_between(solver.x_grid, 0, values, color=color, alpha=0.15)
            ax.set_title(f'{title} (L={solver.L}m, E={solver.E_GPa}GPa, I={solver.I_mm4:.3g}mm^4)')
            ax.set_xlabel('Position x [m]')
            ax.set_ylabel(ylabel)
            ax.set_xlim(0, solver.L)
            if np.max(np.abs(values)) == 0:
                ax.set_ylim(-1, 1)
            ax.grid(True, linestyle=':', alpha=0.7)
            fig.tight_layout()
            fig.savefig(buffer, format='jpg', dpi=150)
        images[path] = buffer.getvalue()
    with zipfile.ZipFile(filename, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path, image in images.items():
            archive.writestr(path, image)
    return filename


def export_csv_zip(solver):
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f'beam_analytic_csv_{timestamp}.zip'
    data = np.column_stack((solver.x_grid, solver.w_arr, solver.V_arr,
                            solver.M_arr, solver.theta_arr, solver.y_arr))
    buffer = StringIO()
    np.savetxt(buffer, data, fmt='%.17g', delimiter=',',
               header='x [m],w [N/m],V [N],M [N·m],theta [rad],y [mm]', comments='')
    with zipfile.ZipFile(filename, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('beam_results.csv', buffer.getvalue().encode('utf-8-sig'))
    return filename

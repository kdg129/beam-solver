# Beam solver

Run `python starter.py` from this directory. The window starts in **simple** mode; use the **advanced** button to add **Vector Point Force** to the Loads choices. Select `(Fx, Fy)` or magnitude `r` and angle `θ` (degrees), enter the beam position `x`, then use the same **Add Load**, **Undo**, and **Clear** buttons as the other loads.

The original SymPy singularity-function calculation remains the base class. The advanced subclass maps `Fy` into that same bending calculation and retains/displays `Fx` in the load record and beam schematic. Horizontal equilibrium displays the resultant `Rx` at the first Dirichlet support; axial deformation is not modeled.

- `calculation.py`: calculation engine, input UI, and orchestration
- `output.py`: beam schematic and result-plot rendering
- `storage.py`: JPG and CSV ZIP export
- `starter.py`: startup entry point

Required: NumPy, SymPy, and Matplotlib.

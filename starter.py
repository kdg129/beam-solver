"""Run the beam solver starting with its simple input panel."""

if __package__:
    from .calculation import AdvancedBeamInteractiveSolver
else:
    from calculation import AdvancedBeamInteractiveSolver


if __name__ == '__main__':
    AdvancedBeamInteractiveSolver()

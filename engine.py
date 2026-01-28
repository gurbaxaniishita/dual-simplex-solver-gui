import numpy as np


class DualSimplexSolver:
    def __init__(self, initial_tableau):
        # The tableau should be a 2D numpy array
        self.tableau = np.array(initial_tableau, dtype=float)
        self.history = []  # Stores snapshots of each tableau
        self.history.append(self.tableau.copy())

    def get_pivot_row(self):
        # Find the most negative RHS value (ignoring the objective row at index 0)
        rhs_column = self.tableau[1:, -1]
        if np.all(rhs_column >= 0):
            return None
        return np.argmin(rhs_column) + 1

    def get_pivot_col(self, pivot_row):
        # Ratio test: Objective Row / Pivot Row for negative entries in Pivot Row
        obj_row = self.tableau[0, :-1]
        row_values = self.tableau[pivot_row, :-1]

        ratios = []
        for i in range(len(row_values)):
            if row_values[i] < 0:
                ratios.append(abs(obj_row[i] / row_values[i]))
            else:
                ratios.append(np.inf)

        if np.all(np.isinf(ratios)):
            return None  # Problem is Infeasible
        return np.argmin(ratios)

    def apply_pivot(self, r, c):
        # Make pivot element 1
        self.tableau[r] /= self.tableau[r, c]

        # Make other entries in column c zero
        for i in range(len(self.tableau)):
            if i != r:
                self.tableau[i] -= self.tableau[i, c] * self.tableau[r]

        self.history.append(self.tableau.copy())

    def solve(self):
        while True:
            r = self.get_pivot_row()
            if r is None: break  # Optimal and feasible!

            c = self.get_pivot_col(r)
            if c is None: return "Infeasible"

            self.apply_pivot(r, c)
        return "Solved"
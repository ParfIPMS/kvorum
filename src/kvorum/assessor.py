import numpy as np
from ase.db import connect


class MLPUncertainityAssessor:
    """
    Class for uncertainty estimation of machine learning interatomic
    potential (MLP) ensemble predictions.

    Uses a committee-based approach: multiple calculators make predictions
    for the same structure, and the spread of predictions (standard deviation)
    serves as an uncertainty estimate.

    **NOTE:** This is an *operator* class: it writes assessment results
    to an ASE database.

    Attributes:
        models: List of ASE calculators for property prediction.
        db_path: Path to ASE database for storing results.
    """

    def __init__(self, calculators, db_path):
        """
        Initialize the uncertainty assessor.

        Args:
            calculators: List of ase.Calculator objects based on MLP models.
                        Calculators must support prediction of at least one
                        of the properties: energy, forces, stress.
            db_path: Path to ASE database (str or Path) for writing
                    uncertainty assessment results.
        """
        if len(calculators) < 2:
            raise ValueError("At least 2 calculators are required for uncertainty estimation")

        self.models = calculators
        self.db_path = str(db_path)

    def run(self, atoms, energy=True, forces=True, stress=True):
        """
        Perform property predictions using the calculator ensemble and
        estimate prediction uncertainty.

        Args:
            atoms: ase.Atoms object to evaluate.
            energy: Whether to compute energy uncertainty (bool).
            forces: Whether to compute forces uncertainty (bool).
            stress: Whether to compute stress uncertainty (bool).

        Returns:
            dict: Dictionary with results:
                - 'energy_std': float or None - standard deviation of energy
                - 'forces_std': float or None - mean std. deviation of forces per atom
                - 'forces_max_std': float or None - maximum std. deviation of force
                - 'stress_std': float or None - mean std. deviation of stress
                - 'stress_max_std': float or None - maximum std. deviation of stress
                - 'row_id': int - ID of the written database row
        """
        energies = []
        forces_list = []
        stresses = []

        # Collect predictions from all calculators
        for calc in self.models:
            atoms_copy = atoms.copy()
            atoms_copy.calc = calc

            if energy:
                energies.append(atoms_copy.get_potential_energy())
            if forces:
                forces_list.append(atoms_copy.get_forces())
            if stress:
                stresses.append(atoms_copy.get_stress())

        # Calculate uncertainties
        result = {
            'energy_std': None,
            'forces_std': None,
            'forces_max_std': None,
            'stress_std': None,
            'stress_max_std': None,
        }

        data_for_db = {}

        if energy and energies:
            energy_result = self._compute_energy_uncertainty(energies)
            result.update(energy_result)
            data_for_db.update(energy_result)

        if forces and forces_list:
            forces_result = self._compute_forces_uncertainty(forces_list)
            result.update(forces_result)
            data_for_db.update(forces_result)

        if stress and stresses:
            stress_result = self._compute_stress_uncertainty(stresses)
            result.update(stress_result)
            data_for_db.update(stress_result)

        # Write "clean" atoms (without calculator) and uncertainties to DB
        clean_atoms = atoms.copy()
        clean_atoms.calc = None

        with connect(self.db_path) as db:
            row_id = db.write(clean_atoms, **data_for_db)

        result['row_id'] = row_id
        return result

    def grade(self, mode='row', ue=None, uf=None, us=None, row=None, selection=None):
        """
        Evaluate whether uncertainties meet specified thresholds and
        update the corresponding label in the database row.

        Sets 'is_uncertain' field:
            - False: all specified thresholds are satisfied
            - True: at least one threshold is exceeded

        Args:
            mode: Operating mode:
                - 'row': grade a single row (requires row argument)
                - 'select': iteratively grade rows matching selection criteria
                - 'db': iteratively grade all rows in the database
            ue: Energy uncertainty threshold (float or None).
            uf: Forces uncertainty threshold (float or None).
            us: Stress uncertainty threshold (float or None).
            row: For mode='row' - row object OR its ID (int).
            selection: For mode='select' - dict of selection criteria for db.select().

        Returns:
            dict or list[dict]: Grading result(s):
                - 'row_id': row ID
                - 'is_uncertain': bool
                - 'details': dict with exceeded thresholds
        """
        with connect(self.db_path) as db:
            if mode == 'row':
                if row is None:
                    raise ValueError("For mode='row', the row argument is required")
                if isinstance(row, int):
                    row = db.get(id=row)
                return self._grade_row(db, row, ue, uf, us)

            elif mode == 'select':
                if selection is None:
                    raise ValueError("For mode='select', the selection argument is required")
                return [self._grade_row(db, r, ue, uf, us) for r in db.select(**selection)]

            elif mode == 'db':
                return [self._grade_row(db, r, ue, uf, us) for r in db.select()]

            else:
                raise ValueError(f"Unknown mode: {mode}. Valid options: 'row', 'select', 'db'")

    def _grade_row(self, db, row, ue, uf, us):
        """
        Internal method for grading a single row.

        Args:
            db: Active database connection.
            row: Row object.
            ue, uf, us: Uncertainty thresholds.

        Returns:
            dict with grading result.
        """
        row_id = row.id
        details = {}
        is_good = True

        # Check each threshold
        if ue is not None:
            energy_std = row.get('energy_std')
            if energy_std is not None and energy_std > ue:
                is_good = False
                details['energy_std'] = {'value': energy_std, 'threshold': ue}

        if uf is not None:
            forces_std = row.get('forces_std')
            if forces_std is not None and forces_std > uf:
                is_good = False
                details['forces_std'] = {'value': forces_std, 'threshold': uf}

        if us is not None:
            stress_std = row.get('stress_std')
            if stress_std is not None and stress_std > us:
                is_good = False
                details['stress_std'] = {'value': stress_std, 'threshold': us}

        is_uncertain = not is_good

        # Update label in the database
        db.update(row_id, is_uncertain=is_uncertain)

        return {
            'row_id': row_id,
            'is_uncertain': is_uncertain,
            'details': details
        }

    def _compute_energy_uncertainty(self, energies):
        """
        Compute energy uncertainty from ensemble predictions.

        Args:
            energies: List of energy values from each model.

        Returns:
            dict with 'energy_std' and 'energy_mean'.
        """
        return {
            'energy_std': np.std(energies, ddof=1),
            'energy_mean': np.mean(energies)
        }

    def _compute_forces_uncertainty(self, forces_list):
        """
        Compute forces uncertainty from ensemble predictions.

        Args:
            forces_list: List of force arrays from each model,
                        each with shape (n_atoms, 3).

        Returns:
            dict with 'forces_std' and 'forces_max_std'.
        """
        # Std. deviation for each force component of each atom
        forces_array = np.array(forces_list)  # shape: (n_models, n_atoms, 3)
        forces_std_per_atom = np.std(forces_array, axis=0, ddof=1)  # (n_atoms, 3)
        # Norm of std. deviation across components for each atom
        forces_std_norm = np.linalg.norm(forces_std_per_atom, axis=1)  # (n_atoms,)

        return {
            'forces_std': np.mean(forces_std_norm),
            'forces_max_std': np.max(forces_std_norm)
        }

    def _compute_stress_uncertainty(self, stresses):
        """
        Compute stress uncertainty from ensemble predictions.

        Args:
            stresses: List of stress arrays from each model,
                    each with shape (6,).

        Returns:
            dict with 'stress_std' and 'stress_max_std'.
        """
        stresses_array = np.array(stresses)  # shape: (n_models, 6)
        stress_std = np.std(stresses_array, axis=0, ddof=1)  # (6,)

        return {
            'stress_std': float(np.mean(stress_std)),
            'stress_max_std': float(np.max(stress_std)),
        }

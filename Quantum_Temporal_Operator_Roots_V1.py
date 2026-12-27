# Quantum_Temporal_Operator_Roots 



# =============================================================================
# Quantum_Temporal_Operator_Roots_V1.py
# =============================================================================
#
# Quantum Temporal Operator Roots V1
#
# Multi-Horizon Unitary Dynamics
# Temporal Matrix Roots
# Spectral Branch Synchronization
# Coherent Quantum Interference
# Exact Cardinality Normalization
# Exact Constrained Global MAP
#
# Python 3.11
# Qiskit 1.4.4
# Apple Silicon M1 Pro | 16 GB RAM
#
# =============================================================================


import math
import random
import re

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from scipy.linalg import block_diag, schur

from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Statevector


random.seed(39)
np.random.seed(39)


# =============================================================================
# CSV
# =============================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_2994.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_plus_1750.csv"),
)



# =============================================================================
# CONFIGURATION
# =============================================================================

N_NUMBERS = 39
DRAW_SIZE = 7

GROUP_SIZE = 3
N_GROUPS = 13

LOCAL_DIM = 8

DATA_QUBITS = 3
CONTROL_QUBITS = 2
TOTAL_QUBITS = 5

HORIZONS = (1, 2, 4, 8)

MAX_CONSECUTIVE = 4

TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15

MIN_HISTORY = 120

DETAILS = False

EPS = 1.0e-14

IDENTITY = np.eye(LOCAL_DIM, dtype=np.complex128)

MASKS = np.arange(LOCAL_DIM, dtype=np.int64)

POPCOUNT = np.array(
    [int(i).bit_count() for i in range(LOCAL_DIM)],
    dtype=np.int64,
)

MASKS_BY_COUNT = tuple(
    np.flatnonzero(POPCOUNT == k)
    for k in range(GROUP_SIZE + 1)
)


# =============================================================================
# HYPERPARAMETERS
# =============================================================================

# Jacobina konzistentnosti prethodnih vremenskih horizonata.
# Parametri se biraju isključivo na validacionom delu.

BRANCH_FACTORS = (
    0.50,
    1.00,
    2.00,
)

# Ugao kvantne pripreme lokalnog stanja.
# Obe orijentacije omogućavaju različite interferencijske režime.

PREPARATION_ANGLES = (
    -math.pi / 2.0,
    -math.pi / 3.0,
    math.pi / 3.0,
    math.pi / 2.0,
)

# Relativni doprinos ostalih izlaznih interferencijskih modova.

PORT_COUPLINGS = (
    0.05,
    0.30,
    0.70,
)

# Kalibracija intenziteta Bornovih verovatnoća.

POWERS = (
    0.025,
    0.050,
    0.100,
    0.200,
    0.400,
    0.700,
    1.000,
)


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass(frozen=True)
class Parameters:

    branch_factor: float
    preparation_angle: float
    port_coupling: float
    power: float


@dataclass
class OperatorModel:

    operators: np.ndarray
    roots: np.ndarray
    consistency: np.ndarray
    transitions: np.ndarray


@dataclass
class Result:

    filename: str
    validation_nll: float
    test_nll: float
    next_numbers: tuple
    parameters: Parameters
    next_distribution: np.ndarray
    operator_signature: np.ndarray
    history: np.ndarray
    next_log_probability: float
    unconstrained_next: tuple


# =============================================================================
# NUMERICAL SAFETY
# =============================================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def check_finite(array, name):

    require(
        np.all(np.isfinite(array)),
        f"{name}: postoje neodredjene numericke vrednosti.",
    )


def check_unitary(operator, name):

    dimension = operator.shape[0]

    identity = np.eye(
        dimension,
        dtype=np.complex128,
    )

    error = np.max(
        np.abs(
            operator.conj().T @ operator - identity
        )
    )

    require(
        np.isfinite(error) and error < 1.0e-8,
        f"{name}: operator nije unitaran. Greska = {error}",
    )


def polar_unitary(matrix):

    check_finite(
        matrix,
        "Polar decomposition",
    )

    left, singular_values, right_h = np.linalg.svd(
        matrix,
        full_matrices=False,
    )

    check_finite(
        singular_values,
        "Singular values",
    )

    operator = left @ right_h

    check_unitary(
        operator,
        "Polar unitary",
    )

    return operator


# =============================================================================
# CSV READER
# =============================================================================

def load_csv(path):

    if not path.is_file():
        raise FileNotFoundError(
            f"CSV nije pronadjen: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig",
    ) as stream:

        for line_number, line in enumerate(
            stream,
            start=1,
        ):

            stripped = line.strip()

            if not stripped:
                continue

            stripped = stripped.replace('"', "")

            fields = [
                field
                for field in re.split(
                    r"[,;\s]+",
                    stripped,
                )
                if field
            ]

            if len(fields) != DRAW_SIZE:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    f"ocekuje se tacno 7 brojeva, "
                    f"pronadjeno {len(fields)}."
                )

            try:

                values = tuple(
                    int(field)
                    for field in fields
                )

            except ValueError as error:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "neispravan numericki podatak."
                ) from error

            if len(set(values)) != DRAW_SIZE:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "ponovljeni brojevi."
                )

            if min(values) < 1 or max(values) > N_NUMBERS:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "brojevi moraju biti od 1 do 39."
                )

            rows.append(
                tuple(sorted(values))
            )

    draws = np.asarray(
        rows,
        dtype=np.int64,
    )

    require(
        len(draws) >= MIN_HISTORY,
        f"{path.name}: nedovoljno istorijskih kola.",
    )

    require(
        draws.shape == (len(draws), DRAW_SIZE),
        f"{path.name}: neispravan oblik podataka.",
    )

    return draws


# =============================================================================
# BINARY OCCUPATION REPRESENTATION
# =============================================================================

def encode_draws(draws):

    n = len(draws)

    occupation = np.zeros(
        (n, N_NUMBERS),
        dtype=np.int64,
    )

    occupation[
        np.arange(n)[:, None],
        draws - 1,
    ] = 1

    groups = occupation.reshape(
        n,
        N_GROUPS,
        GROUP_SIZE,
    )

    states = (
        groups[:, :, 0]
        + 2 * groups[:, :, 1]
        + 4 * groups[:, :, 2]
    )

    require(
        np.all(
            POPCOUNT[states].sum(axis=1) == DRAW_SIZE
        ),
        "Greska prilikom kodiranja kombinacija.",
    )

    return states


def decode_masks(masks):

    numbers = []

    for group, mask in enumerate(masks):

        start = GROUP_SIZE * group + 1

        for bit in range(GROUP_SIZE):

            if int(mask) & (1 << bit):

                numbers.append(
                    start + bit
                )

    return tuple(numbers)


# =============================================================================
# TEMPORAL UNITARY ESTIMATION
# =============================================================================
#
# Za svaki horizont h posmatraju se istorijski parovi:
#
# |x_t> -> |x_(t+h)>
#
# Za lokalni prostor dimenzije 8 konstruiše se operator:
#
# C_h = sum_t |x_(t+h)><x_t|
#
# Unitarni deo dobija se polarnom dekompozicijom.
#
# U_h = polar(C_h)
#
# Ovo je direktna estimacija unitarne evolucije.
# Ne koristi se regresioni izlazni sloj.
#
# =============================================================================

def temporal_cross_operator(sequence, horizon):

    require(
        len(sequence) > horizon,
        "Nedovoljna istorija za vremenski operator.",
    )

    source = sequence[:-horizon]
    destination = sequence[horizon:]

    counts = np.bincount(
        destination * LOCAL_DIM + source,
        minlength=LOCAL_DIM * LOCAL_DIM,
    ).reshape(
        LOCAL_DIM,
        LOCAL_DIM,
    ).astype(np.float64)

    source_count = counts.sum(axis=0)
    destination_count = counts.sum(axis=1)

    # Normalizacija prema oba kraja vremenskog prelaza.
    # Stanja bez istorijskog prelaza ostaju sa nulom.

    denominator = np.sqrt(
        destination_count[:, None]
        * source_count[None, :]
    )

    normalized = np.divide(
        counts,
        denominator,
        out=np.zeros_like(counts),
        where=denominator > 0.0,
    )

    # Numeričko razrešavanje singularnih pravaca.
    # Ne dodaju se slučajni prelazi.

    normalized = normalized.astype(
        np.complex128
    )

    normalized += 1.0e-10 * IDENTITY

    operator = polar_unitary(
        normalized
    )

    return operator, counts


def estimate_operators(history):

    require(
        history.ndim == 2
        and history.shape[1] == N_GROUPS,
        "Neispravan oblik istorijskih stanja.",
    )

    operators = np.empty(
        (
            N_GROUPS,
            len(HORIZONS),
            LOCAL_DIM,
            LOCAL_DIM,
        ),
        dtype=np.complex128,
    )

    transitions = np.empty(
        operators.shape,
        dtype=np.float64,
    )

    for group in range(N_GROUPS):

        sequence = history[:, group]

        for index, horizon in enumerate(HORIZONS):

            operator, counts = temporal_cross_operator(
                sequence,
                horizon,
            )

            operators[group, index] = operator
            transitions[group, index] = counts

            expected = len(sequence) - horizon

            require(
                int(counts.sum()) == expected,
                "Nisu obradjeni svi istorijski prelazi.",
            )

    return operators, transitions


# =============================================================================
# TEMPORAL MATRIX ROOTS
# =============================================================================
#
# Za unitarni operator:
#
# U_h = V diag(exp(i theta_j)) V†
#
# mogući h-ti koreni imaju sopstvene faze:
#
# phi_j(k) = (theta_j + 2*pi*k) / h
#
# k = 0, ..., h-1
#
# Za svaki spektralni pravac bira se grana koja je najviše
# usklađena sa prethodno određenim jednokoračnim operatorima.
#
# =============================================================================

def spectral_decomposition(operator):

    triangular, vectors = schur(
        operator,
        output="complex",
    )

    eigenvalues = np.diag(
        triangular
    ).copy()

    magnitudes = np.abs(
        eigenvalues
    )

    require(
        np.all(magnitudes > EPS),
        "Nulta sopstvena vrednost unitarnog operatora.",
    )

    eigenvalues /= magnitudes

    reconstructed = (
        vectors
        @ np.diag(eigenvalues)
        @ vectors.conj().T
    )

    error = np.max(
        np.abs(
            reconstructed - operator
        )
    )

    require(
        error < 1.0e-7,
        f"Spektralna rekonstrukcija nije uspela: {error}",
    )

    return np.angle(eigenvalues), vectors


def synchronized_root(
    operator,
    horizon,
    reference,
):

    require(
        horizon >= 1,
        "Horizont mora biti pozitivan.",
    )

    if horizon == 1:

        return operator.copy()

    phases, vectors = spectral_decomposition(
        operator
    )

    reference_in_basis = (
        vectors.conj().T
        @ reference
        @ vectors
    )

    reference_diagonal = np.diag(
        reference_in_basis
    )

    branches = np.arange(
        horizon,
        dtype=np.float64,
    )

    candidates = np.exp(
        1j
        * (
            phases[:, None]
            + 2.0 * math.pi * branches[None, :]
        )
        / horizon
    )

    # Maksimizacija realnog dela Frobeniusovog preklapanja.
    # Izbor je egzaktan za zadatu spektralnu bazu.

    alignment = np.real(
        np.conjugate(candidates)
        * reference_diagonal[:, None]
    )

    selected_indices = np.argmax(
        alignment,
        axis=1,
    )

    selected = candidates[
        np.arange(LOCAL_DIM),
        selected_indices,
    ]

    root = (
        vectors
        @ np.diag(selected)
        @ vectors.conj().T
    )

    check_unitary(
        root,
        f"Temporal root h={horizon}",
    )

    reconstructed = np.linalg.matrix_power(
        root,
        horizon,
    )

    error = np.max(
        np.abs(
            reconstructed - operator
        )
    )

    require(
        error < 1.0e-7,
        f"Neispravan koren operatora h={horizon}: {error}",
    )

    return root


# =============================================================================
# MULTI-HORIZON SYNCHRONIZATION
# =============================================================================

def operator_overlap(first, second):

    value = np.trace(
        first.conj().T @ second
    )

    return float(
        np.real(value) / LOCAL_DIM
    )


def build_operator_model(
    operators,
    transitions,
    branch_factor,
):

    roots = np.empty_like(
        operators
    )

    consistency = np.zeros(
        (N_GROUPS, len(HORIZONS)),
        dtype=np.float64,
    )

    for group in range(N_GROUPS):

        direct = operators[group, 0]

        roots[group, 0] = direct

        consistency[group, 0] = 1.0

        accumulated = direct.copy()

        for index in range(
            1,
            len(HORIZONS),
        ):

            horizon = HORIZONS[index]

            # Prvi operator ostaje vremensko sidro.
            # Ostali koreni doprinose zajedničkoj referenci.

            reference = (
                direct
                + branch_factor
                * (
                    accumulated - direct
                )
                / index
            )

            root = synchronized_root(
                operators[group, index],
                horizon,
                reference,
            )

            roots[group, index] = root

            consistency[group, index] = operator_overlap(
                root,
                direct,
            )

            accumulated += root

    check_finite(
        roots,
        "Temporal roots",
    )

    check_finite(
        consistency,
        "Temporal consistency",
    )

    return OperatorModel(
        operators=operators,
        roots=roots,
        consistency=consistency,
        transitions=transitions,
    )


# =============================================================================
# QISKIT QUANTUM CIRCUIT
# =============================================================================
#
# q0, q1, q2 : lokalna stanja tri broja
# q3, q4     : vremenski horizont
#
# |00> kontrola -> U1
# |01> kontrola -> U2^(1/2)
# |10> kontrola -> U4^(1/4)
# |11> kontrola -> U8^(1/8)
#
# Početna Hadamardova transformacija priprema superpoziciju
# vremenskih horizonata.
#
# Blokovski unitarni operator evoluira sve grane.
#
# Završna Hadamardova transformacija stvara interferenciju
# između četiri jednokoračne vremenske evolucije.
#
# =============================================================================

def quantum_temporal_circuit(
    group_roots,
    preparation_angle,
):

    require(
        group_roots.shape == (
            4,
            LOCAL_DIM,
            LOCAL_DIM,
        ),
        "Neispravna dimenzija vremenskih korena.",
    )

    circuit = QuantumCircuit(
        TOTAL_QUBITS
    )

    # Koherentna priprema lokalnog stanja.

    for qubit in range(DATA_QUBITS):

        circuit.ry(
            preparation_angle,
            qubit,
        )

    # Superpozicija četiri vremenska horizonta.

    circuit.h(3)
    circuit.h(4)

    multiplexed = block_diag(
        group_roots[0],
        group_roots[1],
        group_roots[2],
        group_roots[3],
    )

    check_unitary(
        multiplexed,
        "Quantum temporal multiplexor",
    )

    gate = UnitaryGate(
        multiplexed,
        label="TemporalRoots",
    )

    circuit.append(
        gate,
        [0, 1, 2, 3, 4],
    )

    # Interferencija vremenskih grana.

    circuit.h(3)
    circuit.h(4)

    return circuit


def quantum_port_probabilities(
    model,
    preparation_angle,
):

    probabilities = np.empty(
        (
            N_GROUPS,
            LOCAL_DIM,
            len(HORIZONS),
            LOCAL_DIM,
        ),
        dtype=np.float64,
    )

    for group in range(N_GROUPS):

        circuit = quantum_temporal_circuit(
            model.roots[group],
            preparation_angle,
        )

        for source_state in range(LOCAL_DIM):

            initial = Statevector.from_int(
                source_state,
                2 ** TOTAL_QUBITS,
            )

            evolved = initial.evolve(
                circuit
            )

            amplitudes = np.asarray(
                evolved.data,
                dtype=np.complex128,
            ).reshape(
                len(HORIZONS),
                LOCAL_DIM,
            )

            check_finite(
                amplitudes,
                "Qiskit amplitudes",
            )

            born = np.abs(
                amplitudes
            ) ** 2

            normalization = float(
                born.sum()
            )

            require(
                abs(normalization - 1.0) < 1.0e-8,
                "Kvantna evolucija nije normalizovana.",
            )

            probabilities[
                group,
                source_state,
            ] = born / normalization

    return probabilities


# =============================================================================
# INTERFERENCE MEASUREMENT
# =============================================================================
#
# Izlazni mod 00 sadrži koherentni zbir vremenskih grana.
#
# Ostali modovi sadrže njihove interferencijske razlike.
#
# P(m) proporcionalno je:
#
# |A_00(m)|² + eta * sum_(r != 00) |A_r(m)|²
#
# Parametar eta bira hronološka validacija.
#
# =============================================================================

def measure_quantum_ports(
    port_probabilities,
    coupling,
):

    require(
        0.0 < coupling <= 1.0,
        "Neispravna sprega interferencijskih modova.",
    )

    constructive = port_probabilities[
        :,
        :,
        0,
        :,
    ]

    differences = port_probabilities[
        :,
        :,
        1:,
        :,
    ].sum(axis=2)

    mass = constructive + coupling * differences

    totals = mass.sum(
        axis=-1,
        keepdims=True,
    )

    require(
        np.all(totals > EPS),
        "Nulta verovatnoca kvantnog merenja.",
    )

    probabilities = mass / totals

    check_finite(
        probabilities,
        "Measured quantum probabilities",
    )

    require(
        np.allclose(
            probabilities.sum(axis=-1),
            1.0,
            atol=1.0e-10,
            rtol=1.0e-10,
        ),
        "Lokalna Bornova raspodela nije normalizovana.",
    )

    return probabilities


def calibrate_probabilities(
    probabilities,
    power,
):

    require(
        power > 0.0,
        "Eksponent mora biti pozitivan.",
    )

    # Nulta masa ostaje nulta.
    # Ne dodaju se izmišljeni istorijski prelazi.

    transformed = np.power(
        probabilities,
        power,
    )

    totals = transformed.sum(
        axis=-1,
        keepdims=True,
    )

    require(
        np.all(totals > 0.0),
        "Neispravna kalibracija verovatnoca.",
    )

    transformed /= totals

    check_finite(
        transformed,
        "Calibrated quantum probabilities",
    )

    return transformed


def select_input_distributions(
    table,
    input_states,
):

    require(
        input_states.ndim == 2
        and input_states.shape[1] == N_GROUPS,
        "Neispravna ulazna stanja.",
    )

    return table[
        np.arange(N_GROUPS)[None, :],
        input_states,
        :,
    ]


# =============================================================================
# JOINT DISTRIBUTION OF EXACTLY SEVEN NUMBERS
# =============================================================================
#
# Svaka grupa ima osam kvantnih ishoda.
#
# m_g je maska izabranih brojeva grupe g.
# k(m_g) je broj uključenih brojeva.
#
# P(m_1,...,m_13 | ukupno 7) =
#
#       product_g p_g(m_g)
#       -------------------
#              Z_7
#
# Z_7 se dobija kao koeficijent uz z^7 u proizvodu:
#
# product_g sum_m p_g(m) z^k(m)
#
# Normalizacija se računa egzaktno dinamičkim programiranjem.
#
# =============================================================================

def cardinality_coefficients(probabilities):

    require(
        probabilities.ndim == 3
        and probabilities.shape[2] == LOCAL_DIM,
        "Neispravna raspodela lokalnih maski.",
    )

    batch, groups, _ = probabilities.shape

    coefficients = np.empty(
        (batch, groups, GROUP_SIZE + 1),
        dtype=np.float64,
    )

    for count, indices in enumerate(
        MASKS_BY_COUNT
    ):

        coefficients[:, :, count] = (
            probabilities[:, :, indices].sum(
                axis=2
            )
        )

    return coefficients


def exact_partition_batch(
    probabilities,
    required= DRAW_SIZE,
):

    coefficients = cardinality_coefficients(
        probabilities
    )

    batch, groups, _ = coefficients.shape

    dp = np.zeros(
        (batch, required + 1),
        dtype=np.float64,
    )

    dp[:, 0] = 1.0

    for group in range(groups):

        updated = np.zeros_like(
            dp
        )

        for count in range(
            min(GROUP_SIZE, required) + 1
        ):

            updated[:, count:] += (
                dp[:, :required + 1 - count]
                * coefficients[
                    :,
                    group,
                    count,
                ][:, None]
            )

        dp = updated

    partition = dp[:, required]

    check_finite(
        partition,
        "Exact partition",
    )

    require(
        np.all(partition >= 0.0),
        "Negativna particiona funkcija.",
    )

    return partition


def independent_partition(
    probabilities,
    required=DRAW_SIZE,
):

    polynomial = np.array(
        [1.0],
        dtype=np.float64,
    )

    for local in probabilities:

        coefficients = np.bincount(
            POPCOUNT,
            weights=local,
            minlength=GROUP_SIZE + 1,
        )

        polynomial = np.convolve(
            polynomial,
            coefficients,
        )

    if required >= len(polynomial):
        return 0.0

    return float(
        polynomial[required]
    )


# =============================================================================
# NEGATIVE LOG LIKELIHOOD
# =============================================================================

def evaluate_nll(
    table,
    source_states,
    target_states,
):

    require(
        source_states.shape == target_states.shape,
        "Izvorna i ciljna stanja nisu uskladjena.",
    )

    require(
        len(source_states) > 0,
        "Prazan evaluacioni skup.",
    )

    probabilities = select_input_distributions(
        table,
        source_states,
    )

    partition = exact_partition_batch(
        probabilities
    )

    if np.any(partition <= 0.0):
        return float("inf")

    selected = np.take_along_axis(
        probabilities,
        target_states[:, :, None],
        axis=2,
    )[:, :, 0]

    if np.any(selected <= 0.0):
        return float("inf")

    log_mass = np.log(
        selected
    ).sum(axis=1)

    log_probability = (
        log_mass - np.log(partition)
    )

    require(
        np.all(log_probability < 1.0e-8),
        "Verovatnoca kombinacije veca je od jedan.",
    )

    return float(
        -np.mean(log_probability)
    )


# =============================================================================
# OPTIMIZED VALIDATION
# =============================================================================
#
# Normalizacija pojedinačnih grupa poništava se prilikom
# uslovljavanja ukupnim brojem izabranih brojeva.
#
# Za svaki eksponent koristi se ista već izračunata Qiskit
# raspodela. Kvantna kola se ne simuliraju ponovo bez potrebe.
#
# =============================================================================

def select_parameters(
    train_history,
    validation_sources,
    validation_targets,
):

    operators, transitions = estimate_operators(
        train_history
    )

    best_nll = float("inf")
    best_parameters = None

    for branch_factor in BRANCH_FACTORS:

        model = build_operator_model(
            operators,
            transitions,
            branch_factor,
        )

        for preparation_angle in PREPARATION_ANGLES:

            ports = quantum_port_probabilities(
                model,
                preparation_angle,
            )

            for coupling in PORT_COUPLINGS:

                measured = measure_quantum_ports(
                    ports,
                    coupling,
                )

                for power in POWERS:

                    table = calibrate_probabilities(
                        measured,
                        power,
                    )

                    nll = evaluate_nll(
                        table,
                        validation_sources,
                        validation_targets,
                    )

                    if nll < best_nll:

                        best_nll = nll

                        best_parameters = Parameters(
                            branch_factor=branch_factor,
                            preparation_angle=preparation_angle,
                            port_coupling=coupling,
                            power=power,
                        )

    require(
        best_parameters is not None
        and np.isfinite(best_nll),
        "Validacija nije pronasla ispravnu raspodelu.",
    )

    return best_parameters, best_nll


# =============================================================================
# FINAL MODEL CONSTRUCTION
# =============================================================================

def fit_quantum_model(
    history,
    parameters,
):

    operators, transitions = estimate_operators(
        history
    )

    model = build_operator_model(
        operators,
        transitions,
        parameters.branch_factor,
    )

    ports = quantum_port_probabilities(
        model,
        parameters.preparation_angle,
    )

    measured = measure_quantum_ports(
        ports,
        parameters.port_coupling,
    )

    table = calibrate_probabilities(
        measured,
        parameters.power,
    )

    return model, table


# =============================================================================
# EXACT GLOBAL MAP DECODER
# =============================================================================
#
# Dinamičko stanje:
#
# (broj obrađenih grupa,
#  broj izabranih brojeva,
#  dužina završnog uzastopnog niza)
#
# Svaki lokalni kvantni ishod bira se kao celina.
#
# Dekoder ne rangira pojedinačne brojeve.
#
# Ograničenje uzastopnih brojeva uključeno je direktno
# u prostor dozvoljenih rešenja.
#
# =============================================================================

def mask_transition(
    previous_run,
    mask,
    max_run,
):

    run = previous_run

    for bit in range(GROUP_SIZE):

        if mask & (1 << bit):

            run += 1

            if run > max_run:
                return None

        else:

            run = 0

    return run


def make_transition_table(max_run):

    return tuple(
        tuple(
            mask_transition(
                previous_run,
                mask,
                max_run,
            )
            for mask in range(LOCAL_DIM)
        )
        for previous_run in range(max_run + 1)
    )


def exact_global_map(
    probabilities,
    required=DRAW_SIZE,
    max_run=MAX_CONSECUTIVE,
):

    require(
        probabilities.ndim == 2
        and probabilities.shape[1] == LOCAL_DIM,
        "Neispravan ulaz MAP dekodera.",
    )

    groups = probabilities.shape[0]

    require(
        0 <= required <= groups * GROUP_SIZE,
        "Neispravan trazeni broj elemenata.",
    )

    require(
        max_run >= 1,
        "Neispravna maksimalna duzina niza.",
    )

    transitions = make_transition_table(
        max_run
    )

    log_probabilities = np.full(
        probabilities.shape,
        -np.inf,
        dtype=np.float64,
    )

    positive = probabilities > 0.0

    log_probabilities[positive] = np.log(
        probabilities[positive]
    )

    # Svako stanje čuva najbolju log-masu i njegov put.

    current = {
        (0, 0): (0.0, ())
    }

    for group in range(groups):

        following = {}

        remaining_groups = (
            groups - group - 1
        )

        for (selected, run), (
            previous_score,
            previous_masks,
        ) in current.items():

            for mask in range(LOCAL_DIM):

                count = int(
                    POPCOUNT[mask]
                )

                total = selected + count

                if total > required:
                    continue

                if (
                    total
                    + remaining_groups * GROUP_SIZE
                    < required
                ):
                    continue

                updated_run = transitions[
                    run
                ][mask]

                if updated_run is None:
                    continue

                local_score = log_probabilities[
                    group,
                    mask,
                ]

                if not np.isfinite(local_score):
                    continue

                score = (
                    previous_score + local_score
                )

                candidate_masks = (
                    previous_masks + (mask,)
                )

                key = (
                    total,
                    updated_run,
                )

                existing = following.get(
                    key
                )

                if existing is None:

                    following[key] = (
                        score,
                        candidate_masks,
                    )

                elif score > existing[0]:

                    following[key] = (
                        score,
                        candidate_masks,
                    )

                elif (
                    score == existing[0]
                    and candidate_masks < existing[1]
                ):

                    following[key] = (
                        score,
                        candidate_masks,
                    )

        require(
            len(following) > 0,
            "MAP dekoder nema dostupna stanja.",
        )

        current = following

    final_states = [
        item
        for (selected, run), item in current.items()
        if selected == required
    ]

    require(
        len(final_states) > 0,
        "Ne postoji dozvoljena MAP kombinacija.",
    )

    best_score, best_masks = min(
        final_states,
        key=lambda item: (
            -item[0],
            item[1],
        ),
    )

    numbers = decode_masks(
        best_masks
    )

    require(
        len(numbers) == required,
        "MAP dekoder je vratio pogresan broj elemenata.",
    )

    require(
        len(set(numbers)) == required,
        "MAP dekoder je vratio duplikate.",
    )

    return numbers, float(best_score), best_masks


# =============================================================================
# INDEPENDENT MAXIMUM CHECK WITHOUT RUN CONSTRAINT
# =============================================================================

def independent_unconstrained_score(
    probabilities,
    required=DRAW_SIZE,
):

    dp = np.full(
        required + 1,
        -np.inf,
        dtype=np.float64,
    )

    dp[0] = 0.0

    for local in probabilities:

        updated = np.full_like(
            dp,
            -np.inf,
        )

        for count, indices in enumerate(
            MASKS_BY_COUNT
        ):

            if count > required:
                continue

            local_max = float(
                np.max(local[indices])
            )

            if local_max <= 0.0:
                continue

            score = math.log(
                local_max
            )

            updated[count:] = np.maximum(
                updated[count:],
                dp[:required + 1 - count] + score,
            )

        dp = updated

    return float(
        dp[required]
    )


# =============================================================================
# CONSECUTIVE NUMBERS
# =============================================================================

def longest_run(numbers):

    if not numbers:
        return 0

    best = 1
    current = 1

    for previous, following in zip(
        numbers,
        numbers[1:],
    ):

        if following == previous + 1:

            current += 1

        else:

            current = 1

        best = max(
            best,
            current,
        )

    return best


# =============================================================================
# NEXT PREDICTION
# =============================================================================

def predict_next(
    table,
    last_state,
):

    probabilities = table[
        np.arange(N_GROUPS),
        last_state,
        :,
    ].copy()

    check_finite(
        probabilities,
        "NEXT quantum distribution",
    )

    require(
        np.all(probabilities >= 0.0),
        "NEXT sadrzi negativnu verovatnocu.",
    )

    require(
        np.allclose(
            probabilities.sum(axis=1),
            1.0,
            atol=1.0e-10,
            rtol=1.0e-10,
        ),
        "NEXT lokalne raspodele nisu normalizovane.",
    )

    partition = float(
        exact_partition_batch(
            probabilities[None, :, :]
        )[0]
    )

    independent = independent_partition(
        probabilities
    )

    require(
        partition > 0.0,
        "NEXT particiona funkcija jednaka je nuli.",
    )

    require(
        math.isclose(
            partition,
            independent,
            rel_tol=1.0e-9,
            abs_tol=1.0e-14,
        ),
        "Nezavisne normalizacije se ne slazu.",
    )

    unconstrained, free_score, _ = exact_global_map(
        probabilities,
        required=DRAW_SIZE,
        max_run=DRAW_SIZE,
    )

    independent_score = (
        independent_unconstrained_score(
            probabilities
        )
    )

    require(
        math.isclose(
            free_score,
            independent_score,
            rel_tol=1.0e-10,
            abs_tol=1.0e-10,
        ),
        "Nezavisna MAP provera nije uspela.",
    )

    numbers, score, masks = exact_global_map(
        probabilities,
        required=DRAW_SIZE,
        max_run=MAX_CONSECUTIVE,
    )

    require(
        score <= free_score + 1.0e-10,
        "Ograniceni maksimum je veci od globalnog maksimuma.",
    )

    if longest_run(unconstrained) <= MAX_CONSECUTIVE:

        require(
            math.isclose(
                score,
                free_score,
                rel_tol=1.0e-10,
                abs_tol=1.0e-10,
            ),
            "MAP je promenjen bez aktivnog ogranicenja.",
        )

    direct_score = sum(
        math.log(
            probabilities[group, mask]
        )
        for group, mask in enumerate(masks)
    )

    require(
        math.isclose(
            score,
            direct_score,
            rel_tol=1.0e-10,
            abs_tol=1.0e-10,
        ),
        "Neslaganje direktne i MAP log-mase.",
    )

    require(
        len(numbers) == DRAW_SIZE
        and len(set(numbers)) == DRAW_SIZE,
        "Neispravna NEXT kombinacija.",
    )

    require(
        min(numbers) >= 1
        and max(numbers) <= N_NUMBERS,
        "NEXT kombinacija je izvan opsega.",
    )

    require(
        longest_run(numbers) <= MAX_CONSECUTIVE,
        "NEXT sadrzi vise od cetiri uzastopna broja.",
    )

    log_probability = (
        score - math.log(partition)
    )

    require(
        np.isfinite(log_probability)
        and log_probability <= 1.0e-8,
        "Neispravna NEXT log-verovatnoca.",
    )

    return (
        numbers,
        probabilities,
        log_probability,
        unconstrained,
    )


# =============================================================================
# CHRONOLOGICAL TRAIN / VALIDATION / TEST
# =============================================================================

def chronological_split(states):

    n = len(states)

    train_end = int(
        n * TRAIN_FRACTION
    )

    validation_end = int(
        n * (
            TRAIN_FRACTION
            + VALIDATION_FRACTION
        )
    )

    require(
        train_end > max(HORIZONS),
        "Trening je prekratak.",
    )

    require(
        train_end < validation_end < n,
        "Neispravna hronoloska podela.",
    )

    train_history = states[
        :train_end
    ]

    validation_sources = states[
        train_end - 1:
        validation_end - 1
    ]

    validation_targets = states[
        train_end:
        validation_end
    ]

    pretest_history = states[
        :validation_end
    ]

    test_sources = states[
        validation_end - 1:
        n - 1
    ]

    test_targets = states[
        validation_end:
        n
    ]

    require(
        len(validation_sources)
        == len(validation_targets),
        "Neuskladjen validacioni skup.",
    )

    require(
        len(test_sources)
        == len(test_targets),
        "Neuskladjen test skup.",
    )

    return (
        train_history,
        validation_sources,
        validation_targets,
        pretest_history,
        test_sources,
        test_targets,
    )


# =============================================================================
# PROCESS SINGLE CSV
# =============================================================================

def process_file(path):

    draws = load_csv(
        path
    )

    states = encode_draws(
        draws
    )

    (
        train_history,
        validation_sources,
        validation_targets,
        pretest_history,
        test_sources,
        test_targets,
    ) = chronological_split(
        states
    )

    # -------------------------------------------------------------------------
    # 1. Izbor parametara na validaciji.
    # -------------------------------------------------------------------------

    parameters, validation_nll = select_parameters(
        train_history,
        validation_sources,
        validation_targets,
    )

    # -------------------------------------------------------------------------
    # 2. Nezavisni test.
    #
    # Parametri su prethodno zaključani.
    # Operatori koriste samo istoriju koja prethodi testu.
    # -------------------------------------------------------------------------

    test_model, test_table = fit_quantum_model(
        pretest_history,
        parameters,
    )

    test_nll = evaluate_nll(
        test_table,
        test_sources,
        test_targets,
    )

    require(
        np.isfinite(test_nll),
        f"{path.name}: neispravan TEST NLL.",
    )

    # -------------------------------------------------------------------------
    # 3. Završno učenje na celoj istoriji.
    # -------------------------------------------------------------------------

    final_model, final_table = fit_quantum_model(
        states,
        parameters,
    )

    (
        numbers,
        next_distribution,
        next_log_probability,
        unconstrained_next,
    ) = predict_next(
        final_table,
        states[-1],
    )

    if DETAILS:

        print()
        print(path.name)
        print("Istorijska kola:", len(states))
        print("Trening:", len(train_history))
        print("Validacija:", len(validation_targets))
        print("Test:", len(test_targets))
        print("Branch factor:", parameters.branch_factor)
        print(
            "Preparation angle:",
            parameters.preparation_angle,
        )
        print(
            "Port coupling:",
            parameters.port_coupling,
        )
        print(
            "Power:",
            parameters.power,
        )
        print(
            "Temporal consistency:",
            np.mean(
                final_model.consistency,
                axis=0,
            ),
        )
        print(
            "NEXT log P:",
            next_log_probability,
        )
        print(
            "Unconstrained MAP:",
            format_numbers(unconstrained_next),
        )

    return Result(
        filename=path.name,
        validation_nll=validation_nll,
        test_nll=test_nll,
        next_numbers=numbers,
        parameters=parameters,
        next_distribution=next_distribution,
        operator_signature=final_model.roots.copy(),
        history=states.copy(),
        next_log_probability=next_log_probability,
        unconstrained_next=unconstrained_next,
    )


# =============================================================================
# INTERNAL CHECKS
# =============================================================================

def check_encoding():

    example = np.array(
        [
            [1, 2, 3, 7, 18, 30, 39],
            [2, 5, 8, 13, 21, 34, 38],
            [1, 10, 11, 12, 20, 25, 36],
        ],
        dtype=np.int64,
    )

    encoded = encode_draws(
        example
    )

    for original, masks in zip(
        example,
        encoded,
    ):

        decoded = decode_masks(
            masks
        )

        require(
            decoded == tuple(
                int(x)
                for x in original
            ),
            "Interna provera kodiranja nije uspela.",
        )


def check_temporal_roots():

    phases = np.array(
        [
            -2.90,
            -2.10,
            -1.20,
            -0.30,
            0.40,
            1.10,
            2.20,
            2.80,
        ],
        dtype=np.float64,
    )

    reference = np.diag(
        np.exp(1j * phases)
    )

    for horizon in HORIZONS:

        operator = np.linalg.matrix_power(
            reference,
            horizon,
        )

        root = synchronized_root(
            operator,
            horizon,
            reference,
        )

        require(
            np.allclose(
                root,
                reference,
                atol=1.0e-8,
                rtol=1.0e-8,
            ),
            f"Pogresan izbor spektralne grane h={horizon}.",
        )

        reconstructed = np.linalg.matrix_power(
            root,
            horizon,
        )

        require(
            np.allclose(
                reconstructed,
                operator,
                atol=1.0e-8,
                rtol=1.0e-8,
            ),
            "Interna provera korena nije uspela.",
        )


def check_quantum_interference():

    # Kada su sva četiri operatora identična,
    # sva amplituda mora završiti u kontrolnom modu 00.

    identical = np.stack(
        [IDENTITY.copy() for _ in HORIZONS],
        axis=0,
    )

    circuit = quantum_temporal_circuit(
        identical,
        0.0,
    )

    for source in range(LOCAL_DIM):

        initial = Statevector.from_int(
            source,
            2 ** TOTAL_QUBITS,
        )

        evolved = initial.evolve(
            circuit
        )

        amplitudes = np.asarray(
            evolved.data
        ).reshape(
            4,
            LOCAL_DIM,
        )

        require(
            abs(
                abs(amplitudes[0, source]) ** 2
                - 1.0
            ) < 1.0e-9,
            "Konstruktivna interferencija nije ispravna.",
        )

        require(
            np.sum(
                np.abs(amplitudes[1:]) ** 2
            ) < 1.0e-9,
            "Destruktivna interferencija nije ispravna.",
        )

    # Neidentični operatori.
    # Nezavisna provera direktnim sabiranjem amplituda.

    roots = []

    for index in range(4):

        phases = (
            np.arange(LOCAL_DIM)
            * (index + 1)
            * 0.17
        )

        operator = np.diag(
            np.exp(1j * phases)
        )

        roots.append(operator)

    roots = np.stack(
        roots,
        axis=0,
    )

    angle = math.pi / 3.0

    circuit = quantum_temporal_circuit(
        roots,
        angle,
    )

    preparation = QuantumCircuit(
        DATA_QUBITS
    )

    for qubit in range(DATA_QUBITS):

        preparation.ry(
            angle,
            qubit,
        )

    hadamard = np.array(
        [
            [1.0, 1.0],
            [1.0, -1.0],
        ],
        dtype=np.complex128,
    ) / math.sqrt(2.0)

    control_hadamard = np.kron(
        hadamard,
        hadamard,
    )

    for source in range(LOCAL_DIM):

        local = Statevector.from_int(
            source,
            LOCAL_DIM,
        ).evolve(
            preparation
        ).data

        branches = np.stack(
            [
                operator @ local
                for operator in roots
            ],
            axis=0,
        ) / 2.0

        expected = (
            control_hadamard @ branches
        )

        actual = Statevector.from_int(
            source,
            2 ** TOTAL_QUBITS,
        ).evolve(
            circuit
        ).data.reshape(
            4,
            LOCAL_DIM,
        )

        require(
            np.allclose(
                actual,
                expected,
                atol=1.0e-9,
                rtol=1.0e-9,
            ),
            "Qiskit i direktna interferencija se ne slazu.",
        )


def check_partition_and_map():

    # Mali prostor od 12 brojeva omogućava potpunu
    # enumeraciju svih kombinacija u internoj proveri.

    groups = 4
    required = 7

    base = np.arange(
        1,
        groups * LOCAL_DIM + 1,
        dtype=np.float64,
    ).reshape(
        groups,
        LOCAL_DIM,
    )

    probabilities = (
        0.4
        + np.sin(base * 0.73) ** 2
        + np.cos(base * 0.27) ** 2
    )

    probabilities /= probabilities.sum(
        axis=1,
        keepdims=True,
    )

    partition = float(
        exact_partition_batch(
            probabilities[None, :, :],
            required=required,
        )[0]
    )

    independent = independent_partition(
        probabilities,
        required=required,
    )

    brute_partition = 0.0

    brute_best = -np.inf
    brute_unconstrained = -np.inf

    for numbers in combinations(
        range(1, groups * GROUP_SIZE + 1),
        required,
    ):

        masks = [0] * groups

        for number in numbers:

            group = (
                number - 1
            ) // GROUP_SIZE

            bit = (
                number - 1
            ) % GROUP_SIZE

            masks[group] |= 1 << bit

        mass = math.prod(
            probabilities[group, mask]
            for group, mask in enumerate(masks)
        )

        brute_partition += mass

        score = math.log(
            mass
        )

        brute_unconstrained = max(
            brute_unconstrained,
            score,
        )

        if longest_run(numbers) <= MAX_CONSECUTIVE:

            brute_best = max(
                brute_best,
                score,
            )

    require(
        math.isclose(
            partition,
            brute_partition,
            rel_tol=1.0e-10,
            abs_tol=1.0e-12,
        ),
        "DP particija se ne slaze sa enumeracijom.",
    )

    require(
        math.isclose(
            partition,
            independent,
            rel_tol=1.0e-10,
            abs_tol=1.0e-12,
        ),
        "Polinomska normalizacija nije ispravna.",
    )

    numbers, score, masks = exact_global_map(
        probabilities,
        required=required,
        max_run=MAX_CONSECUTIVE,
    )

    require(
        math.isclose(
            score,
            brute_best,
            rel_tol=1.0e-10,
            abs_tol=1.0e-10,
        ),
        "Ograniceni globalni MAP nije ispravan.",
    )

    require(
        longest_run(numbers) <= MAX_CONSECUTIVE,
        "MAP nije ispostovao ogranicenje niza.",
    )

    free_score = independent_unconstrained_score(
        probabilities,
        required=required,
    )

    require(
        math.isclose(
            free_score,
            brute_unconstrained,
            rel_tol=1.0e-10,
            abs_tol=1.0e-10,
        ),
        "Neograniceni globalni MAP nije ispravan.",
    )


def check_boundary_cases():

    # Deterministički slučaj sa jedinom mogućom kombinacijom.

    expected = (
        1,
        4,
        7,
        10,
        13,
        16,
        19,
    )

    masks = np.zeros(
        N_GROUPS,
        dtype=np.int64,
    )

    for number in expected:

        group = (
            number - 1
        ) // GROUP_SIZE

        bit = (
            number - 1
        ) % GROUP_SIZE

        masks[group] |= 1 << bit

    probabilities = np.zeros(
        (N_GROUPS, LOCAL_DIM),
        dtype=np.float64,
    )

    probabilities[
        np.arange(N_GROUPS),
        masks,
    ] = 1.0

    partition = exact_partition_batch(
        probabilities[None, :, :]
    )[0]

    require(
        abs(partition - 1.0) < 1.0e-12,
        "Deterministicka normalizacija nije ispravna.",
    )

    numbers, score, _ = exact_global_map(
        probabilities
    )

    require(
        numbers == expected,
        "Deterministicki MAP nije ispravan.",
    )

    require(
        abs(score) < 1.0e-12,
        "Deterministicka masa nije jednaka jedan.",
    )

    # Nije moguće dobiti sedam brojeva ako je svaka
    # grupa deterministički prazna.

    empty = np.zeros_like(
        probabilities
    )

    empty[:, 0] = 1.0

    zero_partition = exact_partition_batch(
        empty[None, :, :]
    )[0]

    require(
        zero_partition == 0.0,
        "Neispravna particija nemoguceg dogadjaja.",
    )


def run_internal_checks():

    check_encoding()

    check_temporal_roots()

    check_quantum_interference()

    check_partition_and_map()

    check_boundary_cases()


# =============================================================================
# DUPLICATE NEXT DIAGNOSTICS
# =============================================================================

def check_duplicate_results(results):

    for first, second in combinations(
        results,
        2,
    ):

        if first.next_numbers != second.next_numbers:
            continue

        same_history = np.array_equal(
            first.history,
            second.history,
        )

        root_difference = float(
            np.max(
                np.abs(
                    first.operator_signature
                    - second.operator_signature
                )
            )
        )

        distribution_difference = float(
            np.max(
                np.abs(
                    first.next_distribution
                    - second.next_distribution
                )
            )
        )

        print()
        print("PROVERA ISTOG NEXT REZULTATA")
        print(first.filename)
        print(second.filename)

        if same_history:

            print("Ulazne istorije su identicne.")

        elif root_difference < 1.0e-11:

            print("Razlicite istorije daju iste operatore.")
            print("Potrebna je provera degeneracije modela.")

        elif distribution_difference < 1.0e-11:

            print("Operatori se razlikuju.")
            print("Prediktivne raspodele su numericki jednake.")

        else:

            print("Razliciti operatori i kvantne raspodele.")
            print("Zajednicki MAP maksimum.")

        if DETAILS:

            print(
                "Operator difference:",
                root_difference,
            )

            print(
                "Distribution difference:",
                distribution_difference,
            )


# =============================================================================
# OUTPUT
# =============================================================================

def format_numbers(numbers):

    return " ".join(
        f"{number:02d}"
        for number in numbers
    )


def print_header():

    print("=" * 66)
    print("Quantum Temporal Operator Roots V1")
    print("52 Unitary Operators | Horizons 1, 2, 4, 8")
    print("Spectral Branch Synchronization | Qiskit 5 Qubits")
    print("Coherent Interference | Exact Global MAP")
    print("=" * 66)


def print_result(result):

    print()

    print(result.filename)

    print(
        f"VALIDACIJA | NLL {result.validation_nll:.8f}"
    )

    print(
        f"TEST       | NLL {result.test_nll:.8f}"
    )

    print(
        f"NEXT       | {format_numbers(result.next_numbers)}"
    )


# =============================================================================
# MAIN
# =============================================================================

def main():

    print_header()

    require(
        len(FILES) == 3,
        "Potrebna su tacno tri CSV fajla.",
    )

    require(
        len(set(FILES)) == 3,
        "CSV putanje moraju biti razlicite.",
    )

    for path in FILES:

        if not path.is_file():

            raise FileNotFoundError(
                f"CSV nije pronadjen: {path}"
            )

    run_internal_checks()

    results = []

    for path in FILES:

        result = process_file(
            path
        )

        results.append(
            result
        )

        print_result(
            result
        )

    require(
        len(results) == 3,
        "Nisu obradjena sva tri CSV fajla.",
    )

    check_duplicate_results(
        results
    )

    print()
    print("=" * 66)


if __name__ == "__main__":

    main()



"""
==================================================================
Quantum Temporal Operator Roots V1
52 Unitary Operators | Horizons 1, 2, 4, 8
Spectral Branch Synchronization | Qiskit 5 Qubits
Coherent Interference | Exact Global MAP
==================================================================

loto7_4744_k103.csv
VALIDACIJA | NLL 16.54883988
TEST       | NLL 16.55203037
NEXT       | 05 06 07 28 29 37 39

loto7_4744_k103_loto_2994.csv
VALIDACIJA | NLL 16.54743336
TEST       | NLL 16.54786639
NEXT       | 02 08 10 13 15 34 39

loto7_4744_k103_loto_plus_1750.csv
VALIDACIJA | NLL 16.54984306
TEST       | NLL 16.54942174
NEXT       | 01 02 04 28 30 34 38

==================================================================
"""



"""
Kobayashi razmatra razliku između diskretne evolucije (y_{n+1}=Ay_n) i evolucije pomoću stepena operatora (A^t). 

Za NEXT izdvajam novu ideju — kvantnu vremensku konzistentnost.
- Učenje kvantnih operatora prelaza za 1, 2, 4 i 8 kola.
- Izdvajanje jednokoračnih operatora preko njihovih matričnih korena.
- Izbor grana korena prema istorijskoj konzistentnosti.
- Qiskit interferencija različitih vremenskih evolucija.
- Zajednička prediktivna raspodela sedam brojeva.


- Četiri vremenska horizonta — 1, 2, 4 i 8 kola.
- Učenje 52 unitarna operatora.
- Izbor grana matričnih korena prema vremenskoj konzistentnosti.
- Qiskit simulacija sa 5 kubita i koherentnom interferencijom.
- Zajednička raspodela kombinacija i tačan globalni MAP.
- Bez klasičnog ML regresora.

Kvantne amplitude direktno određuju prediktivnu raspodelu. 
Klasični deo obavlja numeričko određivanje operatora, izbor parametara, normalizaciju i dekodiranje.

Ugrađene su nezavisne provere matričnih korena, Qiskit interferencije, normalizacije i globalnog maksimuma potpunom enumeracijom manjeg prostora.

Model koristi 13 fiksnih grupa po tri broja. 
Zavisnosti unutar grupa uči direktno, a između grupa povezuje raspodele uslovom izbora tačno sedam brojeva. 
To je strukturno ograničenje ove V1 verzije.
"""

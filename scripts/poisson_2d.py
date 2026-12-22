"""Pooled and full-interface finite-element baselines for inverse 2D Poisson."""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import csc_matrix, diags, kron
from scipy.sparse.linalg import splu


FIELDS = (
    "case", "seed", "method", "nx", "ny", "trace_dofs", "relative_field_l2",
    "relative_source_l2", "heldout_node_rmse", "objective", "interface_flux_inf",
    "max_field_difference_from_pooled", "max_source_difference_from_pooled",
    "payload_bytes",
)
REFINEMENT_FIELDS = ("case", "nx", "ny", "relative_forward_l2", "order_from_previous")
RTOL = 1e-9
ATOL = 1e-10


@dataclass(frozen=True)
class Grid:
    nx: int
    ny: int
    split: int

    def __post_init__(self):
        if not 2 <= self.split <= self.nx - 2 or self.ny < 3:
            raise ValueError("The interface and both regions need interior nodes.")

    @property
    def widths(self):
        return np.array([self.split, self.nx - self.split]) / self.nx


def line_matrices(length, element_weights):
    """Assemble weighted 1D P1 stiffness and mass on a uniform line mesh."""
    h = length / len(element_weights)
    weights = np.pad(element_weights, 1)
    diagonal = weights[:-1] + weights[1:]
    stiffness = diags((-element_weights / h, diagonal / h, -element_weights / h),
                      (-1, 0, 1), format="csc")
    mass = diags((element_weights * h / 6, diagonal * h / 3, element_weights * h / 6),
                 (-1, 0, 1), format="csc")
    return stiffness, mass


def sine_loads(ny, modes):
    """Integrate sine forcing against the y-direction basis functions."""
    points, weights = np.polynomial.legendre.leggauss(8)
    xi = (points + 1) / 2
    y = (np.arange(ny)[:, None] + xi) / ny
    values = np.sin(np.pi * y[:, :, None] * modes) * weights[None, :, None] / (2 * ny)
    loads = np.zeros((ny + 1, len(modes)))
    loads[:-1] += np.einsum("eqm,q->em", values, 1 - xi)
    loads[1:] += np.einsum("eqm,q->em", values, xi)
    return loads


def assemble_q1(length, conductivity, source_support, y_load):
    """Assemble a rectangular Q1 operator with x-fast node ordering."""
    nx = len(conductivity)
    ny = y_load.shape[0] - 1
    kx, mx = line_matrices(length, conductivity)
    ky, my = line_matrices(1.0, np.ones(ny))
    stiffness = (kron(my, kx, format="csc") + kron(ky, mx, format="csc")).tocsc()
    return stiffness, assemble_loads(length, source_support, y_load)


def assemble_loads(length, source_support, y_load):
    nx = source_support.shape[0]
    x_load = np.zeros((nx + 1, source_support.shape[1]))
    x_load[:-1] += source_support * (length / (2 * nx))
    x_load[1:] += source_support * (length / (2 * nx))
    return np.column_stack([
        np.kron(y_load, x_load[:, i:i + 1]) for i in range(x_load.shape[1])
    ])


def modulated_line_matrices(ny, base, terms):
    """Integrate the P1 stiffness and mass with a positive cosine conductivity."""
    points, weights = np.polynomial.legendre.leggauss(8)
    xi = (points + 1) / 2
    y = (np.arange(ny)[:, None] + xi) / ny
    profile = np.ones_like(y)
    for mode, amplitude in terms:
        profile += amplitude * np.cos(mode * np.pi * y)
    values = base * profile * weights / 2
    edge = ny * values.sum(axis=1)
    diagonal = np.pad(edge, (0, 1)) + np.pad(edge, (1, 0))
    stiffness = diags((-edge, diagonal, -edge), (-1, 0, 1), format="csc")
    left = values @ (1 - xi)**2 / ny
    right = values @ xi**2 / ny
    cross = values @ (xi * (1 - xi)) / ny
    mass = diags((cross, np.pad(left, (0, 1)) + np.pad(right, (1, 0)), cross),
                 (-1, 0, 1), format="csc")
    return stiffness, mass


def tensor_source_loads(length, support, y_load, x_modes, reverse, coefficients):
    """Integrate stripwise cosine-by-sine sources, in x-mode then y-mode order."""
    nx = support.shape[0]
    points, weights = np.polynomial.legendre.leggauss(8)
    xi = (points + 1) / 2
    columns = []
    combined = np.zeros((len(y_load), nx + 1))
    for side, indicator in enumerate(support.T):
        cells = np.flatnonzero(indicator)
        start, stop = cells[0], cells[-1] + 1
        x = (np.arange(len(cells))[:, None] + xi) / len(cells)
        if reverse[side]:
            x = 1 - x
        values = np.cos(np.pi * x[:, :, None] * x_modes) * weights[None, :, None] * (length / (2 * nx))
        load = np.zeros((nx + 1, len(x_modes)))
        load[start:stop] += np.einsum("eqm,q->em", values, 1 - xi)
        load[start + 1:stop + 1] += np.einsum("eqm,q->em", values, xi)
        if coefficients is None:
            columns.extend(np.kron(y_load, load[:, mode:mode + 1]) for mode in range(len(x_modes)))
        else:
            combined += y_load @ coefficients[side].reshape(len(x_modes), -1).T @ load.T
    return np.column_stack(columns) if coefficients is None else combined.reshape(-1, 1)


def assemble_modulated_q1(length, conductivity, support, y_load, modulation,
                          x_modes=None, reverse=None, coefficients=None):
    """Assemble x-strip indicators times y-dependent material profiles."""
    terms = []
    for indicator, base, profile in zip(support.T, conductivity, modulation, strict=True):
        kx, mx = line_matrices(length, indicator.astype(float))
        ky, my = modulated_line_matrices(y_load.shape[0] - 1, base, profile)
        terms.append(kron(my, kx, format="csc") + kron(ky, mx, format="csc"))
    loads = (assemble_loads(length, support, y_load) if x_modes is None
             else tensor_source_loads(length, support, y_load, x_modes, reverse, coefficients))
    return sum(terms).tocsc(), loads


def exact_field(grid, conductivity, modes, sources):
    """Continuum sine-mode solution with a conservative prescribed source."""
    wave = np.pi * modes
    widths = grid.widths[:, None]
    trace = (
        np.sum(sources * np.tanh(wave * widths / 2) / wave, axis=0)
        / np.sum(conductivity[:, None] * wave / np.tanh(wave * widths), axis=0)
    )
    sine = np.sin(np.linspace(0, 1, grid.ny + 1)[:, None] * wave)
    pieces = []
    for side, cells in enumerate((grid.split, grid.nx - grid.split)):
        width = grid.widths[side]
        s = np.linspace(0, width, cells + 1)[:, None]
        harmonic = np.sinh(wave * s) / np.sinh(wave * width)
        particular = 1 - np.cosh(wave * (s - width / 2)) / np.cosh(wave * width / 2)
        profiles = trace * harmonic + sources[side] * particular / (conductivity[side] * wave**2)
        pieces.append(sine @ profiles.T)
    field = join_regions(pieces)
    field[[0, -1], :] = 0.0
    return field


def join_regions(regions):
    """Join fields oriented from their outer boundary toward the interface."""
    return np.column_stack((regions[0], regions[1][:, -2::-1]))


def global_responses(grid, conductivity, y_load, modulation=None, x_modes=None, coefficients=None):
    """Solve globally assembled Dirichlet PDEs for each unit source."""
    support = np.arange(grid.nx) >= grid.split
    source_support = np.column_stack((~support, support))
    if modulation is None and x_modes is None:
        operator, loads = assemble_q1(1.0, conductivity[support.astype(int)], source_support, y_load)
    else:
        profiles = ((), ()) if modulation is None else modulation
        operator, loads = assemble_modulated_q1(1.0, conductivity, source_support, y_load, profiles,
                                                x_modes, (False, True), coefficients)
    nodes = np.arange((grid.ny + 1) * (grid.nx + 1)).reshape(grid.ny + 1, grid.nx + 1)
    interior = nodes[1:-1, 1:-1].ravel()
    response = np.zeros_like(loads)
    response[interior] = splu(operator[interior][:, interior]).solve(loads[interior])
    return response.reshape(grid.ny + 1, grid.nx + 1, -1)


@dataclass(frozen=True)
class Region:
    source_field: np.ndarray
    trace_field: np.ndarray
    reaction_rows: csc_matrix
    reaction_loads: np.ndarray

    def field(self, source, trace):
        return self.source_field @ source + self.trace_field @ trace

    def reaction(self, field, source):
        return self.reaction_rows @ field.ravel() - self.reaction_loads @ source

    def interface_maps(self):
        """Return source and trace maps for the outward nodal reactions."""
        source = self.source_field.reshape(-1, self.source_field.shape[-1])
        trace = self.trace_field.reshape(-1, self.trace_field.shape[-1])
        return self.reaction_rows @ source - self.reaction_loads, self.reaction_rows @ trace


def regional_response(nx, width, conductivity, y_load, modulation=None, x_modes=None):
    """Solve a region with all internal interface values retained as degrees of freedom."""
    ny = y_load.shape[0] - 1
    support = np.ones((nx, 1))
    if modulation is None and x_modes is None:
        operator, loads = assemble_q1(width, np.full(nx, conductivity), support, y_load)
    else:
        profiles = [()] if modulation is None else [modulation]
        operator, loads = assemble_modulated_q1(width, [conductivity], support, y_load, profiles,
                                                x_modes, (False,))
    nodes = np.arange((ny + 1) * (nx + 1)).reshape(ny + 1, nx + 1)
    interior = nodes[1:-1, 1:-1].ravel()
    interface = nodes[1:-1, -1]
    q = len(interface)
    rhs = np.column_stack((loads[interior], -operator[interior][:, interface].toarray()))
    local = splu(operator[interior][:, interior]).solve(rhs)
    responses = np.zeros((loads.shape[0], local.shape[1]))
    responses[interior] = local
    responses[interface, -q:] = np.eye(q)
    shape = (ny + 1, nx + 1, -1)
    return Region(responses[:, :-q].reshape(shape), responses[:, -q:].reshape(shape),
                  operator[interface], loads[interface])


@dataclass(frozen=True)
class Sensors:
    y: np.ndarray
    x: np.ndarray
    values: np.ndarray


def make_sensors(grid, case, truth, seed):
    placement = np.random.default_rng(case["sensor_seed"])
    noise = np.random.default_rng(seed)
    sensors = []
    for side, cells in enumerate((grid.split, grid.nx - grid.split)):
        choices = (cells - 1) * (grid.ny - 1)
        ids = np.sort(placement.choice(choices, size=case["sensor_counts"][side], replace=False))
        y, x = np.divmod(ids, cells - 1)
        y, x = y + 1, x + 1
        global_x = x if side == 0 else grid.nx - x
        values = truth[y, global_x] + noise.normal(0, case["noise_std"][side], size=len(x))
        sensors.append(Sensors(y, x, values))
    return sensors


def pooled_fit(response, grid, sensors, ridge):
    rows = np.vstack((response[sensors[0].y, sensors[0].x],
                      response[sensors[1].y, grid.nx - sensors[1].x]))
    values = np.concatenate([site.values for site in sensors])
    coefficients, _, rank, _ = np.linalg.lstsq(
        np.vstack((rows, np.sqrt(ridge) * np.eye(rows.shape[1]))),
        np.concatenate((values, np.zeros(rows.shape[1]))), rcond=None,
    )
    if rank != rows.shape[1]:
        raise ValueError("The pooled inverse problem is rank deficient. Increase ridge or coverage.")
    return coefficients.reshape(2, -1), response @ coefficients


@dataclass(frozen=True)
class LocalSystem:
    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    d: np.ndarray
    e: np.ndarray


def local_system(region, sensors, ridge):
    """Assemble the uncondensed inverse KKT blocks from one site's sensors."""
    U = region.source_field[sensors.y, sensors.x]
    H = region.trace_field[sensors.y, sensors.x]
    F, G = region.interface_maps()
    A = U.T @ U + ridge * np.eye(U.shape[1])
    B = np.column_stack((U.T @ H, F.T))
    C = np.block([[H.T @ H, G.T], [G, np.zeros_like(G)]])
    return LocalSystem(A, B, C, U.T @ sensors.values,
                       np.concatenate((H.T @ sensors.values, np.zeros(H.shape[1]))))


def pack_summary(K, rhs, dtype=">f8"):
    """Serialize an upper triangle followed by its right-hand side."""
    upper = np.triu_indices(K.shape[0])
    return np.concatenate((K[upper], rhs)).astype(dtype).tobytes()


def local_summary(region, sensors, ridge):
    """Build the regional KKT Schur contribution and keep recovery data local."""
    system = local_system(region, sensors, ridge)
    eliminated = np.linalg.solve(system.A, np.column_stack((system.B, system.d)))
    K = system.C - system.B.T @ eliminated[:, :-1]
    rhs = system.e - system.B.T @ eliminated[:, -1]
    return pack_summary(K, rhs), eliminated


def coordinate(messages, trace_dofs):
    """Combine symmetric packed blocks without observing sensor rows or local sources."""
    dimension = 2 * trace_dofs
    upper = np.triu_indices(dimension)
    size = len(upper[0])
    total = np.sum([np.frombuffer(payload, dtype=">f8") for payload in messages], axis=0)
    if total.size != size + dimension:
        raise ValueError("Unexpected full-interface payload length.")
    matrix = np.zeros((dimension, dimension))
    matrix[upper] = total[:size]
    matrix[(upper[1], upper[0])] = total[:size]
    return np.linalg.solve(matrix, total[size:]).astype(">f8").tobytes()


def check_equivalence(pooled, full, pooled_objective, full_objective, fluxes):
    for name, reference, candidate in (
        ("sources", pooled[0], full[0]),
        ("all field nodes, including the trace", pooled[1], full[1]),
        ("inverse objective", pooled_objective, full_objective),
    ):
        if not np.allclose(reference, candidate, rtol=RTOL, atol=ATOL):
            maximum_error = np.max(np.abs(reference - candidate))
            raise ArithmeticError(f"Pooled/full-interface mismatch in {name}: {maximum_error:.3g}")
    if max(fluxes) > ATOL:
        raise ArithmeticError(f"Pooled or full-interface nodal flux residual exceeds {ATOL:g}.")


def read_modulation(case):
    profiles = case.get("conductivity_modulation")
    if profiles is None:
        return None
    if len(profiles) != 2:
        raise ValueError("Conductivity modulation needs one profile per site.")
    for terms in profiles:
        for mode, amplitude in terms:
            if type(mode) is not int or mode <= 0 or not np.isfinite(amplitude):
                raise ValueError("Conductivity harmonics need positive integer modes and finite amplitudes.")
        if sum(abs(amplitude) for _, amplitude in terms) >= 1:
            raise ValueError("The sum of absolute modulation amplitudes must be below one.")
    return profiles


def forward_field(grid, conductivity, modes, sources, modulation, x_modes):
    y_load = sine_loads(grid.ny, modes)
    if x_modes is not None:
        return global_responses(grid, conductivity, y_load, modulation, x_modes, sources)[..., 0]
    return global_responses(grid, conductivity, y_load, modulation) @ sources.ravel()


def fine_reference(case, conductivity, modes, sources, modulation, x_modes=None):
    """Solve the forward problem at the true sources on a nested fine Q1 mesh."""
    factor = case["reference_factor"]
    if type(factor) is not int or factor < 2:
        raise ValueError("The fine reference factor must be an integer of at least two.")
    grid = Grid(*(factor * cells for cells in case["mesh"]))
    return grid, forward_field(grid, conductivity, modes, sources, modulation, x_modes)


def sample_reference(grid, fine_grid, field):
    if (fine_grid.nx % grid.nx or fine_grid.ny % grid.ny
            or grid.split * fine_grid.nx != fine_grid.split * grid.nx):
        raise ValueError("The grid and interface must be nested in the fine reference.")
    return field[::fine_grid.ny // grid.ny, ::fine_grid.nx // grid.nx]


@dataclass(frozen=True)
class PreparedCase:
    grid: Grid
    truth_sources: np.ndarray
    truth: np.ndarray
    response: np.ndarray
    regions: list[Region]


def source_space(case, modes):
    """Read supplied sources or generate the larger tensor-basis source pair."""
    if "source_x_modes" not in case:
        return None, np.array(case["true_sources"], dtype=float)
    raw_modes = case["source_x_modes"]
    if (not raw_modes or any(type(mode) is not int or mode < 0 for mode in raw_modes)
            or len(set(raw_modes)) != len(raw_modes)):
        raise ValueError("The x-direction cosine modes must be distinct nonnegative integers.")
    x_modes = np.array(raw_modes)
    rng = np.random.default_rng(case["source_seed"])
    scales = np.asarray(case["source_scale"], dtype=float)
    if scales.shape != (2,) or not np.all(np.isfinite(scales)) or np.any(scales <= 0):
        raise ValueError("The tensor source scale must be positive at both sites.")
    coefficients = rng.normal(size=(2, len(x_modes), len(modes)))
    decay = (1 + x_modes[:, None])**0.7 * np.sqrt(modes)
    return x_modes, (coefficients * scales[:, None, None] / decay).reshape(2, -1)


def prepare_case(case, modes):
    """Use the same discrete problem and sensor reference for both 2D entry points."""
    grid = Grid(*case["mesh"])
    conductivity = np.array(case["conductivity"], dtype=float)
    x_modes, truth_sources = source_space(case, modes)
    source_count = len(modes) if x_modes is None else len(modes) * len(x_modes)
    ridge = case["ridge"]
    if (conductivity.shape != (2,) or not np.all(np.isfinite(conductivity))
            or np.any(conductivity <= 0) or not np.isfinite(ridge) or ridge < 0
            or truth_sources.shape != (2, source_count) or not np.all(np.isfinite(truth_sources))
            or not np.any(truth_sources)):
        raise ValueError("Require positive conductivities, nonnegative ridge, and two nonzero-source profiles.")
    modulation = read_modulation(case)
    if modulation is None and x_modes is None:
        truth = exact_field(grid, conductivity, modes, truth_sources)
    else:
        truth = sample_reference(grid, *fine_reference(case, conductivity, modes, truth_sources, modulation, x_modes))
    y_load = sine_loads(grid.ny, modes)
    response = global_responses(grid, conductivity, y_load, modulation, x_modes)
    profiles = (None, None) if modulation is None else modulation
    regions = [regional_response(nx, width, a, y_load, profile, x_modes) for nx, width, a, profile in
               zip((grid.split, grid.nx - grid.split), grid.widths, conductivity, profiles, strict=True)]
    return PreparedCase(grid, truth_sources, truth, response, regions)


def evaluate_case(case, modes):
    problem = prepare_case(case, modes)
    grid, truth_sources, truth = problem.grid, problem.truth_sources, problem.truth
    response, regions = problem.response, problem.regions
    ridge = case["ridge"]
    q = grid.ny - 1
    for seed in case["seeds"]:
        sensors = make_sensors(grid, case, truth, seed)
        pooled_sources, pooled_field = pooled_fit(response, grid, sensors, ridge)
        summaries, elimination = zip(*(local_summary(region, site, ridge)
                                        for region, site in zip(regions, sensors, strict=True)))
        reply = coordinate(summaries, q)
        z = np.frombuffer(reply, dtype=">f8")
        full_sources = np.stack([block[:, -1] - block[:, :-1] @ z for block in elimination])
        local_sources = np.stack([block[:, -1] for block in elimination])
        candidates = [("pooled_fem", pooled_sources, pooled_field, None)]
        for name, sources, trace, sent in (
            ("full_interface", full_sources, z[:q], sum(map(len, summaries)) + 2 * len(reply)),
            ("local_zero_trace", local_sources, np.zeros(q), 0),
        ):
            field = join_regions([region.field(source, trace)
                                  for region, source in zip(regions, sources, strict=True)])
            candidates.append((name, sources, field, sent))
        heldout = np.zeros_like(truth, dtype=bool)
        heldout[1:-1, 1:-1] = True
        heldout[:, grid.split] = False
        if not np.any(heldout):
            raise ValueError("At least one non-sensor evaluation node is required.")
        objectives, fluxes, rows = [], [], []
        for name, sources, field, sent in candidates:
            pieces = [field[:, :grid.split + 1], field[:, grid.split:][:, ::-1]]
            objective = 0.5 * (ridge * np.sum(sources**2) + sum(
                np.sum((piece[site.y, site.x] - site.values)**2)
                for piece, site in zip(pieces, sensors, strict=True)
            ))
            flux = np.max(np.abs(sum(region.reaction(piece, source)
                                    for region, piece, source in zip(regions, pieces, sources, strict=True))))
            objectives.append(objective)
            fluxes.append(flux)
            rows.append((
                case["name"], seed, name, grid.nx, grid.ny, q,
                np.linalg.norm(field - truth) / np.linalg.norm(truth),
                np.linalg.norm(np.sqrt(grid.widths[:, None]) * (sources - truth_sources))
                / np.linalg.norm(np.sqrt(grid.widths[:, None]) * truth_sources),
                np.sqrt(np.mean((field[heldout] - truth[heldout])**2)), objective, flux,
                np.max(np.abs(field - pooled_field)), np.max(np.abs(sources - pooled_sources)), sent,
            ))
        check_equivalence((pooled_sources, pooled_field), (full_sources, candidates[1][2]),
                          *objectives[:2], fluxes[:2])
        yield from rows


def refine(case, meshes, modes):
    previous = None
    conductivity = np.array(case["conductivity"])
    x_modes, sources = source_space(case, modes)
    modulation = read_modulation(case)
    reference = (None if modulation is None and x_modes is None else
                 fine_reference(case, conductivity, modes, sources, modulation, x_modes))
    for mesh in meshes:
        grid = Grid(*mesh)
        if reference is not None and (grid.nx >= reference[0].nx or grid.ny >= reference[0].ny):
            raise ValueError("Refinement grids must be coarser than the fine reference.")
        truth = (exact_field(grid, conductivity, modes, sources)
                 if reference is None else sample_reference(grid, *reference))
        field = forward_field(grid, conductivity, modes, sources, modulation, x_modes)
        error = np.linalg.norm(field - truth) / np.linalg.norm(truth)
        h = max(1 / grid.nx, 1 / grid.ny)
        rate = None if previous is None else np.log(previous[1] / error) / np.log(previous[0] / h)
        yield case["name"], grid.nx, grid.ny, error, rate
        previous = h, error


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows([format(value, ".12g") if isinstance(value, float) else value for value in row]
                         for row in rows)
    print(f"Wrote {len(rows)} rows to {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--refinement-output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    raw_modes = config["modes"]
    if (not raw_modes or any(type(mode) is not int or mode <= 0 for mode in raw_modes)
            or len(set(raw_modes)) != len(raw_modes)):
        raise ValueError("The sine modes must be distinct positive integers.")
    modes = np.array(raw_modes)
    rows = [row for case in config["cases"] for row in evaluate_case(case, modes)]
    refinement = config["refinement"]
    case = next(case for case in config["cases"] if case["name"] == refinement["case"])
    convergence = list(refine(case, refinement["meshes"], modes))
    write_csv(args.output, FIELDS, rows)
    write_csv(args.refinement_output, REFINEMENT_FIELDS, convergence)


if __name__ == "__main__":
    main()

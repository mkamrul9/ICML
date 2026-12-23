"""Versioned new-row exchange and incremental local factors for retained sources."""

import argparse
import hashlib
import json
import platform
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg import cholesky, solve_triangular

from poisson_2d import prepare_case, write_csv
from poisson_2d_adaptive import CONTROL, SITES, Checkpoint, Cost, build_policies, choose_action, prepare_fits, probe_cost
from poisson_2d_coefficient_ports import LABEL, coefficient_setup
from poisson_2d_conservative import FLUX_TOL, SUMMARY_FIELDS, FixedResult, aggregate, fixed_summary, measure
from poisson_2d_joint import DECISION_FIELDS, FIT_FIELDS, FIXED_FIELDS, HEADER, Recovery, coordinate, joint_setup, packet_from_basis
from poisson_2d_joint_retained import RetainedJointState, basis_products, run_benchmark as retained_benchmark


PREFIX = "poisson_2d_hard_joint_rows_pcg"
COMMAND = struct.Struct("!IHH")
UPLOAD = struct.Struct("!IHH")
REPLY = struct.Struct("!I")
WIRE = ">f8"


def recovery_products(q, m, width):
    k = width
    return k*2*q + k*(k-1)//2 + m*k


def append_products(q, m, old, added):
    a, d, n = old, added, 2*q
    return (m*m*d + m*a*d + m*d*d + a*(a-1)*d//2 + d*d*a
            + d*(d-1)*(d+1)//6 + m*d*n + m*d + d*a*(n+1)
            + d*(d-1)*(n+1)//2)


def append_recovery(system, basis, previous):
    """Append a block Cholesky factor while preserving all old whitened rows."""
    if previous is None:
        return packet_from_basis(system, basis)[1]
    a, k = previous.basis.shape[1], basis.shape[1]
    if k < a or not np.array_equal(basis[:, :a], previous.basis):
        raise ValueError("Cached factors require an unchanged leading source basis.")
    d = k-a
    if not d:
        return previous
    V = basis[:, a:]
    AV = system.A @ V
    cross = previous.basis.T @ AV
    lower = solve_triangular(previous.factor, cross, lower=True).T
    diagonal = V.T @ AV - lower @ lower.T
    added_factor = cholesky((diagonal+diagonal.T)*0.5, lower=True)
    added_response = solve_triangular(added_factor, V.T @ system.B-lower @ previous.response, lower=True)
    added_load = solve_triangular(added_factor, V.T @ system.d-lower @ previous.load, lower=True)
    factor = np.block([[previous.factor, np.zeros((a, d))], [lower, added_factor]])
    return Recovery(basis, factor, np.vstack((previous.response, added_response)),
                    np.r_[previous.load, added_load])


def snapshot(system, recovery):
    q = system.B.shape[1]//2
    return HEADER.pack(recovery.basis.shape[1])+np.r_[
        recovery.response.ravel(), recovery.load, system.e[:q]].astype(WIRE).tobytes()


class FactorRowState(RetainedJointState):
    def __init__(self, region, system, basis):
        super().__init__(region, system, basis)
        self.sequence = 0
        self.sent_width = 0
        self.last_upload = None

    def advance_rows(self, command):
        sequence, rank, steps = COMMAND.unpack(command)
        if sequence != self.sequence:
            raise ValueError("Client command sequence mismatch.")
        old = self.source_basis.shape[1]
        if old != self.sent_width:
            raise ValueError("Client factor width differs from its sent state.")
        work = self.advance_basis(rank, steps)
        self.recovery = append_recovery(self.system, self.source_basis, self.recovery)
        k = self.source_basis.shape[1]
        rows = np.column_stack((self.recovery.response[old:], self.recovery.load[old:]))
        values = rows.ravel()
        if sequence == 0:
            values = np.r_[values, self.system.e[:self.basis.shape[0]]]
        packet = UPLOAD.pack(sequence, old, k)+values.astype(WIRE).tobytes()
        q, m = self.basis.shape[0], len(self.system.d)
        work += append_products(q, m, old, k-old)+recovery_products(q, m, k)
        self.sequence += 1
        self.sent_width = k
        self.last_upload = packet
        return packet, work

    def recover_reply(self, reply):
        if len(reply) != REPLY.size+16*self.basis.shape[0]:
            raise ValueError("Client reply length mismatch.")
        sequence, = REPLY.unpack(reply[:REPLY.size])
        if sequence != self.sequence-1:
            raise ValueError("Client reply sequence mismatch.")
        z = np.frombuffer(reply[REPLY.size:], dtype=WIRE)
        return self.recovery.source(z)

    def probe_rows(self, source, z, request):
        sequence, start, end = COMMAND.unpack(request)
        if sequence != self.sequence:
            raise ValueError("Probe sequence mismatch.")
        return REPLY.pack(sequence)+self.probe(source, z, start, end)


class FactorRowCache:
    """One synchronous fit, with atomic validation and per-site row caches."""
    def __init__(self, matrix, source_size, sites=SITES):
        self.matrix = matrix.copy()
        self.rhs = np.zeros(len(matrix))
        self.q = len(matrix)//2
        self.source_size = source_size
        self.sequence = 0
        self.widths = [0]*sites
        self.responses = [np.empty((0, len(matrix))) for _ in range(sites)]
        self.loads = [np.empty(0) for _ in range(sites)]
        self.trace_rhs = [None]*sites

    def solve(self, packets):
        if len(packets) != len(self.widths):
            raise ValueError("A checkpoint needs one upload from every site.")
        decoded = []
        for i, packet in enumerate(packets):
            if len(packet) < UPLOAD.size:
                raise ValueError("Truncated factor-row header.")
            sequence, old, new = UPLOAD.unpack(packet[:UPLOAD.size])
            if sequence != self.sequence or old != self.widths[i] or not old <= new <= self.source_size:
                raise ValueError("Stale sequence or invalid cached source width.")
            count = (new-old)*(2*self.q+1)+(self.q if sequence == 0 else 0)
            if len(packet) != UPLOAD.size+8*count:
                raise ValueError("Factor-row payload length mismatch.")
            values = np.frombuffer(packet[UPLOAD.size:], dtype=WIRE)
            if not np.all(np.isfinite(values)):
                raise ValueError("Nonfinite factor-row payload.")
            rows = values[:(new-old)*(2*self.q+1)].reshape(new-old, 2*self.q+1)
            e = values[-self.q:] if sequence == 0 else self.trace_rhs[i]
            decoded.append((new, rows[:, :-1], rows[:, -1], e))
        matrix, rhs = self.matrix.copy(), self.rhs.copy()
        for new, P, h, e in decoded:
            matrix -= P.T @ P
            rhs -= P.T @ h
            if self.sequence == 0:
                rhs[:self.q] += e
        z = np.linalg.solve((matrix+matrix.T)*0.5, rhs)
        if not np.all(np.isfinite(z)):
            raise ArithmeticError("Factor-row solve is nonfinite.")
        reply = REPLY.pack(self.sequence)+z.astype(WIRE).tobytes()
        for i, (new, P, h, e) in enumerate(decoded):
            self.responses[i] = np.vstack((self.responses[i], P))
            self.loads[i] = np.r_[self.loads[i], h]
            self.trace_rhs[i] = e.copy()
            self.widths[i] = new
        self.matrix, self.rhs = matrix, rhs
        self.sequence += 1
        return reply


def row_price(states, rank, steps, previous_rank=0, previous_steps=0):
    updates = steps*(2*rank+1)-previous_steps*(2*previous_rank+1)
    q, m = states[0].basis.shape[0], len(states[0].system.d)
    cost = Cost(0, 0)
    for state in states:
        old = state.source_basis.shape[1]
        added = min(m-old, 2*(rank-previous_rank) if previous_rank and steps == previous_steps else 2*rank+1)
        body = added*(2*q+1)+(q if state.sequence == 0 else 0)
        cost += Cost(COMMAND.size+UPLOAD.size+8*body+REPLY.size+16*q,
                     basis_products(q, m, rank, updates, old, added)
                     +append_products(q, m, old, added)+recovery_products(q, m, old+added))
    return cost


def make_checkpoint(states, cache, rank, steps, previous_rank=0, previous_steps=0):
    predicted = row_price(states, rank, steps, previous_rank, previous_steps)
    command = COMMAND.pack(cache.sequence, rank, steps)
    packets, work = zip(*(state.advance_rows(command) for state in states))
    reply = cache.solve(packets)
    z = np.frombuffer(reply[REPLY.size:], dtype=WIRE)
    sources = np.stack([state.recover_reply(reply) for state in states])
    cost = Cost(sum(map(len, packets))+SITES*(len(command)+len(reply)), sum(work))
    if not cost.fits(predicted):
        raise ArithmeticError("Factor-row checkpoint exceeded its bound.")
    return Checkpoint(rank, steps, sources, z), cost


def row_probe_cost(states, start, end):
    old = probe_cost(states, start, end)
    return Cost(old.bytes+SITES*(COMMAND.size-CONTROL.size+REPLY.size), old.products)


def row_probe_scores(states, point, end):
    sequence = states[0].sequence
    request = COMMAND.pack(sequence, point.rank, end)
    replies = [state.probe_rows(source, point.z, request)
               for state, source in zip(states, point.sources, strict=True)]
    for reply in replies:
        if REPLY.unpack(reply[:REPLY.size])[0] != sequence:
            raise ValueError("Probe reply sequence mismatch.")
    total = sum(np.frombuffer(reply[REPLY.size:], dtype=WIRE) for reply in replies)
    flux, stiffness, field_weight = np.split(total[1:], 3)
    cost = row_probe_cost(states, point.rank, end)
    if cost.bytes != SITES*len(request)+sum(map(len, replies)):
        raise ArithmeticError("Versioned probe byte count mismatch.")
    return np.sqrt(total[0]), np.linalg.norm(flux/stiffness*np.sqrt(1+field_weight)), cost


def choose_row_action(states, point, actions, spent, cap, terminal_expansion=True, local_priority=1.0):
    choices = {a[0]:a for a in actions}
    local, port = choices.get("local"), choices.get("port")
    none = Cost(0, 0)
    if port is None:
        return local, None, None, none, "one_affordable"
    if terminal_expansion and local is None:
        return port, None, None, none, "terminal_expansion"
    price = row_probe_cost(states, point.rank, port[1])
    if not all((spent+price+a[3]).fits(cap) for a in actions):
        return local, None, None, none, "local_without_probe" if local is not None else "widening_unverified"
    local_score, port_score, probe = row_probe_scores(states, point, port[1])
    if max(local_score, port_score) <= 1e-12:
        return None, local_score, port_score, probe, "small_proxies"
    if local_priority*local_score >= port_score:
        return local, local_score, port_score, probe, "local_dominates" if local is not None else "local_needed_unaffordable"
    remaining = cap-spent-probe
    return choose_action(actions, {"local":local_priority*local_score, "port":port_score}, remaining), local_score, port_score, probe, "score_per_budget"


def run_rows(problem, systems, family, setup, steps, cap, terminal_expansion=True, local_priority=1.0):
    if not np.isfinite(local_priority) or local_priority <= 0:
        raise ValueError("Local priority must be finite and positive.")
    states = [FactorRowState(region, system, family.basis)
              for region, system in zip(problem.regions, systems, strict=True)]
    cache = FactorRowCache(setup.matrix, len(systems[0].d))
    r, s = family.ranks[0], steps[0]
    if not row_price(states, r, s).fits(cap):
        return None
    point, spent = make_checkpoint(states, cache, r, s)
    history = [("initial", r, s, spent, Cost(0, 0), None, None, "start")]
    while True:
        rank = next((r for r in family.ranks if r > point.rank), None)
        count = next((s for s in steps if s > point.steps), None)
        actions = []
        for action, r, s in (("local", point.rank, count), ("port", rank, point.steps)):
            if r is not None and s is not None:
                price = row_price(states, r, s, point.rank, point.steps)
                if (spent+price).fits(cap):
                    actions.append((action, r, s, price))
        if not actions:
            history.append(("stop", point.rank, point.steps, spent, Cost(0, 0), None, None, "caps_or_maximum"))
            break
        chosen, local, port, probe, reason = choose_row_action(states, point, actions, spent, cap, terminal_expansion, local_priority)
        spent += probe
        if chosen is None:
            history.append(("stop", point.rank, point.steps, spent, probe, local, port, reason))
            break
        action, r, s, _ = chosen
        point, cost = make_checkpoint(states, cache, r, s, point.rank, point.steps)
        spent += cost
        if not spent.fits(cap):
            raise ArithmeticError("Factor-row fit exceeded its cap.")
        history.append((action, r, s, spent, probe, local, port, reason))
    return point, spent, states, history


def incremental_fixed_sweep(problem, policies, fixed_setup, setup, steps, cases):
    """Fixed local basis/factor updates; send one final full summary."""
    q, m = problem.grid.ny-1, problem.truth_sources.shape[1]
    results = []
    for label, lift, dtype in policies:
        if dtype != WIRE:
            continue
        basis = lift[:q, :lift.shape[1]//2]
        rank = basis.shape[1]
        startup = fixed_setup[rank]+setup.coefficient if label == LABEL else setup.public
        metrics, prices = {s:[] for s in steps}, {s:Cost(0, 0) for s in steps}
        for _, pooled, systems in cases:
            states = [RetainedJointState(region, system, basis)
                      for region, system in zip(problem.regions, systems, strict=True)]
            local_work = 0
            for count in steps:
                for state in states:
                    old = state.source_basis.shape[1]
                    local_work += state.advance_basis(rank, count)
                    state.recovery = append_recovery(state.system, state.source_basis, state.recovery)
                    local_work += append_products(q, m, old, state.source_basis.shape[1]-old)
                packets = [snapshot(state.system, state.recovery) for state in states]
                reply = coordinate(packets, setup.matrix)
                z = np.frombuffer(reply, dtype=WIRE)
                sources = np.stack([state.recovery.source(z) for state in states])
                value = measure(problem, pooled, sources, z[:q], basis)
                if value.flux > FLUX_TOL:
                    raise ArithmeticError("Fixed incremental fit violates flux balance.")
                metrics[count].append((value, value))
                recovery = sum(recovery_products(q, m, state.source_basis.shape[1]) for state in states)
                cost = Cost(sum(map(len, packets))+SITES*(CONTROL.size+len(reply)), local_work+recovery)
                prices[count] = Cost(max(prices[count].bytes, cost.bytes), max(prices[count].products, cost.products))
        for count in steps:
            results.append(FixedResult(label+"_incremental_joint_pcg", "joint", rank, count, startup,
                                       prices[count], aggregate(metrics[count])))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "budgets", "ports", "adaptive", "output-dir"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    config, budgets, ports, settings = [json.loads(p.read_text(encoding="utf-8"))
                                      for p in (args.config, args.budgets, args.ports, args.adaptive)]
    if not settings.get("reuse_factor_rows", False) or not settings.get("retain_source_directions", False):
        raise ValueError("Factor-row reuse requires retained source directions and its explicit flag.")
    case = next(c for c in config["cases"] if c["name"] == settings["case"])
    modes = np.array(config["modes"])
    ranks = sorted(set(budgets["low_mode_counts"]+ports["extra_matched_ranks"]))
    steps = sorted(budgets["local_jacobi_steps"])
    fits, fixed, summary, decisions, retained_fixed = retained_benchmark(
        case, modes, ranks, steps, settings, adaptive_runner=run_rows)
    problem = prepare_case(case, modes)
    port = coefficient_setup(problem.regions, problem.grid.ny-1, problem.truth_sources.shape[1])
    _, policies, fixed_setup = build_policies(problem, modes, ranks, port)
    cases = list(prepare_fits(case, problem))
    setup = joint_setup(problem, cases[0][2], port.stiffness, case["sensor_counts"])
    incremental = incremental_fixed_sweep(problem, policies, fixed_setup, setup, steps, cases)
    for horizon in settings["reuse_counts"]:
        for byte_cap in settings["byte_caps_per_fit"]:
            for work_cap in settings["local_product_caps_per_fit"]:
                cap = Cost(horizon*byte_cap, horizon*work_cap)
                summary.append((horizon, byte_cap, work_cap, "fixed_incremental_joint_pcg",
                                *fixed_summary(incremental, horizon, cap, "fixed_best_full_balance")))
    incremental_rows = [(r.policy, r.rank, r.steps, r.setup.bytes, r.setup.products, r.fit.bytes,
                         r.fit.products, r.metrics[2], r.metrics[3], r.metrics[4]) for r in incremental]
    outputs = []
    for name, fields, rows in zip(("fits", "fixed", "summary", "decisions", "retained_fixed", "incremental_fixed"),
                                  (FIT_FIELDS, FIXED_FIELDS, SUMMARY_FIELDS, DECISION_FIELDS, FIXED_FIELDS, FIXED_FIELDS),
                                  (fits, fixed, summary, decisions, retained_fixed, incremental_rows), strict=True):
        path = args.output_dir/f"{PREFIX}_{name}.csv"
        write_csv(path, fields, rows)
        outputs.append(path)
    digest = lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = dict(code_revision=revision, dirty_at_start=dirty, command=[sys.executable, *sys.argv],
                    python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                    elapsed_seconds=time.perf_counter()-started, reuse_factor_rows=True,
                    inputs={str(p):digest(p) for p in (args.config, args.budgets, args.ports, args.adaptive)},
                    outputs={p.name:digest(p) for p in outputs})
    (args.output_dir/f"{PREFIX}_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()

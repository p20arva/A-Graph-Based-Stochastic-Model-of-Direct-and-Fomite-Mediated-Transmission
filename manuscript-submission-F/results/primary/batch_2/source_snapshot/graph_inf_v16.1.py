"""
graph_inf_v16.1.py

Graph-based infection simulation, second generation. Built on graph_inf_v15 (Gen_1 Delta).

v16.1 has the same model and the same mathematics as v16: with the same parameters and seed both
give identical results. Only the default parameters, the default number of runs per schedule, the
output folder name (expt_<date>), the time stamps and the plot legend controls differ.
The defaults below are the REFERENCE configuration of the sensitivity analysis (1000 runs per
schedule). All configurations of the manuscript, with their seeds, are in
manuscript-submission-F/supporting_material/scripts/runcase.py.

What is new in v16:
- Removal trigger: when a subject is infected a countdown of a whole number of days, uniform in
  [18, 22], starts. When it ends the subject is removed from the graph: it no longer transmits,
  touches objects or can be infected. Objects it contaminated stay contaminated. Patient zero's
  countdown starts at day 0. Countdowns are drawn in advance per subject from their own random
  stream (same graph as v15 for the same seed, same countdown under every cleaning schedule).
- The population is no longer constant. Recorded per step: ever infected (removed included),
  active infected (infected and not removed), removed, alive. The goal is measured on the
  EVER infected over the initial population, so removals cannot make the result look better.
- A schedule passes only if ALL its runs pass. The best is confirmed on 10 new seeds.
- overall/: mean % infected across the runs of every schedule, in one CSV and one plot.

Model (formulas strictly from graph_inf_v12):
- Subjects and objects as graph nodes (same graph construction as v12)
- Subject -> subject direct transmission:      p = p_direct * V * shedding
- Subject -> object contamination:             p = p_object * V * shedding, new load = min(vmax, V)
- Object -> subject indirect transmission:     p = p_object * L
- Logistic viral load for infected subjects:   V(t) = vmax / (1 + exp(-k (t - t0)))
- Exponential surface decay on objects:        L(t) = L0 * exp(-lambda t)
- Cleaning:                                    L <- L * (1 - efficiency), decay clock restarts
- Subjects never recover (SI model); v16 removes them 18-22 days after infection

What was new in v15 (kept):
- Hourly step: 24 steps per day, horizon 80 days (1920 steps). All rates stay PER DAY.
  Time inside the formulas is in days (t = steps / 24). A daily probability p becomes the
  per-step probability 1 - (1 - p)^(1/24), so the risk over one day is the same as in v12.
- Object contact: v12's p_object is split into
      p_touch    per day   (does the subject touch the object? converted per hour)
      p_transmit per touch (does the virus pass, given a touch? not converted)
  so the v12 formulas keep their form with p_object = touch x transmit.
- Common random numbers: in every step one random number is drawn per edge in a fixed order,
  independently of the state. Cleaning draws nothing. So for a given seed every cleaning
  schedule sees exactly the same "recorded events" (touches and transmission draws), and
  only the cleaning differs.
- Goal: a run passes if at most TARGET_MAX_INFECTED_FRACTION of subjects are infected at the
  end of the horizon; a schedule passes if at least SUCCESS_PROBABILITY of the runs pass.
- Search for the best cleaning frequency (cleanings per day 0.5 ... 24), then for the best
  timing offset (cleaning 1..MAX_OFFSET_HOURS hours earlier), then confirmation on new seeds.

- Delta: next to the v12 numbers, corrected ones measured on the infection chains (who infected
  whom, also through objects): empirical R0, case reproduction number R_case, Rs_7d_fixed.
  See "Delta: corrected reproduction numbers" below and r_numbers.html.
- R0 / Rt / Rs_7d exactly as in v12 (compute_r_numbers), per day of every run. v12's p_object
  is p_touch x p_transmit here. The v12 simplifications are kept on purpose (see the function).

- The object load is recorded twice per step: after the cleaning (state used by the model) and
  just before it (measurement only). Every cleaning is a vertical drop in the average-viral-load plot.
- All plots are interactive HTML pages (plotly.js, offline, dark mode by default): average viral
  load, spread + sigmoid fit, search path and model curves. One plot per tab (16:9), collapsible
  legend and navigator mini-map; the camera button exports the visible part as PNG.

Outputs (results/expt_<date>/):
- baseline/  best/  failed/<schedule>/  passed/<schedule>/
- search_summary.csv, report.txt, configuration.txt, seed.txt, plots/, source_snapshot/

Required packages:
    pip install networkx numpy scipy plotly
"""

from __future__ import annotations

import csv
import math
import random
import secrets
import shutil
import time
from dataclasses import dataclass, field, fields
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
from scipy.optimize import curve_fit


# =========================================================
# GLOBAL SWITCHES
# =========================================================

VERSION = "graph_inf_v16.1"

# --- Goal ---
TARGET_MAX_INFECTED_FRACTION = 0.50   # at most 50% of subjects infected at the end of the horizon
SUCCESS_PROBABILITY = 1.00            # a schedule passes only if ALL its runs pass
REPLICATES = 1000                     # runs per schedule (run_XX uses seed base + XX)

# --- Confirmation of the best schedule on new, independent seeds ---
CONFIRM_ENABLED = True
CONFIRM_REPLICATES = 10                # the best is re-run on 10 new seeds (all must pass)
CONFIRM_SEED_OFFSET = 1_000_000       # confirmation seeds = base + CONFIRM_SEED_OFFSET + XX

# --- Cleaning search ---
CLEANING_EFFICIENCY = 1.0             # 1.0 = full reset of the object load
# Cleanings per day. 0.5 = every 48 h, 24 = every hour. Only 0.5 may be fractional and the
# interval 24/f must be a whole number of hours dividing the horizon (checked at start).
FREQUENCIES: Tuple[float, ...] = (0.5, 1, 2, 3, 4, 6, 8, 12, 24)
START_FREQUENCY = 3                   # every 8 hours
MAX_OFFSET_HOURS = 3                  # offsets tested: 1..3 hours earlier (duplicates removed)

# --- Reproducibility ---
# None -> a new random base seed is generated and saved in seed.txt.
# Integer -> reproduces the exact same batch.
SEED: Optional[int] = None

# --- Output ---
SAVE_TRANSMISSION_LOG_CSV = True      # best/ only
SAVE_NODE_INFO_CSV = True             # best/ only
SAVE_R_NUMBERS_CSV = True             # R0, Rt, Rs_7d per day and run (v12 formulas, kept as they are)
RESULTS_DIRNAME = "results"

EPS = 1e-12


# =========================================================
# MODEL CONSTANTS (unchanged from v12)
# =========================================================

# Larger lambda => faster decay on the surface (per day).
MATERIAL_DECAY: Dict[str, float] = {
    "plastic": 0.08,
    "steel": 0.06,
    "cardboard": 0.22,
    "fabric": 0.30,
}

# Larger shedding multiplier => more likely to transmit/contaminate.
BASE_SHEDDING: Dict[str, float] = {
    "patient": 1.00,
    "healthcare_worker": 0.80,
    "caregiver": 0.90,
    "funeral_worker": 1.20,
}


# =========================================================
# CONFIG
# =========================================================

@dataclass
class SimulationConfig:
    # Graph size
    n_subjects: int = 100
    n_objects: int = 60

    # Horizon. One step = 1/steps_per_day of a day (one hour).
    horizon_days: int = 80
    steps_per_day: int = 24

    # Transmission probabilities before viral-load/shedding scaling.
    p_direct: float = 0.012     # subject -> subject, per day
    p_touch: float = 0.50       # subject touches a linked object, per day
    p_transmit: float = 0.05    # transmission subject <-> object, per touch

    # Edge probabilities.
    p_subject_subject_edge: float = 0.10
    p_subject_object_edge: float = 0.25

    # Subject viral load: logistic curve (days).
    incubation_mean_days: float = 21.0
    incubation_std_days: float = 3.0
    logistic_k_min: float = 0.25
    logistic_k_max: float = 0.55
    vmax: float = 1.0

    # A subject/object can transmit only when its viral load is at least this value.
    infectious_threshold: float = 0.05

    # Patient zero is assumed to have already been infected for this many days.
    patient_zero_infection_age_days: float = 21.0

    # v16 trigger: when a subject is infected a countdown of a whole number of days, uniform in
    # [removal_min_days, removal_max_days], starts; when it ends the subject is removed from the
    # graph (it no longer transmits, touches objects or can be infected). Patient zero's countdown
    # starts at day 0 of the simulation, not at its (earlier) infection time.
    removal_min_days: int = 18
    removal_max_days: int = 22

    @property
    def total_steps(self) -> int:
        return self.horizon_days * self.steps_per_day


# =========================================================
# VALIDATION / HELPERS
# =========================================================

def clamp_probability(value: float) -> float:
    return max(0.0, min(1.0, value))


def validate_probability(name: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1. Got: {value}")


def validate_config(config: SimulationConfig) -> None:
    if config.n_subjects <= 0:
        raise ValueError("n_subjects must be positive.")
    if config.n_objects < 0:
        raise ValueError("n_objects cannot be negative.")
    if config.horizon_days <= 0:
        raise ValueError("horizon_days must be positive.")
    if config.steps_per_day != 24:
        raise ValueError("v16.1 cleaning frequencies are defined on an hourly step: steps_per_day must be 24.")
    for name in ["p_direct", "p_touch", "p_transmit", "p_subject_subject_edge", "p_subject_object_edge"]:
        validate_probability(name, getattr(config, name))
    if config.incubation_mean_days <= 0:
        raise ValueError("incubation_mean_days must be positive.")
    if config.incubation_std_days < 0:
        raise ValueError("incubation_std_days cannot be negative.")
    if config.logistic_k_min <= 0 or config.logistic_k_max <= 0:
        raise ValueError("logistic k values must be positive.")
    if config.logistic_k_min > config.logistic_k_max:
        raise ValueError("logistic_k_min cannot be greater than logistic_k_max.")
    if config.vmax <= 0:
        raise ValueError("vmax must be positive.")
    if config.infectious_threshold < 0:
        raise ValueError("infectious_threshold cannot be negative.")
    if not 1 <= config.removal_min_days <= config.removal_max_days:
        raise ValueError("removal days must satisfy 1 <= removal_min_days <= removal_max_days.")
    if config.patient_zero_infection_age_days < 0:
        raise ValueError("patient_zero_infection_age_days cannot be negative.")


def validate_globals(config: SimulationConfig) -> None:
    validate_probability("TARGET_MAX_INFECTED_FRACTION", TARGET_MAX_INFECTED_FRACTION)
    validate_probability("SUCCESS_PROBABILITY", SUCCESS_PROBABILITY)
    validate_probability("CLEANING_EFFICIENCY", CLEANING_EFFICIENCY)
    if REPLICATES < 1:
        raise ValueError("REPLICATES must be at least 1.")
    if CONFIRM_ENABLED and CONFIRM_REPLICATES < 1:
        raise ValueError("CONFIRM_REPLICATES must be at least 1.")
    if MAX_OFFSET_HOURS < 0:
        raise ValueError("MAX_OFFSET_HOURS cannot be negative.")
    if len(set(FREQUENCIES)) != len(FREQUENCIES):
        raise ValueError("FREQUENCIES cannot contain duplicates.")
    for f in FREQUENCIES:
        if not 0.5 <= f <= 24:
            raise ValueError(f"Frequency {f} is outside [0.5, 24] cleanings per day.")
        if f != 0.5 and float(f) != int(f):
            raise ValueError(f"Frequency {f}: only 0.5 may be fractional.")
        interval_hours(f, config)  # raises if the interval is not valid
    if START_FREQUENCY not in FREQUENCIES:
        raise ValueError("START_FREQUENCY must be one of FREQUENCIES.")


def per_step_probability(p_day, steps_per_day: int):
    """Per-step probability with the same one-day risk: 1 - (1 - p_day)^(1/steps_per_day).
    Works on scalars and numpy arrays; p_day is clamped to [0, 1] first (as in v12)."""
    p = np.clip(p_day, 0.0, 1.0)
    if steps_per_day == 1:
        return p
    with np.errstate(divide="ignore"):
        out = -np.expm1(np.log1p(-p) / steps_per_day)
    return np.where(p >= 1.0, 1.0, out)


def script_dir() -> Path:
    try:
        return Path(__file__).resolve().parent
    except NameError:
        return Path.cwd()


# =========================================================
# VIRAL LOAD / DECAY (v12 formulas)
# =========================================================

def logistic_viral_load(t, vmax, k, t0):
    """Logistic viral load curve for infected subjects (t in days). Scalar or numpy."""
    return vmax / (1.0 + np.exp(-k * (t - t0)))


def surface_decay(t, initial_load, lam):
    """Exponential decay of viral load on an object surface (t in days). Scalar or numpy."""
    return initial_load * np.exp(-lam * t)


# =========================================================
# GRAPH INITIALIZATION (v12, same random-number consumption)
# =========================================================

def initialize_graph(config: SimulationConfig, rng: random.Random) -> nx.Graph:
    G = nx.Graph()
    roles = list(BASE_SHEDDING.keys())
    materials = list(MATERIAL_DECAY.keys())

    for i in range(config.n_subjects):
        role = rng.choice(roles)
        t0 = max(1.0, rng.gauss(config.incubation_mean_days, config.incubation_std_days))
        k = rng.uniform(config.logistic_k_min, config.logistic_k_max)
        G.add_node(i, id=i, type="subject", role=role, status="susceptible",
                   infected_at=None, viral_load=0.0, k=k, t0=t0, vmax=config.vmax)

    for i in range(config.n_subjects, config.n_subjects + config.n_objects):
        material = rng.choice(materials)
        G.add_node(i, id=i, type="object", material=material, status="susceptible",
                   infected_at=None, viral_load=0.0, surface_initial_load=0.0)
    return G


def get_nodes_by_type(G: nx.Graph, node_type: str) -> List[int]:
    return [node for node, data in G.nodes(data=True) if data["type"] == node_type]


def add_edges(G: nx.Graph, config: SimulationConfig, rng: random.Random) -> None:
    subjects = get_nodes_by_type(G, "subject")
    objects = get_nodes_by_type(G, "object")
    for i in range(len(subjects)):
        for j in range(i + 1, len(subjects)):
            if rng.random() < config.p_subject_subject_edge:
                G.add_edge(subjects[i], subjects[j], edge_type="subject_subject")
    for subject in subjects:
        for obj in objects:
            if rng.random() < config.p_subject_object_edge:
                G.add_edge(subject, obj, edge_type="subject_object")


def infect_patient_zero(G: nx.Graph, config: SimulationConfig, rng: random.Random) -> int:
    subjects = get_nodes_by_type(G, "subject")
    patient_zero = rng.choice(subjects)
    G.nodes[patient_zero]["status"] = "infected"
    # infected_at is a STEP index (hours).
    G.nodes[patient_zero]["infected_at"] = -config.patient_zero_infection_age_days * config.steps_per_day
    return patient_zero


@dataclass
class World:
    """Graph of one seed, flattened into arrays for a fast simulation."""
    seed: int
    patient_zero: int
    roles: List[str]
    materials: List[str]
    shed: np.ndarray
    k: np.ndarray
    t0: np.ndarray
    vmax: np.ndarray
    lam: np.ndarray
    ss_src: np.ndarray   # directed subject -> subject edges
    ss_dst: np.ndarray
    so_subj: np.ndarray  # subject - object edges (subject index, object index 0..m-1)
    so_obj: np.ndarray
    removal_days: np.ndarray  # v16: countdown (whole days) of every subject, used when infected

    @property
    def n_draws(self) -> int:
        # one draw per directed s-s edge, three per s-o edge (touch, s->o, o->s)
        return len(self.ss_src) + 3 * len(self.so_subj)


def build_world(config: SimulationConfig, seed: int) -> World:
    rng = random.Random(seed)
    G = initialize_graph(config, rng)
    add_edges(G, config, rng)
    patient_zero = infect_patient_zero(G, config, rng)

    n = config.n_subjects
    subjects = get_nodes_by_type(G, "subject")
    objects = get_nodes_by_type(G, "object")
    roles = [G.nodes[s]["role"] for s in subjects]
    materials = [G.nodes[o]["material"] for o in objects]

    ss_src: List[int] = []
    ss_dst: List[int] = []
    so_subj: List[int] = []
    so_obj: List[int] = []
    for u, v, data in G.edges(data=True):
        if data["edge_type"] == "subject_subject":
            ss_src += [u, v]
            ss_dst += [v, u]
        else:
            s, o = (u, v) if u < v else (v, u)
            so_subj.append(s)
            so_obj.append(o - n)

    # v16: one countdown per subject, drawn in advance from its own random stream, so that
    # (a) the graph is identical to v15 for the same seed and (b) a subject has the same
    # countdown under every cleaning schedule (common random numbers).
    removal_days = np.random.default_rng([seed, 16]).integers(
        config.removal_min_days, config.removal_max_days + 1, size=n)

    return World(
        seed=seed,
        patient_zero=patient_zero,
        removal_days=removal_days.astype(np.int64),
        roles=roles,
        materials=materials,
        shed=np.array([BASE_SHEDDING[r] for r in roles], dtype=float),
        k=np.array([G.nodes[s]["k"] for s in subjects], dtype=float),
        t0=np.array([G.nodes[s]["t0"] for s in subjects], dtype=float),
        vmax=np.array([G.nodes[s]["vmax"] for s in subjects], dtype=float),
        lam=np.array([MATERIAL_DECAY[m] for m in materials], dtype=float),
        ss_src=np.array(ss_src, dtype=np.int64),
        ss_dst=np.array(ss_dst, dtype=np.int64),
        so_subj=np.array(so_subj, dtype=np.int64),
        so_obj=np.array(so_obj, dtype=np.int64),
    )


# =========================================================
# CLEANING SCHEDULES
# =========================================================

def interval_hours(freq: float, config: SimulationConfig) -> int:
    """Hours between cleanings for `freq` cleanings per day. Must be a whole number of steps
    that divides the horizon, so every timing offset keeps the same number of cleanings."""
    interval = config.steps_per_day / freq
    if abs(interval - round(interval)) > 1e-9:
        raise ValueError(f"Frequency {freq}/day gives a non-integer interval of {interval} hours.")
    interval = int(round(interval))
    if config.total_steps % interval != 0:
        raise ValueError(f"Interval {interval} h does not divide the horizon of {config.total_steps} h.")
    return interval


def candidate_offsets(interval: int, max_offset: int) -> List[int]:
    """Offsets (hours earlier) 1..max_offset, without those equal to 0 or to another one
    modulo the interval. Example: interval 2, max 3 -> [1] (2 = 0, 3 = 1 mod 2)."""
    seen = set()
    out = []
    for o in range(1, max_offset + 1):
        r = o % interval
        if r == 0 or r in seen:
            continue
        seen.add(r)
        out.append(o)
    return out


def cleaning_mask(freq: Optional[float], offset: int, config: SimulationConfig) -> np.ndarray:
    """Boolean per step: clean at the END of that step.
    Base schedule (offset 0): steps I, 2I, 3I, ... up to the last step (excluded, it could
    not change the final count). Offset o moves every cleaning o hours earlier: jI - o,
    with the same j, so the number of cleanings does not depend on the offset."""
    T = config.total_steps
    mask = np.zeros(T, dtype=bool)
    if freq is None:
        return mask
    interval = interval_hours(freq, config)
    if offset < 0 or (offset and offset >= interval):
        raise ValueError(f"Offset {offset} is not valid for an interval of {interval} h.")
    for j in range(1, (T - 1) // interval + 1):
        mask[j * interval - offset] = True
    return mask


def schedule_key(freq: Optional[float], offset: int) -> str:
    return "baseline" if freq is None else f"f{freq:g}_o{-offset}" if offset else f"f{freq:g}_o0"


def schedule_label(freq: Optional[float], offset: int, config: SimulationConfig) -> str:
    if freq is None:
        return "No cleaning (baseline)"
    label = f"{freq:g} cleanings/day (every {interval_hours(freq, config)} h)"
    return label + (f", offset -{offset} h" if offset else "")


# =========================================================
# SIMULATION
# =========================================================

SERIES_KEYS = [
    "infected_subjects",
    "infected_objects",
    "mean_object_viral_load",
    "mean_object_viral_load_pre_cleaning",
    "mean_infected_object_viral_load",
    "mean_infected_subject_viral_load",
    "new_subjects",
    "subject_to_subject",
    "subject_to_object",
    "object_to_subject",
    "active_infected_subjects",   # v16: infected and not yet removed
    "removed_subjects",           # v16
    "alive_subjects",             # v16
]


@dataclass
class RunOutput:
    seed: int
    summary: Dict[str, Any]
    series: Dict[str, np.ndarray]
    transmission_log: Optional[List[Dict[str, Any]]] = None
    node_rows: Optional[List[Dict[str, Any]]] = None
    # Delta: who infected whom (measurement only). infected / inf_step / infector per subject,
    # route 0 = patient zero or not infected, 1 = subject->subject, 2 = through an object.
    chain: Optional[Dict[str, np.ndarray]] = None


def simulate_run(
    config: SimulationConfig,
    world: World,
    mask: np.ndarray,
    efficiency: float,
    record_details: bool = False,
) -> RunOutput:
    """
    One run over steps 0..total_steps-1 (one step = one hour).

    Order inside a step (same as the order inside a day in v12):
      1. subject viral loads, 2. object decay / natural clearing,
      3. subject -> subject, 4. subject -> object candidates, 5. object -> subject,
      6. apply new infections and contaminations simultaneously,
      7. cleaning at the end of the step, if scheduled.

    Random numbers: one array of world.n_draws uniforms per step from a generator seeded with
    the run seed, consumed in a fixed order whatever the state (common random numbers).
    """
    n = config.n_subjects
    m = config.n_objects
    spd = config.steps_per_day
    T = config.total_steps
    thr = config.infectious_threshold
    draws_rng = np.random.default_rng(world.seed)

    ss_src, ss_dst = world.ss_src, world.ss_dst
    so_subj, so_obj = world.so_subj, world.so_obj
    n_ss = len(ss_src)
    n_so = len(so_subj)
    n_draws = world.n_draws
    p_touch_step = float(per_step_probability(config.p_touch, spd))

    # subject state
    inf = np.zeros(n, dtype=bool)
    inf_at = np.zeros(n, dtype=float)  # step of infection
    inf[world.patient_zero] = True
    inf_at[world.patient_zero] = -config.patient_zero_infection_age_days * spd
    V = np.zeros(n, dtype=float)
    # v16: removal. rem_step = the step at whose END the subject is removed.
    alive = np.ones(n, dtype=bool)
    rem_step = np.full(n, -1, dtype=np.int64)
    rem_step[world.patient_zero] = world.removal_days[world.patient_zero] * spd - 1   # countdown from day 0
    ever_infectious = np.zeros(n, dtype=bool)
    removed_total = 0

    # Delta, attribution only (no random numbers, changes no state of the model)
    infector = np.full(n, -1, dtype=int)
    route = np.zeros(n, dtype=np.int8)
    o_src = np.full(m, -1, dtype=int)   # subject whose contamination the object carries

    # object state
    o_inf = np.zeros(m, dtype=bool)
    o_at = np.zeros(m, dtype=float)
    L0 = np.zeros(m, dtype=float)
    L = np.zeros(m, dtype=float)

    series = {key: np.zeros(T, dtype=float) for key in SERIES_KEYS}
    n_cleanings = 0
    cleaned_total = 0
    natural_total = 0
    log: Optional[List[Dict[str, Any]]] = [] if record_details else None

    for h in range(T):
        day = (h + 1) / spd  # time at the end of this step, in days

        # 1. subject viral loads (t in days); removed subjects carry no load
        t_days = (h - inf_at) / spd
        V = np.where(inf & alive, logistic_viral_load(t_days, world.vmax, world.k, world.t0), 0.0)

        # 2. object decay and natural clearing
        natural = 0
        if o_inf.any():
            L = np.where(o_inf, surface_decay((h - o_at) / spd, L0, world.lam), 0.0)
            cleared = o_inf & (L < thr)
            natural = int(cleared.sum())
            if natural:
                o_inf[cleared] = False
                L[cleared] = 0.0
                L0[cleared] = 0.0
                o_at[cleared] = 0.0
        natural_total += natural

        # fixed-order random numbers for this step
        u = draws_rng.random(n_draws)
        u_ss = u[:n_ss]
        u_touch = u[n_ss:n_ss + n_so]
        u_so = u[n_ss + n_so:n_ss + 2 * n_so]
        u_os = u[n_ss + 2 * n_so:]

        # v16: removed subjects neither transmit, touch objects nor get infected
        active = inf & alive & (V >= thr)
        sus = alive & ~inf
        ever_infectious |= active

        # 3. subject -> subject: p = p_direct * V * shedding (per day -> per hour)
        p_ss = per_step_probability(config.p_direct * V * world.shed, spd)
        hit_ss = active[ss_src] & sus[ss_dst] & (u_ss < p_ss[ss_src])

        # touches subject <-> object in this hour
        touch = u_touch < p_touch_step

        # 4. subject -> object candidates: p = p_transmit * V * shedding (per touch)
        p_so = np.clip(config.p_transmit * V * world.shed, 0.0, 1.0)
        cand = touch & active[so_subj] & (u_so < p_so[so_subj])

        # 5. object -> subject: p = p_transmit * L (per touch)
        o_active = o_inf & (L >= thr)
        p_os = np.clip(config.p_transmit * L, 0.0, 1.0)
        hit_os = touch & o_active[so_obj] & sus[so_subj] & (u_os < p_os[so_obj])

        if log is not None:
            for e in np.flatnonzero(hit_ss):
                s, v = int(ss_src[e]), int(ss_dst[e])
                log.append({
                    "step": h, "day": day, "source_id": f"subject{s}", "source_type": "subject",
                    "source_detail": world.roles[s], "source_viral_load": float(V[s]),
                    "target_id": f"subject{v}", "target_type": "subject",
                    "target_detail": world.roles[v], "transmission_type": "subject->subject",
                })
            for e in np.flatnonzero(hit_os):
                o, v = int(so_obj[e]), int(so_subj[e])
                log.append({
                    "step": h, "day": day, "source_id": f"object{o + n}", "source_type": "object",
                    "source_detail": world.materials[o], "source_viral_load": float(L[o]),
                    "target_id": f"subject{v}", "target_type": "subject",
                    "target_detail": world.roles[v], "transmission_type": "object->subject",
                })

        # Delta attribution: one infector per newly infected subject; a direct hit wins over an
        # object hit in the same hour, otherwise the first edge. Object hits are credited to the
        # subject that contaminated the object.
        for e in np.flatnonzero(hit_ss):
            v = int(ss_dst[e])
            if infector[v] < 0:
                infector[v] = int(ss_src[e])
                route[v] = 1
        for e in np.flatnonzero(hit_os):
            v = int(so_subj[e])
            if infector[v] < 0:
                infector[v] = int(o_src[so_obj[e]])
                route[v] = 2

        # 6. simultaneous updates
        new_idx = np.unique(np.concatenate([ss_dst[hit_ss], so_subj[hit_os]]))
        if new_idx.size:
            inf[new_idx] = True
            inf_at[new_idx] = h
            V[new_idx] = 0.0
            # v16 trigger: the countdown starts now (end of this step)
            rem_step[new_idx] = h + world.removal_days[new_idx] * spd

        updated_objects = 0
        cand_idx = np.flatnonzero(cand)
        if cand_idx.size:
            best: Dict[int, Tuple[float, int]] = {}
            for e in cand_idx:
                s, o = int(so_subj[e]), int(so_obj[e])
                new_load = min(config.vmax, float(V[s]))
                current = best.get(o)
                if current is None or new_load >= current[0]:
                    best[o] = (new_load, s)
            for o, (new_load, s) in best.items():
                # contaminate only if the new load is at least the current one (v12)
                if (not o_inf[o]) or new_load >= L[o]:
                    o_inf[o] = True
                    o_at[o] = h
                    L[o] = new_load
                    L0[o] = new_load
                    o_src[o] = s
                    updated_objects += 1
                    if log is not None:
                        log.append({
                            "step": h, "day": day, "source_id": f"subject{s}", "source_type": "subject",
                            "source_detail": world.roles[s], "source_viral_load": float(V[s]),
                            "target_id": f"object{o + n}", "target_type": "object",
                            "target_detail": world.materials[o], "transmission_type": "subject->object",
                        })

        # load at the end of the step BEFORE any cleaning (equal to the recorded load when
        # there is no cleaning in this step). Measurement only: it changes no state.
        series["mean_object_viral_load_pre_cleaning"][h] = L.mean() if m else 0.0

        # 7. cleaning at the end of the step
        if mask[h]:
            n_cleanings += 1
            if efficiency > 0.0 and o_inf.any():
                L = np.where(o_inf, L * (1.0 - efficiency), L)
                to_sus = o_inf & (L < thr)
                keep = o_inf & ~to_sus
                # restart the surface decay clock from the reduced load
                o_at[keep] = h
                L0[keep] = L[keep]
                o_inf[to_sus] = False
                L[to_sus] = 0.0
                L0[to_sus] = 0.0
                o_at[to_sus] = 0.0
                cleaned_total += int(to_sus.sum())

        # 8. v16: countdowns that end in this step -> the subject is removed from the graph
        gone = alive & inf & (rem_step == h)
        if gone.any():
            alive[gone] = False
            V[gone] = 0.0
            removed_total += int(gone.sum())

        # infected_subjects = ever infected (removed included): the goal is measured on it
        series["infected_subjects"][h] = inf.sum()
        series["active_infected_subjects"][h] = (inf & alive).sum()
        series["removed_subjects"][h] = n - alive.sum()
        series["alive_subjects"][h] = alive.sum()
        series["infected_objects"][h] = o_inf.sum()
        series["mean_object_viral_load"][h] = L.mean() if m else 0.0
        series["mean_infected_object_viral_load"][h] = L[o_inf].mean() if o_inf.any() else 0.0
        act = inf & alive
        series["mean_infected_subject_viral_load"][h] = V[act].mean() if act.any() else 0.0
        series["new_subjects"][h] = new_idx.size
        series["subject_to_subject"][h] = int(hit_ss.sum())
        series["subject_to_object"][h] = updated_objects
        series["object_to_subject"][h] = int(hit_os.sum())

    infected_curve = series["infected_subjects"]
    final_infected = int(infected_curve[-1])
    reached = np.flatnonzero(2 * infected_curve >= n)
    mean_load = series["mean_object_viral_load"]
    peak_step = int(np.argmax(mean_load)) if T else 0
    active_curve = series["active_infected_subjects"]
    peak_active_step = int(np.argmax(active_curve)) if T else 0
    removed = ~alive

    summary = {
        "seed": world.seed,
        "patient_zero": f"subject{world.patient_zero}",
        "final_infected_subjects": final_infected,
        "final_infected_fraction": final_infected / n,
        "day_50pct_infected": (int(reached[0]) + 1) / spd if reached.size else None,
        "final_infected_objects": int(series["infected_objects"][-1]),
        "mean_object_viral_load_over_horizon": float(mean_load.mean()),
        "mean_object_viral_load_pre_cleaning_over_horizon":
            float(series["mean_object_viral_load_pre_cleaning"].mean()),
        "peak_mean_object_viral_load": float(mean_load[peak_step]),
        "peak_mean_object_viral_load_day": (peak_step + 1) / spd,
        "object_load_auc_load_x_days": float(mean_load.sum() / spd),
        "subject_to_subject_transmissions": int(series["subject_to_subject"].sum()),
        "subject_to_object_transmissions": int(series["subject_to_object"].sum()),
        "object_to_subject_transmissions": int(series["object_to_subject"].sum()),
        "n_cleanings": n_cleanings,
        "cleaned_objects_to_susceptible": cleaned_total,
        "naturally_cleared_objects": natural_total,
        # v16
        "removed_subjects": int(removed.sum()),
        "removed_never_infectious": int((removed & ~ever_infectious).sum()),
        "final_alive_subjects": int(alive.sum()),
        "final_active_infected_subjects": int((inf & alive).sum()),
        "peak_active_infected_subjects": int(active_curve[peak_active_step]),
        "peak_active_infected_day": (peak_active_step + 1) / spd,
    }

    node_rows = None
    if record_details:
        node_rows = []
        for i in range(n):
            node_rows.append({
                "node_id": i, "type": "subject", "role": world.roles[i], "material": "",
                "status": "removed" if not alive[i] else "infected" if inf[i] else "susceptible",
                # v16: end of the step in which the infection happened, as in the transmission log
                # (patient zero: its infection age, -21)
                "infected_at_day": ((inf_at[i] + 1) / spd if inf_at[i] >= 0 else inf_at[i] / spd) if inf[i] else "",
                "viral_load": float(V[i]), "t0": float(world.t0[i]), "k": float(world.k[i]),
                "vmax": float(world.vmax[i]),
                "removal_countdown_days": int(world.removal_days[i]),
                "removal_due_day": (rem_step[i] + 1) / spd if inf[i] else "",
                "removed_at_day": (rem_step[i] + 1) / spd if not alive[i] else "",
                "ever_infectious": int(ever_infectious[i]),
            })
        for j in range(m):
            node_rows.append({
                "node_id": n + j, "type": "object", "role": "", "material": world.materials[j],
                "status": "infected" if o_inf[j] else "susceptible",
                "infected_at_day": (o_at[j] + 1) / spd if o_inf[j] else "",
                "viral_load": float(L[j]), "t0": "", "k": "", "vmax": "",
            })

    chain = {"infected": inf.copy(), "inf_step": inf_at.copy(), "infector": infector, "route": route,
             "alive": alive.copy(), "rem_step": rem_step.copy()}
    return RunOutput(seed=world.seed, summary=summary, series=series,
                     transmission_log=log, node_rows=node_rows, chain=chain)


# =========================================================
# SCHEDULE EVALUATION
# =========================================================

@dataclass
class ScheduleResult:
    order: int
    key: str
    label: str
    freq: Optional[float]
    offset: int
    interval: Optional[int]
    mask: np.ndarray
    runs: List[RunOutput]
    stats: Dict[str, Any]
    passed: bool
    status: str = ""
    fits: List[Dict[str, Any]] = field(default_factory=list)


def run_passes(final_fraction: float) -> bool:
    return final_fraction <= TARGET_MAX_INFECTED_FRACTION + EPS


def schedule_stats(runs: Sequence[RunOutput]) -> Dict[str, Any]:
    fr = np.array([r.summary["final_infected_fraction"] for r in runs], dtype=float)
    passes = int(sum(run_passes(f) for f in fr))
    reached = [r.summary["day_50pct_infected"] for r in runs if r.summary["day_50pct_infected"] is not None]
    stats = {
        "replicates": len(runs),
        "pass_count": passes,
        "pass_rate": passes / len(runs),
        "mean_final_infected_fraction": float(fr.mean()),
        "sd_final_infected_fraction": float(fr.std(ddof=1)) if len(fr) > 1 else 0.0,
        "min_final_infected_fraction": float(fr.min()),
        "max_final_infected_fraction": float(fr.max()),
        "runs_reaching_50pct": len(reached),
        "mean_day_50pct_if_reached": float(np.mean(reached)) if reached else None,
    }
    for key in ["subject_to_subject_transmissions", "subject_to_object_transmissions",
                "object_to_subject_transmissions", "object_load_auc_load_x_days",
                "mean_object_viral_load_over_horizon", "mean_object_viral_load_pre_cleaning_over_horizon",
                "n_cleanings", "removed_subjects", "removed_never_infectious", "final_alive_subjects",
                "peak_active_infected_subjects", "peak_active_infected_day"]:
        stats[f"mean_{key}"] = float(np.mean([r.summary[key] for r in runs]))
    return stats


def schedule_passes(stats: Dict[str, Any]) -> bool:
    return stats["pass_rate"] >= SUCCESS_PROBABILITY - EPS


def evaluate_schedule(
    config: SimulationConfig,
    worlds: Sequence[World],
    freq: Optional[float],
    offset: int,
    order: int,
    record_details: bool = False,
) -> ScheduleResult:
    mask = cleaning_mask(freq, offset, config)
    efficiency = CLEANING_EFFICIENCY if freq is not None else 0.0
    runs = [simulate_run(config, w, mask, efficiency, record_details) for w in worlds]
    for r in runs:
        r.summary["passed"] = int(run_passes(r.summary["final_infected_fraction"]))
    stats = schedule_stats(runs)
    return ScheduleResult(
        order=order,
        key=schedule_key(freq, offset),
        label=schedule_label(freq, offset, config),
        freq=freq,
        offset=offset,
        interval=interval_hours(freq, config) if freq is not None else None,
        mask=mask,
        runs=runs,
        stats=stats,
        passed=schedule_passes(stats),
    )


# =========================================================
# SIGMOID (LOGISTIC) FIT OF THE SPREAD
# =========================================================

def logistic_curve(t, K, r, t_mid):
    """K / (1 + exp(-r (t - t_mid))): solution of the SI model dI/dt = r I (1 - I/K)."""
    with np.errstate(over="ignore"):
        return K / (1.0 + np.exp(-r * (np.asarray(t, dtype=float) - t_mid)))


def fit_sigmoid(days: np.ndarray, y: np.ndarray, n_subjects: int, horizon: float) -> Dict[str, Any]:
    """
    Least-squares fit of the infected fraction y(t) to K / (1 + exp(-r (t - t_mid))).
      K      plateau (final fraction the spread tends to)
      r      growth rate per day
      t_mid  inflection day: fastest spread, y = K/2
    Derived: doubling time ln2/r of the early phase, peak incidence K r / 4 per day.
    status: ok | inflection_beyond_horizon (only the lower part of the S is seen; K is an
    extrapolation) | no_spread | fit_failed.
    """
    out: Dict[str, Any] = {"K": None, "r_per_day": None, "t_mid_day": None, "doubling_time_days": None,
                           "peak_incidence_per_day": None, "r2": None, "status": ""}
    if len(days) < 4 or y.max() - y.min() < 0.5 / n_subjects:
        out["status"] = "no_spread"
        return out
    best = None
    for K0 in sorted({min(1.0, max(float(y.max()), 1e-3)), 1.0}):
        above = np.flatnonzero(y >= K0 / 2)
        t_half = float(days[above[0]]) if above.size else horizon
        try:
            popt, _ = curve_fit(logistic_curve, days, y, p0=[K0, 0.2, t_half],
                                bounds=([1e-6, 1e-4, -horizon], [1.0, 50.0, 5 * horizon]), maxfev=20000)
        except (RuntimeError, ValueError):
            continue
        sse = float(((y - logistic_curve(days, *popt)) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, popt)
    if best is None:
        out["status"] = "fit_failed"
        return out
    sse, (K, r, t_mid) = best
    ss_tot = float(((y - y.mean()) ** 2).sum())
    out.update({
        "K": float(K), "r_per_day": float(r), "t_mid_day": float(t_mid),
        "doubling_time_days": math.log(2) / r, "peak_incidence_per_day": K * r / 4,
        "r2": 1 - sse / ss_tot if ss_tot > 0 else None,
        "status": "ok" if t_mid <= horizon else "inflection_beyond_horizon",
    })
    return out


def step_days(config: SimulationConfig) -> np.ndarray:
    return (np.arange(config.total_steps) + 1) / config.steps_per_day


def infected_fraction_runs(res: ScheduleResult, config: SimulationConfig) -> np.ndarray:
    return np.vstack([r.series["infected_subjects"] for r in res.runs]) / config.n_subjects


def compute_fits(res: ScheduleResult, config: SimulationConfig) -> None:
    days = step_days(config)
    curves = infected_fraction_runs(res, config)
    res.fits = [{"curve": "mean", **fit_sigmoid(days, curves.mean(axis=0), config.n_subjects,
                                                config.horizon_days)}]
    for i, c in enumerate(curves):
        res.fits.append({"curve": f"run_{i:02d}", **fit_sigmoid(days, c, config.n_subjects, config.horizon_days)})


# =========================================================
# CSV OUTPUTS
# =========================================================

def _cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        if math.isnan(value):
            return ""
        return round(float(value), 8)
    if isinstance(value, np.integer):
        return int(value)
    return value


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Optional[List[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _cell(row.get(k)) for k in fieldnames})


AGG_KEYS = [
    "infected_subjects",
    "infected_fraction",
    "active_infected_subjects",
    "removed_subjects",
    "alive_subjects",
    "infected_objects",
    "mean_object_viral_load",
    "mean_object_viral_load_pre_cleaning",
    "mean_infected_object_viral_load",
    "mean_infected_subject_viral_load",
    "new_subjects",
]


def series_matrix(res: ScheduleResult, key: str, config: SimulationConfig) -> np.ndarray:
    if key == "infected_fraction":
        return infected_fraction_runs(res, config)
    return np.vstack([r.series[key] for r in res.runs])


def mean_sd(matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    sd = matrix.std(axis=0, ddof=1) if matrix.shape[0] > 1 else np.zeros(matrix.shape[1])
    return matrix.mean(axis=0), sd


def step_aggregate_rows(res: ScheduleResult, config: SimulationConfig) -> List[Dict[str, Any]]:
    spd = config.steps_per_day
    stats = {key: mean_sd(series_matrix(res, key, config)) for key in AGG_KEYS}
    rows = []
    for h in range(config.total_steps):
        row: Dict[str, Any] = {"step": h, "day": (h + 1) / spd, "hour_of_day": h % spd,
                               "cleaning_applied": int(res.mask[h])}
        for key in AGG_KEYS:
            row[f"mean_{key}"] = stats[key][0][h]
            row[f"sd_{key}"] = stats[key][1][h]
        rows.append(row)
    return rows


RUN_SUMMARY_FIELDS = [
    "run_id", "seed", "patient_zero", "passed", "final_infected_subjects", "final_infected_fraction",
    "day_50pct_infected", "final_infected_objects", "mean_object_viral_load_over_horizon",
    "mean_object_viral_load_pre_cleaning_over_horizon",
    "peak_mean_object_viral_load", "peak_mean_object_viral_load_day", "object_load_auc_load_x_days",
    "subject_to_subject_transmissions", "subject_to_object_transmissions",
    "object_to_subject_transmissions", "n_cleanings", "cleaned_objects_to_susceptible",
    "naturally_cleared_objects",
    "removed_subjects", "removed_never_infectious", "final_alive_subjects", "final_active_infected_subjects",
    "peak_active_infected_subjects", "peak_active_infected_day",
]

FIT_FIELDS = ["curve", "K", "r_per_day", "t_mid_day", "doubling_time_days", "peak_incidence_per_day",
              "r2", "status"]


def ngm_elements(config: SimulationConfig) -> Dict[str, float]:
    """
    R0 from the Next Generation Matrix, formulas of graph_inf_v12.compute_r_numbers unchanged:
        K_II = mean_shedding * p_direct * (N-1) * p_ss_edge
        K_IC = mean_shedding * p_object * M * p_so_edge
        K_CI = p_object * N * p_so_edge * (1 / mean_decay)
        R0   = (K_II + sqrt(K_II^2 + 4 K_IC K_CI)) / 2
    v15: p_object = p_touch * p_transmit (per day). Rates are per day, so R0 does not depend
    on the hourly step. The v12 simplifications (V = 1, no infectious period, object duration
    1/lambda) are kept as they are, by decision.
    """
    N, M = config.n_subjects, config.n_objects
    mean_shedding = float(np.mean(list(BASE_SHEDDING.values())))
    mean_decay = float(np.mean(list(MATERIAL_DECAY.values())))
    p_object = config.p_touch * config.p_transmit
    K_II = mean_shedding * config.p_direct * (N - 1) * config.p_subject_subject_edge
    K_IC = mean_shedding * p_object * M * config.p_subject_object_edge
    K_CI = p_object * N * config.p_subject_object_edge * (1.0 / mean_decay)
    r0 = round((K_II + math.sqrt(K_II ** 2 + 4 * K_IC * K_CI)) / 2, 4)
    return {"R0": r0, "K_II": K_II, "K_IC": K_IC, "K_CI": K_CI, "p_object": p_object}


def compute_r_numbers(run: RunOutput, config: SimulationConfig) -> List[Dict[str, Any]]:
    """
    R0, Rt and Rs_7d per DAY of one run, as in graph_inf_v12.compute_r_numbers:
        Rt    = R0 * S / N   (S = susceptible subjects at the end of the day)
        Rs_7d = subject->subject transmissions in the last 7 days
                / mean infected subjects in the last 7 days
    Kept exactly as v12, including that Rs counts subject->subject events only and the v12
    window indexing for the first 6 days. Daily values come from the hourly series: infected
    at the last hour of the day, transmissions summed over the 24 hours.
    """
    spd = config.steps_per_day
    n = config.n_subjects
    ngm = ngm_elements(config)
    r0 = ngm["R0"]
    n_days = config.horizon_days
    infected_by_day = run.series["infected_subjects"].reshape(n_days, spd)[:, -1].astype(int)
    new_by_day = run.series["new_subjects"].reshape(n_days, spd).sum(axis=1).astype(int)
    s2s_by_day = run.series["subject_to_subject"].reshape(n_days, spd).sum(axis=1).astype(int)

    window = 7
    rows: List[Dict[str, Any]] = []
    for i in range(n_days):
        infected = int(infected_by_day[i])
        suscept = n - infected
        rt = round(r0 * suscept / n, 4) if n > 0 else 0.0
        days_window = list(range(max(0, i - window + 1), i + 1))
        total_new = int(sum(s2s_by_day[d] for d in days_window))
        mean_inf_w = float(np.mean([infected_by_day[max(0, i - window + 1 + j)]
                                    for j in range(len(days_window))]))
        rs = round(total_new / mean_inf_w, 4) if mean_inf_w > 0 else 0.0
        rows.append({
            "day": i, "R0": r0, "K_II": round(ngm["K_II"], 4), "K_IC": round(ngm["K_IC"], 4),
            "K_CI": round(ngm["K_CI"], 4), "Rt": rt, "Rs_7d": rs,
            "infected_subjects": infected, "susceptible_subjects": suscept,
            "new_subject_infections": int(new_by_day[i]),
        })
    return rows


R_FIELDS = ["run_id", "day", "R0", "K_II", "K_IC", "K_CI", "Rt", "Rs_7d",
            "infected_subjects", "susceptible_subjects", "new_subject_infections"]


# ---------------------------------------------------------
# Delta: corrected reproduction numbers, next to the v12 ones
# ---------------------------------------------------------
# What is wrong with the v12 numbers (kept unchanged above, for comparison):
#   R0 (NGM)  multiplies per-DAY rates by the number of neighbours with no infectious period.
#             In this SI model a subject never recovers, so the infectious period is unbounded
#             and a theoretical R0 has no finite value; the v12 number is really "infections per
#             day of a fully infectious subject (V = 1) in a fully susceptible neighbourhood".
#             Also 1/mean(lambda) is used for the mean object duration instead of mean(1/lambda).
#   Rt        = that R0 x S/N, so it inherits the same problem.
#   Rs_7d     its own definition says "new subject infections", but the code counts only the
#             subject->subject ones (object->subject infections are left out), and for the first
#             6 days the denominator averages the wrong days (day 0 repeated).
# Corrections (measured on the simulated infection chains, nothing assumed):
#   every new infection is credited to its infector; an infection through an object is credited
#   to the subject whose contamination the object carried.
#   R_case_7d    case reproduction number: secondary infections (direct + through objects, until
#                the end of the horizon) per subject infected in the last 7 days (cohort).
#                v16: a cohort is complete once all its members are removed (at most
#                removal_max_days after infection); later cohorts are cut by the horizon.
#   R0_empirical mean secondary infections of the first EARLY_CASES_FRACTION of the population to
#                be infected after patient zero: the empirical R0 of the run. Patient zero is
#                reported on its own: it starts 21 days infected with every object around it
#                clean, so its contaminations dominate and would hide everyone else.
#   Rs_7d_fixed  v12 Rs with ALL new subject infections and the correct 7-day window; v16: the
#                denominator is the mean number of ACTIVE (infected, not removed) subjects.

EARLY_CASES_FRACTION = 0.10


def cohort_complete_until(config: SimulationConfig) -> float:
    """v16: subjects infected up to this day are all removed before the end of the horizon, so
    their secondary infections are complete; later cohorts are cut by the horizon."""
    return config.horizon_days - config.removal_max_days


def days_to_infectious(config: SimulationConfig) -> float:
    """Days from infection until V reaches the infectious threshold, for t0 = mean and k = mid."""
    k = (config.logistic_k_min + config.logistic_k_max) / 2
    return config.incubation_mean_days - math.log(config.vmax / config.infectious_threshold - 1) / k


def secondary_counts(run: RunOutput, config: SimulationConfig) -> np.ndarray:
    infector = run.chain["infector"]
    return np.bincount(infector[infector >= 0], minlength=config.n_subjects)


def early_cases(run: RunOutput, config: SimulationConfig) -> np.ndarray:
    """Indices of the first EARLY_CASES_FRACTION x N subjects infected during the run
    (patient zero excluded)."""
    ch = run.chain
    idx = np.flatnonzero(ch["infected"] & (ch["inf_step"] >= 0))
    order = idx[np.argsort(ch["inf_step"][idx], kind="stable")]
    k = max(1, int(math.ceil(EARLY_CASES_FRACTION * config.n_subjects)))
    return order[:k]


def r_fixed_run_summary(run: RunOutput, config: SimulationConfig) -> Dict[str, Any]:
    sec = secondary_counts(run, config)
    ch = run.chain
    early = early_cases(run, config)
    pz = int(np.flatnonzero(ch["inf_step"] < 0)[0]) if (ch["inf_step"] < 0).any() else -1
    routes = ch["route"][ch["infected"]]
    n_new = int((routes > 0).sum())
    return {
        "R0_v12": ngm_elements(config)["R0"],
        "R0_empirical": round(float(sec[early].mean()), 4) if early.size else None,
        "early_cases": int(early.size),
        "early_cases_last_day": round(float(ch["inf_step"][early[-1]] / config.steps_per_day), 3)
        if early.size else None,
        "patient_zero_secondary": int(sec[pz]) if pz >= 0 else None,
        "new_infections": n_new,
        "via_subject": int((routes == 1).sum()),
        "via_object": int((routes == 2).sum()),
        "share_via_object": round(float((routes == 2).sum() / n_new), 4) if n_new else 0.0,
    }


R_FIXED_SUMMARY_FIELDS = ["run_id", "R0_v12", "R0_empirical", "early_cases", "early_cases_last_day",
                          "patient_zero_secondary", "new_infections", "via_subject", "via_object",
                          "share_via_object"]


def compute_r_fixed(run: RunOutput, config: SimulationConfig) -> List[Dict[str, Any]]:
    """Per DAY: cohort size / secondary infections, R_case (1 day and 7 days), Rs_7d_fixed."""
    spd, H = config.steps_per_day, config.horizon_days
    ch = run.chain
    sec = secondary_counts(run, config)
    inf_day = np.floor(ch["inf_step"] / spd).astype(int)
    newly = ch["infected"] & (ch["inf_step"] >= 0)
    size = np.bincount(inf_day[newly], minlength=H)[:H]
    cohort_sec = np.bincount(inf_day[newly], weights=sec[newly], minlength=H)[:H]

    active_by_day = run.series["active_infected_subjects"].reshape(H, spd)[:, -1]
    new_by_day = run.series["new_subjects"].reshape(H, spd).sum(axis=1)
    via_obj_by_day = np.bincount(inf_day[newly & (ch["route"] == 2)], minlength=H)[:H]

    rows: List[Dict[str, Any]] = []
    for d in range(H):
        w = slice(max(0, d - 6), d + 1)
        s7, c7 = int(size[w].sum()), float(cohort_sec[w].sum())
        mean_inf = float(active_by_day[w].mean())
        rows.append({
            "day": d,
            "cohort_size": int(size[d]),
            "cohort_secondary": int(cohort_sec[d]),
            "R_case": round(cohort_sec[d] / size[d], 4) if size[d] else None,
            "cohort_size_7d": s7,
            "R_case_7d": round(c7 / s7, 4) if s7 else None,
            "new_subject_infections": int(new_by_day[d]),
            "new_via_object": int(via_obj_by_day[d]),
            "Rs_7d_fixed": round(float(new_by_day[w].sum()) / mean_inf, 4) if mean_inf > 0 else 0.0,
        })
    return rows


R_FIXED_FIELDS = ["run_id", "day", "cohort_size", "cohort_secondary", "R_case", "cohort_size_7d", "R_case_7d",
                  "new_subject_infections", "new_via_object", "Rs_7d_fixed"]


def r_comparison_row(res: ScheduleResult, config: SimulationConfig) -> Dict[str, Any]:
    """One row per schedule: v12 numbers next to the corrected ones (means over the runs)."""
    summ = [r_fixed_run_summary(r, config) for r in res.runs]
    v12 = [compute_r_numbers(r, config) for r in res.runs]
    fixed = [compute_r_fixed(r, config) for r in res.runs]
    r0e = [s["R0_empirical"] for s in summ if s["R0_empirical"] is not None]
    return {
        "schedule": res.label, "key": res.key, "status": res.status,
        "R0_v12": ngm_elements(config)["R0"],
        "R0_empirical_mean": round(float(np.mean(r0e)), 4) if r0e else None,
        "R0_empirical_min": round(float(np.min(r0e)), 4) if r0e else None,
        "R0_empirical_max": round(float(np.max(r0e)), 4) if r0e else None,
        "early_cases_last_day_mean": round(float(np.mean([s["early_cases_last_day"] for s in summ
                                                          if s["early_cases_last_day"] is not None])), 2),
        "patient_zero_secondary_mean": round(float(np.mean([s["patient_zero_secondary"] for s in summ])), 2),
        "share_via_object": round(float(np.sum([s["via_object"] for s in summ])
                                        / max(1, np.sum([s["new_infections"] for s in summ]))), 4),
        "Rt_v12_mean": round(float(np.mean([row["Rt"] for rows in v12 for row in rows])), 4),
        "Rs_7d_v12_mean": round(float(np.mean([row["Rs_7d"] for rows in v12 for row in rows])), 4),
        "Rs_7d_fixed_mean": round(float(np.mean([row["Rs_7d_fixed"] for rows in fixed for row in rows])), 4),
    }


R_COMPARISON_FIELDS = ["schedule", "key", "status", "R0_v12", "R0_empirical_mean", "R0_empirical_min",
                       "R0_empirical_max", "early_cases_last_day_mean", "patient_zero_secondary_mean",
                       "share_via_object", "Rt_v12_mean", "Rs_7d_v12_mean", "Rs_7d_fixed_mean"]


def plot_r_numbers_html(path: Path, res: ScheduleResult, config: SimulationConfig, plotly_js: Path) -> None:
    """
    Interactive comparison of the v12 reproduction numbers with the corrected ones:
      tab 1  R0 per run: v12 NGM value vs empirical R0 (first 10% of cases)
      tab 2  Rt (v12) vs case reproduction number R_case_7d (pooled over runs), with the day after
             which new cohorts cannot become infectious before the end of the horizon
      tab 3  Rs_7d (v12) vs Rs_7d_fixed (all new infections, correct window)
    """
    H = config.horizon_days
    x = (np.arange(H) + 0.5).tolist()
    v12 = [compute_r_numbers(r, config) for r in res.runs]
    fixed = [compute_r_fixed(r, config) for r in res.runs]
    summ = [r_fixed_run_summary(r, config) for r in res.runs]
    r0_v12 = ngm_elements(config)["R0"]

    def line(name, xs, ys, color, width=2.0, dash=None):
        t = _trace_line(name, xs, ys, color, width)
        if dash:
            t["line"]["dash"] = dash
        return t

    # tab 1: R0 per run
    runs = [f"run {i}" for i in range(len(res.runs))]
    r0e = [s["R0_empirical"] for s in summ]
    r0_traces = [
        {"type": "bar", "name": f"R0 empirical (first {EARLY_CASES_FRACTION:.0%} of cases after patient zero)", "x": runs, "y": r0e,
         "marker": {"color": COLOR_MAIN},
         "customdata": [[s["early_cases_last_day"], s["patient_zero_secondary"]] for s in summ],
         "hovertemplate": ("R0 empirical %{y:.2f}<br>early cases infected by day %{customdata[0]:.1f}"
                           "<br>patient zero infected %{customdata[1]}<extra></extra>")},
        {"type": "scatter", "mode": "lines", "name": f"R0 v12 (NGM) = {r0_v12}", "x": runs,
         "y": [r0_v12] * len(runs), "line": {"color": COLOR_FIT, "width": 2.5, "dash": "dash"},
         "hovertemplate": "R0 v12 %{y:.4f}<extra></extra>"},
    ]
    mean_r0e = float(np.mean([v for v in r0e if v is not None])) if any(v is not None for v in r0e) else float("nan")

    # tab 2: Rt v12 vs R_case_7d pooled over runs
    rt_v12 = np.mean([[row["Rt"] for row in rows] for rows in v12], axis=0)
    size7 = np.sum([[row["cohort_size_7d"] for row in rows] for rows in fixed], axis=0)
    size1 = np.array([[row["cohort_size"] for row in rows] for rows in fixed]).sum(axis=0)
    sec1 = np.array([[row["cohort_secondary"] for row in rows] for rows in fixed]).sum(axis=0)
    sec7 = np.array([sec1[max(0, d - 6):d + 1].sum() for d in range(H)])
    r_case7 = [round(float(sec7[d] / size7[d]), 4) if size7[d] else None for d in range(H)]
    cut = cohort_complete_until(config)
    rt_traces = [
        line("Rt v12 = R0 x S/N (mean of runs)", x, np.round(rt_v12, 4).tolist(), COLOR_FIT, 2, "dash"),
        line("R_case 7d (corrected, pooled over runs)", x, r_case7, COLOR_MAIN, 2.4),
        {"type": "bar", "name": "Infected in the 7-day cohort (all runs)", "x": x, "y": size7.tolist(),
         "yaxis": "y2", "marker": {"color": "rgba(150,155,165,0.35)"}, "hovertemplate": "%{y} cases"},
        line(f"Horizon cut: cohorts after day {cut:g} are not complete (removal up to "
             f"{config.removal_max_days} d after infection)", [cut, cut],
             [0, max(float(np.nanmax(rt_v12)), max([v for v in r_case7 if v is not None] or [1]))],
             "#b9bec7", 1.2, "dot"),
    ]
    rt_traces[-1]["hoverinfo"] = "skip"
    rt_traces[-1].pop("hovertemplate")

    # tab 3: Rs
    rs_v12 = np.mean([[row["Rs_7d"] for row in rows] for rows in v12], axis=0)
    rs_fix = np.mean([[row["Rs_7d_fixed"] for row in rows] for rows in fixed], axis=0)
    rs_traces = [
        line("Rs_7d v12 (subject->subject only, window bug)", x, np.round(rs_v12, 4).tolist(), COLOR_FIT, 2, "dash"),
        line("Rs_7d fixed (all new infections / active infected, correct window)", x, np.round(rs_fix, 4).tolist(), COLOR_MAIN, 2.4),
    ]
    share = float(np.sum([s["via_object"] for s in summ]) / max(1, np.sum([s["new_infections"] for s in summ])))

    tabs = [
        {"id": "r0", "label": "R0", "title": "R0: v12 formula vs measured on the infection chains",
         "subtitle": (f"v12 NGM {r0_v12} (per-day rates, no infectious period) | empirical: mean "
                      f"{mean_r0e:.2f} secondary infections of the first {EARLY_CASES_FRACTION:.0%} of cases "
                      f"after patient zero (patient zero: mean "
                      f"{np.mean([s['patient_zero_secondary'] for s in summ]):.1f})"),
         "xtitle": "Run", "ytitle": "Secondary infections per case", "traces": r0_traces, "categorical": True,
         "layout": {"xaxis": {"type": "category"}, "hovermode": "closest"}},
        {"id": "rt", "label": "Rt vs R_case", "title": "Rt (v12) vs case reproduction number (corrected)",
         "subtitle": ("R_case 7d = secondary infections (direct + through objects, until the end of the horizon) "
                      "per subject infected in the last 7 days; cohorts after the dotted line are cut by "
                      "the horizon"),
         "ytitle": "Reproduction number", "traces": rt_traces, "xrange": [0, H],
         "layout": {"yaxis2": {"overlaying": "y", "side": "right", "showgrid": False, "rangemode": "tozero",
                               "title": {"text": "Cohort size (all runs)"}},
                    "margin": {"r": 70}}},
        {"id": "rs", "label": "Rs", "title": "Rs 7-day: v12 vs corrected",
         "subtitle": (f"{share:.0%} of all new infections came through objects; v12 Rs leaves them out"),
         "ytitle": "New infections per infected subject (7 days)", "traces": rs_traces, "xrange": [0, H]},
    ]
    meta = {"file": f"r_numbers_{res.key}", "label": f"Reproduction numbers, v12 vs corrected: {res.label}",
            "subtitle": f"{VERSION} Delta, {len(res.runs)} runs, horizon {H} days"}
    write_interactive_page(path, f"Reproduction numbers: {res.label}", tabs, meta, plotly_js)


def write_schedule_csvs(res: ScheduleResult, folder: Path, config: SimulationConfig) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder / "step_aggregate.csv", step_aggregate_rows(res, config))
    if SAVE_R_NUMBERS_CSV:
        write_csv(folder / "r_numbers.csv",
                  [{"run_id": i, **row} for i, r in enumerate(res.runs) for row in compute_r_numbers(r, config)],
                  R_FIELDS)
        write_csv(folder / "r_numbers_fixed.csv",
                  [{"run_id": i, **row} for i, r in enumerate(res.runs) for row in compute_r_fixed(r, config)],
                  R_FIXED_FIELDS)
        write_csv(folder / "r_fixed_summary.csv",
                  [{"run_id": i, **r_fixed_run_summary(r, config)} for i, r in enumerate(res.runs)],
                  R_FIXED_SUMMARY_FIELDS)
    write_csv(folder / "run_summary.csv",
              [{"run_id": i, **r.summary} for i, r in enumerate(res.runs)], RUN_SUMMARY_FIELDS)
    write_csv(folder / "sigmoid_fit.csv", res.fits, FIT_FIELDS)
    cleaning_days = [(h + 1) / config.steps_per_day for h in np.flatnonzero(res.mask)]
    write_csv(folder / "cleaning_schedule.csv",
              [{"step": int(h), "day": d, "hour_of_day": int(h) % config.steps_per_day}
               for h, d in zip(np.flatnonzero(res.mask), cleaning_days)],
              ["step", "day", "hour_of_day"])


# =========================================================
# PLOTS
# =========================================================

COLOR_MAIN = "#257de0"
COLOR_FIT = "#f47230"
COLOR_PASS = "#2370cd"
COLOR_FAIL = "#d64545"
COLOR_BEST = "#1f9e5a"


def sawtooth(days: np.ndarray, pre: np.ndarray, post: np.ndarray, mask: np.ndarray) -> Tuple[List[float], List[float]]:
    """x/y of a curve that shows every cleaning as a vertical drop: at a cleaning step the
    pre-cleaning value is followed by the post-cleaning value at the same time."""
    x: List[float] = []
    y: List[float] = []
    for h in range(len(days)):
        x.append(float(days[h]))
        y.append(float(pre[h]))
        if mask[h]:
            x.append(float(days[h]))
            y.append(float(post[h]))
    return x, y


def write_plotly_js(run_root: Path) -> Path:
    """One local copy of plotly.js for all interactive plots of the run (works offline)."""
    from plotly.offline import get_plotlyjs
    path = run_root / "plotly.min.js"
    path.write_text(get_plotlyjs(), encoding="utf-8")
    return path


# Self-contained page around plotly.js: one plot per tab (16:9), legend (top right: drag by its header,
# scale from its corner, reset button, collapse from its arrow; position kept per file and tab in
# localStorage; the PNG export puts it where it is on screen, none when collapsed),
# collapsible navigator mini-map (bottom right), dark mode, PNG export of the visible view.
# Tokens __PLOTLY_JS__, __TITLE__, __TABS__, __META__ are replaced by write_interactive_page.
INTERACTIVE_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>__TITLE__</title>
<script src="__PLOTLY_JS__"></script>
<style>
  :root { --bg:#f4f5f7; --panel:#ffffff; --text:#222428; --muted:#6b7078; --border:#d9dce1;
          --accent:#257de0; --tab:#e9ebef; --shadow:0 2px 10px rgba(0,0,0,.12); }
  body.dark { --bg:#232428; --panel:#2e3035; --text:#e4e6ea; --muted:#9aa0a8; --border:#44474e;
              --accent:#4c9bf0; --tab:#383b41; --shadow:0 2px 12px rgba(0,0,0,.45); }
  * { box-sizing:border-box; }
  html, body { margin:0; height:100%; }
  body { background:var(--bg); color:var(--text); font:14px system-ui, "Segoe UI", Arial, sans-serif; }
  header { display:flex; align-items:center; gap:16px; padding:10px 18px 0; flex-wrap:wrap; }
  header h1 { font-size:16px; font-weight:600; margin:0; }
  header .sub { color:var(--muted); font-size:12px; }
  header .spacer { flex:1; }
  .btn { background:var(--panel); color:var(--text); border:1px solid var(--border); border-radius:6px;
         padding:5px 12px; cursor:pointer; font:inherit; font-size:13px; }
  .btn:hover { border-color:var(--accent); }
  nav.tabs { display:flex; gap:4px; padding:10px 18px 0; border-bottom:1px solid var(--border); }
  nav.tabs button { background:var(--tab); color:var(--muted); border:1px solid var(--border); border-bottom:none;
                    border-radius:8px 8px 0 0; padding:7px 16px; cursor:pointer; font:inherit; }
  nav.tabs button.active { background:var(--panel); color:var(--text); font-weight:600;
                           position:relative; top:1px; }
  .hint { color:var(--muted); font-size:12px; padding:6px 18px 0; }
  main { padding:8px 18px 18px; }
  .tab-page { display:none; }
  .tab-page.active { display:block; }
  /* 34px above and below the frame: room for the collapsed legend (above) and navigator (below) */
  .plot-wrap { position:relative; width:min(100%, calc((100vh - 220px) * 16 / 9)); aspect-ratio:16 / 9;
               margin:34px auto; background:var(--panel); border:1px solid var(--border); border-radius:8px; }
  .plot { position:absolute; inset:0; }
  .floating { position:absolute; background:var(--panel); border:1px solid var(--border); border-radius:8px;
              box-shadow:var(--shadow); z-index:5; font-size:12px; opacity:.96; }
  .floating .head { display:flex; align-items:center; gap:8px; padding:5px 9px; cursor:pointer;
                    user-select:none; font-weight:600; }
  .floating .head .chev { margin-left:auto; color:var(--muted); transition:transform .15s; }
  .floating.collapsed .head .chev { transform:rotate(-90deg); }
  .floating.collapsed .body { display:none; }
  .legend { top:62px; right:22px; max-width:46%; }
  .legend.collapsed { top:auto; bottom:calc(100% + 5px); right:0; }
  .legend .body { padding:2px 6px 6px; }
  .legend .row { display:flex; align-items:center; gap:8px; padding:3px 4px; border-radius:4px; cursor:pointer; }
  .legend .row:hover { background:var(--tab); }
  .legend .row.off { opacity:.4; }
  .legend .sw { width:22px; height:0; border-top:3px solid; flex:none; }
  .legend .sw.fill { height:10px; border-top:none; }
  .legend .sw.mark { width:10px; height:10px; border:none; border-radius:2px; transform:rotate(45deg); }
  .legend { transform-origin:0 0; }
  .legend .head { cursor:move; }
  .legend.collapsed .head { cursor:pointer; }
  .legend .reset { margin-left:auto; border:1px solid var(--border); background:var(--tab); color:var(--muted);
                   border-radius:4px; font:inherit; font-size:11px; line-height:1; padding:2px 5px; cursor:pointer; }
  .legend .reset:hover { color:var(--text); border-color:var(--accent); }
  .legend .reset + .chev { margin-left:0; }
  .legend .grip { position:absolute; right:1px; bottom:1px; width:12px; height:12px; cursor:nwse-resize;
                  border-bottom-right-radius:7px; opacity:.7;
                  background:linear-gradient(135deg, transparent 55%, var(--muted) 55%, var(--muted) 65%,
                             transparent 65%, transparent 75%, var(--muted) 75%, var(--muted) 85%, transparent 85%); }
  .legend .grip:hover { opacity:1; }
  .legend.collapsed .reset, .legend.collapsed .grip { display:none; }
  .legend .head .chev { cursor:pointer; padding:1px 5px; border-radius:4px; }
  .legend .head .chev:hover { color:var(--text); background:var(--tab); }
  .minimap { bottom:66px; right:22px; width:max(220px, 24%); }
  .minimap.collapsed { bottom:auto; top:calc(100% + 5px); right:0; width:auto; }
  .floating.collapsed { box-shadow:none; opacity:1; }
  .minimap .body { padding:0 6px 6px; }
  .minimap .mini { width:100%; aspect-ratio:16 / 9; cursor:crosshair; }
</style>
</head>
<body>
<header>
  <h1 id="page-title"></h1>
  <span class="sub" id="page-sub"></span>
  <span class="spacer"></span>
  <button class="btn" id="theme-btn" title="Light / dark mode"></button>
</header>
<nav class="tabs" id="tabs"></nav>
<div class="hint">Scroll = zoom, drag = zoom box (pan from the toolbar), double click = autoscale.
  Navigator: click or drag to move the view. Camera button = PNG of the visible view (16:9).</div>
<main id="pages"></main>
<script>
const TABS = __TABS__;
const META = __META__;
const THEMES = {
  light: { paper:"#ffffff", font:"#222428", grid:"#e6e8ec", zero:"#c9ccd2", hoverbg:"#ffffff",
           legendbg:"rgba(255,255,255,0.88)", rect:"#e0452f", rectfill:"rgba(224,69,47,0.10)" },
  dark:  { paper:"#2e3035", font:"#e4e6ea", grid:"#41444b", zero:"#5a5e66", hoverbg:"#383b41",
           legendbg:"rgba(46,48,53,0.88)", rect:"#ff6b57", rectfill:"rgba(255,107,87,0.14)" }
};
let theme = localStorage.getItem("graph_inf_theme") || "dark";
const pages = {};   // tab id -> {gd, mini, rendered, tab}

function themeLayout(t) {
  const c = THEMES[t];
  return {
    paper_bgcolor: c.paper, plot_bgcolor: c.paper, font: { color: c.font },
    "xaxis.gridcolor": c.grid, "yaxis.gridcolor": c.grid,
    "xaxis.zerolinecolor": c.zero, "yaxis.zerolinecolor": c.zero,
    "xaxis.linecolor": c.zero, "yaxis.linecolor": c.zero,
    "hoverlabel.bgcolor": c.hoverbg, "hoverlabel.font.color": c.font,
    "modebar.bgcolor": "rgba(0,0,0,0)", "modebar.color": c.font, "modebar.activecolor": "#4c9bf0"
  };
}

function nested(flat) {   // {"a.b": 1} -> {a: {b: 1}}
  const out = {};
  for (const [k, v] of Object.entries(flat)) {
    const parts = k.split("."); let o = out;
    parts.slice(0, -1).forEach(p => { o[p] = o[p] || {}; o = o[p]; });
    o[parts[parts.length - 1]] = v;
  }
  return out;
}

function merge(a, b) {
  for (const [k, v] of Object.entries(b)) {
    if (v && typeof v === "object" && !Array.isArray(v)) { a[k] = merge(a[k] || {}, v); } else { a[k] = v; }
  }
  return a;
}

function clone(o) { return JSON.parse(JSON.stringify(o || {})); }

function mainLayout(tab) {
  const base = {
    title: { text: tab.title + "<br><sup>" + tab.subtitle + "</sup>", x: 0.01, xanchor: "left", font: { size: 16 } },
    margin: { l: 72, r: 22, t: 62, b: 58 },
    xaxis: { title: { text: tab.xtitle || "Day" }, autorange: true, showline: true },
    yaxis: { title: { text: tab.ytitle }, autorange: true, rangemode: "tozero", showline: true },
    hovermode: "x unified", showlegend: false, autosize: true,
  };
  return merge(merge(base, clone(tab.layout)), nested(themeLayout(theme)));
}

function fullRange(tab) {
  let xmin = Infinity, xmax = -Infinity, ymax = 0;
  tab.traces.forEach(t => {
    (t.x || []).forEach(v => { if (typeof v === "number") { xmin = Math.min(xmin, v); xmax = Math.max(xmax, v); } });
    if (t.yaxis === "y2") return;   // secondary axis: its own scale
    (t.y || []).forEach(v => { if (typeof v === "number" && v > ymax) ymax = v; });
  });
  return { x: tab.xrange || [xmin, xmax], y: tab.yrange || [0, (ymax || 1) * 1.05] };
}

function baseShapes(tab) { return clone((tab.layout || {}).shapes || []); }

function miniLayout(tab) {
  const r = fullRange(tab), lx = (tab.layout || {}).xaxis || {};
  const xaxis = { range: r.x, visible: false, fixedrange: true };
  if (lx.type) { xaxis.type = lx.type; xaxis.categoryorder = lx.categoryorder; xaxis.categoryarray = lx.categoryarray; }
  return merge({
    margin: { l: 2, r: 2, t: 2, b: 2 }, showlegend: false, autosize: true,
    barmode: (tab.layout || {}).barmode, xaxis,
    yaxis: { range: r.y, visible: false, fixedrange: true },
    yaxis2: { overlaying: "y", visible: false, fixedrange: true, rangemode: "tozero" },
    shapes: baseShapes(tab),
  }, nested(themeLayout(theme)));
}

function miniTraces(tab) {
  return tab.traces.map(t => Object.assign({}, t, {
    hoverinfo: "skip", hovertemplate: null,
    line: Object.assign({}, t.line || {}, { width: 1 }),
    marker: Object.assign({}, t.marker || {}, { size: 3 }),
  }));
}

function updateRect(p) {
  const fl = p.gd._fullLayout, c = THEMES[theme];
  if (!fl || !fl.xaxis) return;
  const [x0, x1] = fl.xaxis.range, [y0, y1] = fl.yaxis.range;
  Plotly.relayout(p.mini, { shapes: baseShapes(p.tab).concat([{ type: "rect", xref: "x", yref: "y", x0, x1, y0, y1,
    line: { color: c.rect, width: 1.6 }, fillcolor: c.rectfill }]) });
}

function exportPNG(p) {
  const gd = p.gd, fl = gd._fullLayout, c = THEMES[theme];
  const layout = JSON.parse(JSON.stringify(gd.layout));
  layout.xaxis = Object.assign(layout.xaxis || {}, { range: fl.xaxis.range.slice(), autorange: false });
  layout.yaxis = Object.assign(layout.yaxis || {}, { range: fl.yaxis.range.slice(), autorange: false });
  const legend = exportLegend(p, c);   // null when the legend box is collapsed
  layout.showlegend = !!legend;
  if (legend) layout.legend = legend;
  layout.font = Object.assign(layout.font || {}, { size: 18 });
  layout.title.font = { size: 24 };
  layout.margin = { l: 100, r: 30, t: 90, b: 80 };
  layout.width = 1920; layout.height = 1080;
  const r = fl.xaxis.range.map(v => Number(v).toFixed(2));
  const span = p.tab.categorical ? "" : `_day${r[0]}-${r[1]}`;
  Plotly.toImage({ data: gd.data, layout }, { format: "png", width: 1920, height: 1080 }).then(url => {
    const a = document.createElement("a");
    a.href = url; a.download = `${META.file}_${p.tab.id}${span}.png`; a.click();
  });
}

function placeLegend(p) {   // stored position (fractions of the frame) and scale -> the legend box
  const box = p.legendBox, st = p.legendState;
  const free = !!st.pos && !box.classList.contains("collapsed");   // collapsed: CSS spot above the frame
  box.style.left = free ? (st.pos.x * 100) + "%" : "";
  box.style.top = free ? (st.pos.y * 100) + "%" : "";
  box.style.right = free ? "auto" : "";
  box.style.width = free && st.width ? st.width + "px" : "";
  box.style.transform = free && st.scale !== 1 ? `scale(${st.scale})` : "";
  saveLegend(p);
}
function pinLegend(p) {   // switch from the CSS start spot to an explicit position, same place on screen
  const box = p.legendBox, w = box.parentElement.getBoundingClientRect(), b = box.getBoundingClientRect();
  p.legendState.width = box.offsetWidth + 1;   // keep the line breaks when the box moves to the right
  p.legendState.pos = { x: (b.left - w.left) / w.width, y: (b.top - w.top) / w.height };
  placeLegend(p);
}
function legendKey(tabId) { return "graph_inf_legend:" + location.pathname + ":" + tabId; }
function loadLegend(tabId) {   // stored state of this file and tab, or the start state
  const start = { pos: null, scale: 1, width: null };
  try {
    const s = JSON.parse(localStorage.getItem(legendKey(tabId)) || "null");
    const ok = v => typeof v === "number" && isFinite(v);
    if (!s || !s.pos || !ok(s.pos.x) || !ok(s.pos.y) || !ok(s.scale)) return start;
    return { pos: { x: Math.min(Math.max(s.pos.x, 0), 0.98), y: Math.min(Math.max(s.pos.y, 0), 0.98) },
             scale: Math.min(Math.max(s.scale, 0.5), 3), width: ok(s.width) ? s.width : null };
  } catch (e) { return start; }
}
function saveLegend(p) {   // start state: nothing stored
  try {
    if (p.legendState.pos) localStorage.setItem(legendKey(p.tab.id), JSON.stringify(p.legendState));
    else localStorage.removeItem(legendKey(p.tab.id));
  } catch (e) { /* storage blocked: the legend still works, it is just not remembered */ }
}
function resetLegend(p) {
  p.legendState = { pos: null, scale: 1, width: null };
  placeLegend(p);
}
function dragWith(el, ev, onMove) {   // pointer drag on el; onMove(dx, dy); returns nothing
  const sx = ev.clientX, sy = ev.clientY;
  el.setPointerCapture(ev.pointerId);
  const move = e => onMove(e.clientX - sx, e.clientY - sy);
  const up = () => { el.removeEventListener("pointermove", move); el.removeEventListener("pointerup", up);
                     el.removeEventListener("pointercancel", up); };
  el.addEventListener("pointermove", move);
  el.addEventListener("pointerup", up);
  el.addEventListener("pointercancel", up);
}
function attachLegendControls(p) {
  const box = p.legendBox, head = box.querySelector(".head");
  const reset = document.createElement("button");
  reset.className = "reset"; reset.textContent = "\u21BA"; reset.title = "Legend back to its start position and size";
  reset.onclick = ev => { ev.stopPropagation(); resetLegend(p); };
  head.insertBefore(reset, head.querySelector(".chev"));
  const grip = document.createElement("div");
  grip.className = "grip"; grip.title = "Drag to scale the legend";
  box.appendChild(grip);
  box._onToggle = () => placeLegend(p);
  head.querySelector(".chev").title = "Collapse / expand the legend";
  head.addEventListener("pointerdown", ev => {   // move: drag the header (a plain click still collapses)
    if (ev.button !== 0 || box.classList.contains("collapsed") || ev.target.closest(".reset, .chev")) return;
    const w = box.parentElement.getBoundingClientRect(), b = box.getBoundingClientRect();
    let moved = false;
    dragWith(head, ev, (dx, dy) => {
      if (!moved && Math.hypot(dx, dy) < 4) return;
      if (!moved) { moved = true; pinLegend(p); }
      const left = Math.min(Math.max(b.left - w.left + dx, 0), Math.max(w.width - b.width, 0));
      const top = Math.min(Math.max(b.top - w.top + dy, 0), Math.max(w.height - b.height, 0));
      p.legendState.pos = { x: left / w.width, y: top / w.height };
      placeLegend(p);
      box._dragEnd = Date.now();
    });
  });
  grip.addEventListener("pointerdown", ev => {   // scale: drag the corner grip
    if (ev.button !== 0) return;
    ev.preventDefault(); ev.stopPropagation();
    if (!p.legendState.pos) pinLegend(p);
    const b = box.getBoundingClientRect(), s0 = p.legendState.scale;
    dragWith(grip, ev, (dx, dy) => {
      const f = ((b.width + dx) / b.width + (b.height + dy) / b.height) / 2;
      p.legendState.scale = Math.min(Math.max(s0 * f, 0.5), 3);
      placeLegend(p);
    });
  });
}
function exportLegend(p, c) {   // Plotly legend at the on-screen spot of the legend box, or null
  const box = p.legendBox, st = p.legendState;
  if (box.classList.contains("collapsed")) return null;
  const leg = { bgcolor: c.legendbg, bordercolor: c.grid, borderwidth: 1, font: { size: Math.round(18 * st.scale) } };
  if (!st.pos) return Object.assign(leg, { x: 0.995, y: 0.99, xanchor: "right", yanchor: "top" });   // start spot
  // edges of the legend rows (the PNG legend has no header) in Plotly legend units:
  // fractions of the plotting area (0..1 inside the axes)
  const gs = p.gd._fullLayout._size, g = p.gd.getBoundingClientRect();
  const b = box.querySelector(".body").getBoundingClientRect();
  const fx = v => (v - g.left - gs.l) / gs.w, fy = v => 1 - (v - g.top - gs.t) / gs.h;
  const left = fx(b.left), right = fx(b.right), top = fy(b.top), bottom = fy(b.bottom);
  const toRight = left + right > 1, toBottom = top + bottom < 1;   // anchor on the nearer edges
  return Object.assign(leg, { x: toRight ? right : left, xanchor: toRight ? "right" : "left",
                              y: toBottom ? bottom : top, yanchor: toBottom ? "bottom" : "top" });
}
function buildLegend(p, box) {
  const body = box.querySelector(".body");
  p.tab.traces.forEach((t, i) => {
    if (t.showlegend === false) return;   // other members of a legend group
    const members = t.legendgroup
      ? p.tab.traces.map((u, j) => (u.legendgroup === t.legendgroup ? j : -1)).filter(j => j >= 0) : [i];
    const row = document.createElement("div");
    row.className = "row" + (t.visible === false ? " off" : "");
    const sw = document.createElement("span");
    if (t.fill) { sw.className = "sw fill"; sw.style.background = t.fillcolor; }
    else if (t.type === "bar") { sw.className = "sw fill"; sw.style.background = t.marker.color; }
    else if (t.mode === "markers") { sw.className = "sw mark"; sw.style.background = t.marker.color; }
    else { sw.className = "sw"; sw.style.borderColor = t.line.color;
           if (t.line.dash) sw.style.borderTopStyle = t.line.dash === "dot" ? "dotted" : "dashed"; }
    const label = document.createElement("span"); label.textContent = t.name;
    row.append(sw, label);
    row.onclick = () => {
      const vis = row.classList.toggle("off") ? false : true;
      Plotly.restyle(p.gd, { visible: vis }, members);
      Plotly.restyle(p.mini, { visible: vis }, members);
    };
    body.appendChild(row);
  });
}

function floating(cls, title, collapsed) {
  const box = document.createElement("div");
  box.className = "floating " + cls + (collapsed ? " collapsed" : "");
  box.innerHTML = `<div class="head"><span>${title}</span><span class="chev">&#9662;</span></div><div class="body"></div>`;
  box.querySelector(".head").onclick = ev => {
    if (Date.now() - (box._dragEnd || 0) < 300) return;   // end of a drag, not a click
    if (box.classList.contains("legend") && !box.classList.contains("collapsed")
        && !ev.target.closest(".chev")) return;   // expanded legend: only the arrow collapses it
    box.classList.toggle("collapsed");
    if (box._onToggle) box._onToggle();
    const mini = box.querySelector(".mini");   // a plot drawn while hidden needs its size again
    if (mini && mini._fullLayout) Plotly.Plots.resize(mini);
  };
  return box;
}

function attachNavigator(p) {
  let dragging = false, pending = null;
  const move = ev => {
    const fl = p.mini._fullLayout, rect = p.mini.getBoundingClientRect();
    const xa = fl.xaxis, ya = fl.yaxis;
    const fx = (ev.clientX - rect.left - xa._offset) / xa._length;
    const fy = (ev.clientY - rect.top - ya._offset) / ya._length;
    const x = xa.range[0] + fx * (xa.range[1] - xa.range[0]);
    const y = ya.range[1] - fy * (ya.range[1] - ya.range[0]);
    const g = p.gd._fullLayout, w = g.xaxis.range[1] - g.xaxis.range[0], h = g.yaxis.range[1] - g.yaxis.range[0];
    pending = { "xaxis.range": [x - w / 2, x + w / 2], "yaxis.range": [y - h / 2, y + h / 2] };
    requestAnimationFrame(() => { if (pending) { Plotly.relayout(p.gd, pending); pending = null; } });
  };
  p.mini.addEventListener("mousedown", ev => { dragging = true; move(ev); ev.preventDefault(); });
  window.addEventListener("mousemove", ev => { if (dragging) move(ev); });
  window.addEventListener("mouseup", () => { dragging = false; });
}

function render(p) {
  const config = {
    responsive: true, displaylogo: false, scrollZoom: true, displayModeBar: true,
    modeBarButtonsToRemove: ["toImage", "lasso2d", "select2d"],
    modeBarButtonsToAdd: [{ name: "Export the visible view as PNG (16:9)", icon: Plotly.Icons.camera,
                            click: () => exportPNG(p) }],
  };
  Plotly.newPlot(p.gd, p.tab.traces, mainLayout(p.tab), config);
  Plotly.newPlot(p.mini, miniTraces(p.tab), miniLayout(p.tab), { staticPlot: true, responsive: true });
  p.gd.on("plotly_relayout", () => updateRect(p));
  p.gd.on("plotly_relayouting", () => updateRect(p));
  p.gd.on("plotly_afterplot", () => updateRect(p));
  attachNavigator(p);
  p.rendered = true;
  updateRect(p);
}

function showTab(id) {
  document.querySelectorAll("nav.tabs button").forEach(b => b.classList.toggle("active", b.dataset.id === id));
  document.querySelectorAll(".tab-page").forEach(d => d.classList.toggle("active", d.dataset.id === id));
  const p = pages[id];
  if (!p.rendered) render(p); else { Plotly.Plots.resize(p.gd); Plotly.Plots.resize(p.mini); }
}

function applyTheme() {
  document.body.classList.toggle("dark", theme === "dark");
  document.getElementById("theme-btn").textContent = theme === "dark" ? "☀ Light mode" : "☾ Dark mode";
  Object.values(pages).forEach(p => {
    if (!p.rendered) return;
    Plotly.relayout(p.gd, themeLayout(theme));
    Plotly.relayout(p.mini, themeLayout(theme)).then(() => updateRect(p));
  });
}

document.getElementById("page-title").textContent = META.label;
document.getElementById("page-sub").textContent = META.subtitle;
document.getElementById("theme-btn").onclick = () => {
  theme = theme === "dark" ? "light" : "dark";
  localStorage.setItem("graph_inf_theme", theme);
  applyTheme();
};
const nav = document.getElementById("tabs"), main = document.getElementById("pages");
TABS.forEach(tab => {
  const b = document.createElement("button"); b.textContent = tab.label; b.dataset.id = tab.id;
  b.onclick = () => showTab(tab.id); nav.appendChild(b);
  const page = document.createElement("div"); page.className = "tab-page"; page.dataset.id = tab.id;
  const wrap = document.createElement("div"); wrap.className = "plot-wrap";
  const gd = document.createElement("div"); gd.className = "plot";
  const legend = floating("legend", "Legend", false);
  const minimap = floating("minimap", "Navigator", !!tab.categorical);   // few bars: start collapsed
  const mini = document.createElement("div"); mini.className = "mini";
  minimap.querySelector(".body").appendChild(mini);
  wrap.append(gd, legend, minimap); page.appendChild(wrap); main.appendChild(page);
  pages[tab.id] = { tab, gd, mini, rendered: false, legendBox: legend,
                    legendState: loadLegend(tab.id) };
  buildLegend(pages[tab.id], legend);
  attachLegendControls(pages[tab.id]);
  placeLegend(pages[tab.id]);
});
applyTheme();
showTab(TABS[0].id);
</script>
</body>
</html>
"""


def _trace_line(name: str, x, y, color: str, width: float = 1.3, visible: bool = True) -> Dict[str, Any]:
    return {"type": "scatter", "mode": "lines", "name": name, "x": x, "y": y, "visible": visible,
            "line": {"color": color, "width": width}, "hovertemplate": "%{y:.4f}"}


def _trace_band(name: str, days: np.ndarray, mean: np.ndarray, sd: np.ndarray, fillcolor: str) -> Dict[str, Any]:
    return {"type": "scatter", "mode": "lines", "name": name,
            "x": np.round(np.concatenate([days, days[::-1]]), 6).tolist(),
            "y": np.round(np.concatenate([mean + sd, (mean - sd)[::-1]]), 6).tolist(),
            "fill": "toself", "fillcolor": fillcolor, "line": {"width": 0, "color": fillcolor},
            "hoverinfo": "skip", "visible": False}


def plot_avg_viral_load_html(path: Path, res: ScheduleResult, baseline: Optional[ScheduleResult],
                             config: SimulationConfig, plotly_js: Path) -> None:
    """
    Interactive page for the average viral load per step (plotly.js, works offline):
      tab 1  mean object viral load (all objects); every cleaning is a vertical drop from the
             load just before the cleaning to the load after it (sawtooth)
      tab 2  mean viral load of infected subjects
    One plot per tab, 16:9, autoscaled when it opens. Collapsible legend (top right: click a row
    to show / hide a curve), collapsible navigator mini-map (bottom right: the whole plot with a
    rectangle for the visible part; click or drag to move the view), dark mode, and a camera
    button that exports exactly the visible view as a 1920x1080 PNG with its legend.
    """
    days = step_days(config)
    d = np.round(days, 6).tolist()
    pre_m, pre_sd = mean_sd(series_matrix(res, "mean_object_viral_load_pre_cleaning", config))
    post_m, _ = mean_sd(series_matrix(res, "mean_object_viral_load", config))
    subj_m, subj_sd = mean_sd(series_matrix(res, "mean_infected_subject_viral_load", config))
    n_runs = len(res.runs)
    band_color = "rgba(37,125,224,0.18)"

    obj_traces: List[Dict[str, Any]] = []
    subj_traces: List[Dict[str, Any]] = []
    if baseline is not None and baseline is not res:
        b_obj, _ = mean_sd(series_matrix(baseline, "mean_object_viral_load", config))
        b_subj, _ = mean_sd(series_matrix(baseline, "mean_infected_subject_viral_load", config))
        obj_traces.append(_trace_line("Baseline (no cleaning)", d, np.round(b_obj, 6).tolist(), "#8a8f98", 1.2))
        subj_traces.append(_trace_line("Baseline (no cleaning)", d, np.round(b_subj, 6).tolist(), "#8a8f98", 1.2))

    obj_traces.append(_trace_band("+/- 1 SD (before cleaning)", days, pre_m, pre_sd, band_color))
    x, y = sawtooth(days, pre_m, post_m, res.mask)
    obj_traces.append(_trace_line(f"{res.label} (mean of {n_runs} runs)", np.round(x, 6).tolist(),
                                  np.round(y, 6).tolist(), COLOR_MAIN))
    n_clean = int(res.mask.sum())
    if n_clean:
        obj_traces.append({
            "type": "scatter", "mode": "markers", "name": f"Cleaning ({n_clean})",
            "x": np.round(days[res.mask], 6).tolist(), "y": np.round(pre_m[res.mask], 6).tolist(),
            "marker": {"symbol": "triangle-down", "size": 7, "color": COLOR_FIT},
            "hovertemplate": "cleaning, load before %{y:.4f}", "visible": False,
        })

    subj_traces.append(_trace_band("+/- 1 SD", days, subj_m, subj_sd, band_color))
    subj_traces.append(_trace_line(f"{res.label} (mean of {n_runs} runs)", d, np.round(subj_m, 6).tolist(),
                                   COLOR_MAIN))

    tabs = [
        {"id": "objects", "label": "Object viral load",
         "title": "Mean object viral load (all objects): before / after each cleaning",
         "subtitle": (f"mean over the horizon: before cleaning {pre_m.mean():.4f}, "
                      f"after cleaning {post_m.mean():.4f}"),
         "ytitle": "Mean object viral load", "traces": obj_traces},
        {"id": "subjects", "label": "Infected subjects viral load",
         "title": "Mean viral load of active infected subjects (removed ones excluded)",
         "subtitle": f"mean over the horizon: {subj_m.mean():.4f}",
         "ytitle": "Mean viral load of infected subjects", "traces": subj_traces},
    ]
    meta = {"file": f"avg_viral_load_{res.key}", "label": f"Average viral load per step: {res.label}",
            "subtitle": f"{VERSION}, mean of {n_runs} runs, horizon {config.horizon_days} days (hourly steps)"}
    write_interactive_page(path, f"Average viral load: {res.label}", tabs, meta, plotly_js)


def write_interactive_page(path: Path, title: str, tabs: List[Dict[str, Any]], meta: Dict[str, Any],
                           plotly_js: Path) -> None:
    """
    Write one interactive page (INTERACTIVE_HTML_TEMPLATE). Every tab is a dict with
      id, label (tab button), title, subtitle, ytitle, xtitle (default "Day"),
      traces (plotly.js trace dicts; legendgroup + showlegend False = one legend row per group),
      layout (optional extra plotly layout: shapes, annotations, axis type, barmode, hovermode),
      xrange / yrange (optional full range for the navigator), categorical (no day span in PNG name).
    meta: file (PNG name prefix), label and subtitle (page header).
    """
    import json
    import os

    js_rel = os.path.relpath(plotly_js, path.parent).replace("\\", "/")
    html = (INTERACTIVE_HTML_TEMPLATE
            .replace("__PLOTLY_JS__", js_rel)
            .replace("__TITLE__", title)
            .replace("__TABS__", json.dumps(tabs))
            .replace("__META__", json.dumps(meta)))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")


def plot_spread_sigmoid_html(path: Path, res: ScheduleResult, baseline: Optional[ScheduleResult],
                             config: SimulationConfig, plotly_js: Path) -> None:
    """
    Interactive page (same viewer as the average viral load):
      tab 1  % infected subjects over the horizon: every run, the mean, the baseline mean, the
             logistic (sigmoid) fit, the 50% target and the inflection day t_mid
      tab 2  new infections per day (mean of the runs) with the derivative of the fit
    """
    days = step_days(config)
    d = np.round(days, 6).tolist()
    H = config.horizon_days
    curves = infected_fraction_runs(res, config)
    mean = curves.mean(axis=0)
    fit = res.fits[0] if res.fits else {}
    tt = np.linspace(0, H, 600)
    has_fit = fit.get("K") is not None

    spread: List[Dict[str, Any]] = []
    for i, c in enumerate(curves):
        t = _trace_line(f"Single runs ({len(curves)})", d, np.round(100 * c, 4).tolist(),
                        "rgba(150,155,165,0.55)", 0.8)
        t.update({"legendgroup": "runs", "showlegend": i == 0, "hoverinfo": "skip"})
        t.pop("hovertemplate")
        spread.append(t)
    if baseline is not None and baseline is not res:
        b = 100 * infected_fraction_runs(baseline, config).mean(axis=0)
        t = _trace_line("Baseline mean (no cleaning)", d, np.round(b, 4).tolist(), "#8a8f98", 1.6)
        t["line"]["dash"] = "dot"
        spread.append(t)
    spread.append(_trace_line(f"Ever infected: mean of {len(curves)} runs", d, np.round(100 * mean, 4).tolist(),
                              COLOR_MAIN, 2.4))
    # v16: active infected and removed (means of the runs)
    act = 100 * np.vstack([r_.series["active_infected_subjects"] for r_ in res.runs]).mean(axis=0) / config.n_subjects
    rem = 100 * np.vstack([r_.series["removed_subjects"] for r_ in res.runs]).mean(axis=0) / config.n_subjects
    spread.append(_trace_line("Active infected (not removed): mean", d, np.round(act, 4).tolist(), "#1f9e5a", 1.8))
    t = _trace_line("Removed: mean", d, np.round(rem, 4).tolist(), "#a65fd6", 1.6)
    t["line"]["dash"] = "dashdot"
    spread.append(t)
    if has_fit:
        K, r, tm = fit["K"], fit["r_per_day"], fit["t_mid_day"]
        t = _trace_line("Logistic fit K/(1+e^(-r(t-t_mid)))", np.round(tt, 4).tolist(),
                        np.round(100 * logistic_curve(tt, K, r, tm), 4).tolist(), COLOR_FIT, 2)
        t["line"]["dash"] = "dash"
        spread.append(t)
    target = 100 * TARGET_MAX_INFECTED_FRACTION
    t = _trace_line(f"Target: max {TARGET_MAX_INFECTED_FRACTION:.0%} at day {H}", [0, H], [target, target],
                    COLOR_FAIL, 1.2)
    t["line"]["dash"] = "dash"
    t["hoverinfo"] = "skip"
    t.pop("hovertemplate")
    spread.append(t)
    if has_fit and 0 <= fit["t_mid_day"] <= H:
        t = _trace_line(f"Inflection day {fit['t_mid_day']:.1f}", [fit["t_mid_day"]] * 2, [0, 100], "#b9bec7", 1)
        t["line"]["dash"] = "dot"
        t["hoverinfo"] = "skip"
        t.pop("hovertemplate")
        spread.append(t)

    if has_fit:
        note = (f"K {100 * fit['K']:.1f}%, r {fit['r_per_day']:.3f}/day, t_mid {fit['t_mid_day']:.1f} d, "
                f"doubling {fit['doubling_time_days']:.1f} d, R² {fit['r2']:.3f}")
        if fit["status"] == "inflection_beyond_horizon":
            note += " (inflection after the horizon: only the lower part of the S is seen)"
    else:
        note = f"no sigmoid fit ({fit.get('status', 'n/a')})"
    note += (f" | final mean {100 * mean[-1]:.1f}%, runs passing "
             f"{res.stats['pass_count']}/{res.stats['replicates']}")

    spd = config.steps_per_day
    per_day = np.vstack([r_.series["new_subjects"].reshape(H, spd).sum(axis=1) for r_ in res.runs])
    per_day = 100 * per_day.mean(axis=0) / config.n_subjects
    incidence: List[Dict[str, Any]] = [{
        "type": "bar", "name": "New infections per day (mean of runs)",
        "x": (np.arange(H) + 0.5).tolist(), "y": np.round(per_day, 4).tolist(), "width": 0.85,
        "marker": {"color": "rgba(37,125,224,0.6)"}, "hovertemplate": "%{y:.2f}%",
    }]
    if has_fit:
        K, r, tm = fit["K"], fit["r_per_day"], fit["t_mid_day"]
        with np.errstate(over="ignore"):
            e = np.exp(-r * (tt - tm))
            dydt = K * r * e / (1 + e) ** 2
        t = _trace_line("Derivative of the fit", np.round(tt, 4).tolist(), np.round(100 * dydt, 4).tolist(),
                        COLOR_FIT, 2)
        t["line"]["dash"] = "dash"
        incidence.append(t)

    tabs = [
        {"id": "spread", "label": "Infected subjects (%)", "title": "Spread over the horizon and sigmoid fit",
         "subtitle": note, "ytitle": "Infected subjects (%)", "traces": spread, "xrange": [0, H],
         "yrange": [0, 102]},
        {"id": "incidence", "label": "New infections per day",
         "title": "New infections per day and derivative of the sigmoid fit",
         "subtitle": f"peak incidence of the fit K·r/4 = "
                     f"{(100 * fit['peak_incidence_per_day']) if has_fit else float('nan'):.2f}% of subjects per day",
         "ytitle": "New infections (% of subjects / day)", "traces": incidence, "xrange": [0, H],
         "layout": {"bargap": 0.05}},
    ]
    meta = {"file": f"spread_sigmoid_{res.key}", "label": f"Spread and sigmoid fit: {res.label}",
            "subtitle": f"{VERSION}, {len(curves)} runs, horizon {H} days (hourly steps)"}
    write_interactive_page(path, f"Spread and sigmoid: {res.label}", tabs, meta, plotly_js)


def plot_search_path_html(path: Path, results: Sequence[ScheduleResult], config: SimulationConfig,
                          plotly_js: Path) -> None:
    """Interactive search path: every evaluated schedule in search order, bar = mean final %
    infected, whisker = min-max over the runs, label = runs passing, coloured by status."""
    colors = {"baseline": "#8a8f98", "best": COLOR_BEST, "passed": COLOR_PASS, "failed": COLOR_FAIL}
    labels: List[str] = []
    for r in results:
        if r.freq is None:
            labels.append("no cleaning")
        else:
            labels.append(f"{r.freq:g}/day" + (f"<br>-{r.offset} h" if r.offset else ""))
    traces: List[Dict[str, Any]] = []
    annotations: List[Dict[str, Any]] = []
    for status, color in colors.items():
        idx = [i for i, r in enumerate(results) if r.status == status]
        if not idx:
            continue
        m = [100 * results[i].stats["mean_final_infected_fraction"] for i in idx]
        lo = [m_ - 100 * results[i].stats["min_final_infected_fraction"] for m_, i in zip(m, idx)]
        hi = [100 * results[i].stats["max_final_infected_fraction"] - m_ for m_, i in zip(m, idx)]
        traces.append({
            "type": "bar", "name": status, "x": [labels[i] for i in idx], "y": np.round(m, 3).tolist(),
            "marker": {"color": color},
            "error_y": {"type": "data", "symmetric": False, "array": np.round(hi, 3).tolist(),
                        "arrayminus": np.round(lo, 3).tolist(), "thickness": 1.5, "width": 6},
            "customdata": [[results[i].label, results[i].stats["pass_count"], results[i].stats["replicates"],
                            100 * results[i].stats["min_final_infected_fraction"],
                            100 * results[i].stats["max_final_infected_fraction"],
                            results[i].stats["mean_n_cleanings"]] for i in idx],
            "hovertemplate": ("%{customdata[0]}<br>mean final %{y:.1f}% (min %{customdata[3]:.0f}%, "
                              "max %{customdata[4]:.0f}%)<br>runs passing %{customdata[1]}/%{customdata[2]}"
                              "<br>cleanings %{customdata[5]:.0f}<extra></extra>"),
        })
    for i, r in enumerate(results):
        top = 100 * r.stats["max_final_infected_fraction"]
        annotations.append({"x": labels[i], "y": top, "yshift": 12, "showarrow": False,
                            "text": f"{r.stats['pass_count']}/{r.stats['replicates']}", "font": {"size": 12}})
    target = 100 * TARGET_MAX_INFECTED_FRACTION
    tabs = [{
        "id": "search", "label": "Search path",
        "title": (f"Cleaning search: target max {TARGET_MAX_INFECTED_FRACTION:.0%} infected at day "
                  f"{config.horizon_days} in >= {SUCCESS_PROBABILITY:.0%} of runs"),
        "subtitle": "bar = mean final % infected, whisker = min-max over runs, label = runs passing, "
                    f"dashed line = target {target:.0f}%",
        "xtitle": "Schedules in the order they were evaluated", "ytitle": "Final infected subjects (%)",
        "traces": traces, "categorical": True,
        "xrange": [-0.5, len(results) - 0.5], "yrange": [0, 110],
        "layout": {
            "barmode": "overlay", "hovermode": "closest",
            "xaxis": {"type": "category", "categoryorder": "array", "categoryarray": labels},
            "shapes": [{"type": "line", "xref": "paper", "x0": 0, "x1": 1, "yref": "y", "y0": target,
                        "y1": target, "line": {"color": COLOR_FAIL, "width": 1.2, "dash": "dash"}}],
            "annotations": annotations,
        },
    }]
    meta = {"file": "search_path", "label": "Cleaning search path",
            "subtitle": f"{VERSION}, {REPLICATES} runs per schedule"}
    write_interactive_page(path, "Cleaning search path", tabs, meta, plotly_js)


# ---------------------------------------------------------
# v16: overall/ (all schedules together)
# ---------------------------------------------------------

OVERALL_COLORS = ["#257de0", "#f47230", "#1f9e5a", "#a65fd6", "#d6b13c", "#3cb8c9", "#e0457b",
                  "#7d8c2e", "#5b6fd6", "#c97a3c", "#3c9e8f", "#b04ad6"]

OVERALL_METRICS = [
    # key, series key, label
    ("ever", "infected_subjects", "Ever infected (%)"),
    ("active", "active_infected_subjects", "Active infected (%)"),
    ("removed", "removed_subjects", "Removed (%)"),
]


def overall_schedules(results: Sequence[ScheduleResult], baseline: ScheduleResult) -> List[ScheduleResult]:
    return list(results) if any(r is baseline for r in results) else [baseline] + list(results)


def write_overall(folder: Path, schedules: Sequence[ScheduleResult], config: SimulationConfig,
                  plotly_js: Path) -> None:
    """
    overall/infected_average.csv   per hourly step, for every schedule: mean / sd / min / max over
                                   its runs of the ever-infected %, and the mean active-infected %
                                   and removed % (all as % of the initial population)
    overall/final_summary.csv      per schedule: final ever-infected % (mean, sd, min, max), runs
                                   passing, peak of active infected, removed subjects
    overall/infected_average.html  the means of all schedules in one plot, one tab per metric
    """
    n = config.n_subjects
    days = step_days(config)
    d = np.round(days, 6).tolist()
    per: Dict[str, Dict[str, np.ndarray]] = {}
    for r in schedules:
        per[r.key] = {k: 100.0 * np.vstack([run.series[sk] for run in r.runs]) / n for k, sk, _ in OVERALL_METRICS}

    rows = []
    for h in range(config.total_steps):
        row: Dict[str, Any] = {"step": h, "day": (h + 1) / config.steps_per_day}
        for r in schedules:
            ever = per[r.key]["ever"][:, h]
            row[f"{r.key}_ever_infected_pct_mean"] = ever.mean()
            row[f"{r.key}_ever_infected_pct_sd"] = ever.std(ddof=1) if ever.size > 1 else 0.0
            row[f"{r.key}_ever_infected_pct_min"] = ever.min()
            row[f"{r.key}_ever_infected_pct_max"] = ever.max()
            row[f"{r.key}_active_infected_pct_mean"] = per[r.key]["active"][:, h].mean()
            row[f"{r.key}_removed_pct_mean"] = per[r.key]["removed"][:, h].mean()
        rows.append(row)
    write_csv(folder / "infected_average.csv", rows)

    write_csv(folder / "final_summary.csv", [{
        "schedule": r.key, "label": r.label, "status": r.status, "runs": len(r.runs),
        "runs_passing": r.stats["pass_count"],
        "final_ever_infected_pct_mean": per[r.key]["ever"][:, -1].mean(),
        "final_ever_infected_pct_sd": per[r.key]["ever"][:, -1].std(ddof=1) if len(r.runs) > 1 else 0.0,
        "final_ever_infected_pct_min": per[r.key]["ever"][:, -1].min(),
        "final_ever_infected_pct_max": per[r.key]["ever"][:, -1].max(),
        "final_active_infected_pct_mean": per[r.key]["active"][:, -1].mean(),
        "final_removed_pct_mean": per[r.key]["removed"][:, -1].mean(),
        "peak_active_infected_pct_mean": per[r.key]["active"].mean(axis=0).max(),
        "peak_active_infected_day": float(days[int(per[r.key]["active"].mean(axis=0).argmax())]),
    } for r in schedules])

    tabs = []
    target = 100 * TARGET_MAX_INFECTED_FRACTION
    for key, _, label in OVERALL_METRICS:
        traces: List[Dict[str, Any]] = []
        ci = 0
        for r in schedules:
            if r.freq is None:
                color, width = "#8a8f98", 1.6
            else:
                color, width = OVERALL_COLORS[ci % len(OVERALL_COLORS)], 2.0
                ci += 1
            m = per[r.key][key].mean(axis=0)
            name = f"{r.label} [{r.stats['pass_count']}/{len(r.runs)}]"
            t = _trace_line(name, d, np.round(m, 4).tolist(), color, width)
            t["hovertemplate"] = "%{y:.1f}%"
            if r.freq is None:
                t["line"]["dash"] = "dot"
            traces.append(t)
        if key == "ever":
            t = _trace_line(f"Target: max {target:.0f}% at day {config.horizon_days}", [0, config.horizon_days],
                            [target, target], COLOR_FAIL, 1.2)
            t["line"]["dash"] = "dash"
            t["hoverinfo"] = "skip"
            t.pop("hovertemplate")
            traces.append(t)
        sub = {
            "ever": "infected at any time, removed included, as % of the initial population (the goal is measured on this)",
            "active": "infected and not yet removed, as % of the initial population",
            "removed": f"removed {config.removal_min_days}-{config.removal_max_days} days after infection, "
                       "as % of the initial population",
        }[key]
        tabs.append({"id": key, "label": label, "title": f"{label}: mean of the runs, every schedule",
                     "subtitle": sub + " | [runs passing / runs] in the legend",
                     "ytitle": label, "traces": traces, "xrange": [0, config.horizon_days],
                     "yrange": [0, 102]})
    meta = {"file": "overall_infected", "label": "Overall: mean % infected across the runs",
            "subtitle": f"{VERSION}, {REPLICATES} runs per schedule, horizon {config.horizon_days} days"}
    write_interactive_page(folder / "infected_average.html", "Overall: mean % infected", tabs, meta, plotly_js)


def plot_model_curves_html(path: Path, config: SimulationConfig, plotly_js: Path) -> None:
    """
    Interactive page with the two model curves of v12, one per tab:
      tab 1  logistic viral load of a subject V(t) = vmax/(1+e^(-k(t-t0))) for k min / mid / max
      tab 2  surface decay of objects L(t) = L0 e^(-lambda t) per material (no cleaning)
    Both with the infectious threshold; hover shows the exact values.
    """
    thr = config.infectious_threshold
    t0 = config.incubation_mean_days

    def dashed(trace: Dict[str, Any], dash: str) -> Dict[str, Any]:
        trace["line"]["dash"] = dash
        return trace

    def static_line(name: str, x, y, color: str, dash: str) -> Dict[str, Any]:
        trace = dashed(_trace_line(name, x, y, color, 1.2), dash)
        trace["hoverinfo"] = "skip"
        trace.pop("hovertemplate")
        return trace

    t = np.linspace(0, 50, 501)
    subj: List[Dict[str, Any]] = []
    k_mid = (config.logistic_k_min + config.logistic_k_max) / 2
    for k, dash, color in [(config.logistic_k_min, "dot", "#7fb4ee"), (k_mid, "solid", COLOR_MAIN),
                           (config.logistic_k_max, "dash", "#1b5fae")]:
        v = logistic_viral_load(t, config.vmax, k, t0)
        t_thr = t0 - math.log(config.vmax / thr - 1) / k
        subj.append(dashed(_trace_line(f"k = {k:.2f}: infectious from day {t_thr:.1f}", np.round(t, 4).tolist(),
                                       np.round(v, 5).tolist(), color, 2.2), dash))
    subj.append(static_line(f"Infectious threshold {thr}", [0, 50], [thr, thr], COLOR_FAIL, "dash"))
    subj.append(static_line(f"t0 = {t0:g} d (mean incubation)", [t0, t0], [0, config.vmax], "#b9bec7", "dot"))

    t = np.linspace(0, 60, 601)
    obj: List[Dict[str, Any]] = []
    material_colors = ["#257de0", "#1f9e5a", "#f47230", "#a65fd6", "#d6b13c", "#3cb8c9"]
    for (material, lam), color in zip(MATERIAL_DECAY.items(), material_colors):
        duration = math.log(config.vmax / thr) / lam
        obj.append(_trace_line(f"{material} (lambda {lam}/day): above threshold {duration:.1f} d",
                               np.round(t, 4).tolist(), np.round(surface_decay(t, config.vmax, lam), 5).tolist(),
                               color, 2.2))
    obj.append(static_line(f"Threshold {thr}", [0, 60], [thr, thr], COLOR_FAIL, "dash"))

    tabs = [
        {"id": "subject", "label": "Subject viral load", "title": "Subject viral load V(t) = vmax / (1 + e^(-k (t - t0)))",
         "subtitle": (f"vmax {config.vmax:g}, t0 ~ N({t0:g}, {config.incubation_std_days:g}) days, "
                      f"k ~ U({config.logistic_k_min:g}, {config.logistic_k_max:g}); curves drawn at t0 = {t0:g}"),
         "xtitle": "Days since infection", "ytitle": "Viral load", "traces": subj,
         "xrange": [0, 50], "yrange": [0, config.vmax * 1.05]},
        {"id": "objects", "label": "Object surface decay",
         "title": "Object surface load L(t) = L0 e^(-lambda t), L0 = vmax, no cleaning",
         "subtitle": "time above the threshold = ln(vmax / threshold) / lambda",
         "xtitle": "Days since contamination", "ytitle": "Viral load", "traces": obj,
         "xrange": [0, 60], "yrange": [0, config.vmax * 1.05]},
    ]
    meta = {"file": "model_curves", "label": "Model curves (v12 formulas)",
            "subtitle": f"{VERSION}, infectious threshold {thr}"}
    write_interactive_page(path, "Model curves", tabs, meta, plotly_js)


# =========================================================
# RUN FOLDER, SEED, CONFIGURATION
# =========================================================

# Captured once so the folder name, configuration.txt and seed.txt share the same timestamp.
RUN_TIMESTAMP = datetime.now()

def resolve_base_seed(configured: Optional[int]) -> Tuple[int, str]:
    if configured is None:
        return secrets.randbits(63), "random_generated"
    return int(configured), "fixed"


def prepare_run_root() -> Path:
    root = script_dir() / RESULTS_DIRNAME / f"expt_{RUN_TIMESTAMP.strftime('%Y%m%d_%H%M%S')}"
    root.mkdir(parents=True, exist_ok=False)
    for sub in ("baseline", "best", "failed", "passed", "plots", "overall", "source_snapshot"):
        (root / sub).mkdir()
    try:
        shutil.copy2(Path(__file__), root / "source_snapshot" / Path(__file__).name)
    except NameError:
        pass
    (root / "source_snapshot" / "requirements.txt").write_text(
        "networkx\nnumpy\nscipy\nplotly\n", encoding="utf-8")
    return root


def global_settings() -> Dict[str, Any]:
    return {
        "TARGET_MAX_INFECTED_FRACTION": TARGET_MAX_INFECTED_FRACTION,
        "SUCCESS_PROBABILITY": SUCCESS_PROBABILITY,
        "REPLICATES": REPLICATES,
        "CONFIRM_ENABLED": CONFIRM_ENABLED,
        "CONFIRM_REPLICATES": CONFIRM_REPLICATES,
        "CONFIRM_SEED_OFFSET": CONFIRM_SEED_OFFSET,
        "CLEANING_EFFICIENCY": CLEANING_EFFICIENCY,
        "FREQUENCIES": FREQUENCIES,
        "START_FREQUENCY": START_FREQUENCY,
        "MAX_OFFSET_HOURS": MAX_OFFSET_HOURS,
        "SEED": SEED,
        "SAVE_R_NUMBERS_CSV": SAVE_R_NUMBERS_CSV,
    }


def save_configuration(path: Path, config: SimulationConfig) -> None:
    lines = ["=" * 50, "SIMULATION CONFIGURATION", f"Version: {VERSION}",
             f"Generated: {RUN_TIMESTAMP.strftime('%d-%m-%Y %H:%M:%S')}", "=" * 50, "", "[model]"]
    lines += [f"{f.name}: {getattr(config, f.name)}" for f in fields(config)]
    lines += ["", "[experiment]"] + [f"{k}: {v}" for k, v in global_settings().items()]
    lines += ["", "[constants]", f"MATERIAL_DECAY: {MATERIAL_DECAY}", f"BASE_SHEDDING: {BASE_SHEDDING}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_seed(path: Path, base_seed: int, mode: str) -> None:
    lines = [f"{VERSION} seed record", f"timestamp: {RUN_TIMESTAMP.strftime('%d-%m-%Y %H:%M:%S')}", f"seed_mode: {mode}", f"configured_seed (SEED): {SEED}",
             f"resolved_base_seed: {base_seed}", "", "Search runs (the same seeds in every schedule):"]
    lines += [f"run_{i:02d}: {base_seed + i}" for i in range(REPLICATES)]
    if CONFIRM_ENABLED:
        lines += ["", f"Confirmation runs: seed = {base_seed} + {CONFIRM_SEED_OFFSET} + XX, "
                      f"XX = 0..{CONFIRM_REPLICATES - 1}"]
    lines += ["", "Set SEED = <resolved_base_seed> to reproduce this batch exactly."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# =========================================================
# REPORT (Greek)
# =========================================================

def _pct(x: Optional[float]) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def _num(x: Optional[float], digits: int = 2) -> str:
    return "-" if x is None else f"{x:.{digits}f}"


def write_report(
    path: Path,
    config: SimulationConfig,
    base_seed: int,
    seed_mode: str,
    results: Sequence[ScheduleResult],
    baseline: ScheduleResult,
    best: Optional[ScheduleResult],
    outcome: str,
    search_notes: List[str],
    confirmation: Optional[Dict[str, Any]],
    checks: List[str],
    elapsed: float,
) -> None:
    H = config.horizon_days
    L: List[str] = [
        f"{VERSION} — αναφορά αποτελεσμάτων",
        f"Δημιουργήθηκε: {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}   (διάρκεια {elapsed / 60:.1f} λεπτά)",
        "",
        "ΡΥΘΜΙΣΕΙΣ",
        f"- {config.n_subjects} subjects, {config.n_objects} objects, horizon {H} ημέρες "
        f"({config.total_steps} ωριαία βήματα).",
        f"- p_direct {config.p_direct}/ημέρα, άγγιγμα {config.p_touch}/ημέρα, μετάδοση {config.p_transmit} ανά "
        f"άγγιγμα, ακμές s-s {config.p_subject_subject_edge}, s-o {config.p_subject_object_edge}.",
        f"- Στόχος: το πολύ {TARGET_MAX_INFECTED_FRACTION:.0%} μολυσμένα subjects την ημέρα {H} σε "
        f"τουλάχιστον {SUCCESS_PROBABILITY:.0%} των {REPLICATES} runs "
        f"({int(math.ceil(SUCCESS_PROBABILITY * REPLICATES - EPS))}/{REPLICATES}). Μολυσμένοι = όσοι "
        f"μολύνθηκαν ποτέ (και οι αφαιρεμένοι) / αρχικός πληθυσμός {config.n_subjects}.",
        f"- Αφαίρεση (v16): με τη μόλυνση ξεκινά αντίστροφη μέτρηση {config.removal_min_days}-"
        f"{config.removal_max_days} ακέραιες ημέρες (ομοιόμορφα)· στη λήξη το subject αφαιρείται από τον "
        "γράφο. Ο ασθενής μηδέν μετρά από την ημέρα 0. Τα objects που μόλυνε μένουν μολυσμένα.",
        f"- Αποδοτικότητα καθαρισμού {CLEANING_EFFICIENCY}. Συχνότητες (ανά ημέρα): "
        f"{', '.join(f'{f:g}' for f in FREQUENCIES)}; έναρξη από {START_FREQUENCY:g}.",
        f"- Seed: {base_seed} ({seed_mode}). Για ακριβή αναπαραγωγή: SEED = {base_seed}.",
        "",
        "ΑΝΑΖΗΤΗΣΗ",
    ]
    L += [f"- {note}" for note in search_notes]
    L += ["", f"{'#':>2}  {'πρόγραμμα':<44} {'καθαρ.':>6} {'runs OK':>8} {'μέσο %':>7} {'min-max %':>12}  status"]
    for r in results:
        L.append(
            f"{r.order:>2}  {r.label:<44} {r.stats['mean_n_cleanings']:>6.0f} "
            f"{r.stats['pass_count']:>3}/{r.stats['replicates']:<4} "
            f"{100 * r.stats['mean_final_infected_fraction']:>7.1f} "
            f"{100 * r.stats['min_final_infected_fraction']:>5.0f}-{100 * r.stats['max_final_infected_fraction']:<5.0f}"
            f"  {r.status}")
    L += ["", "ΑΠΟΤΕΛΕΣΜΑ"]
    if outcome == "NO_CLEANING_NEEDED":
        L.append("- Ο στόχος επιτυγχάνεται χωρίς καθαρισμό: δεν χρειάζεται πρόγραμμα καθαρισμού.")
    elif outcome == "INFEASIBLE":
        L.append("- ΑΝΕΦΙΚΤΟ: ακόμα και ο καθαρισμός κάθε ώρα (24/ημέρα) δεν πετυχαίνει τον στόχο.")
    if best is not None and best is not baseline:
        L.append(f"- Best: {best.label} — {best.stats['mean_n_cleanings']:.0f} καθαρισμοί στο horizon, "
                 f"{best.stats['pass_count']}/{best.stats['replicates']} runs εντός στόχου, μέσο τελικό "
                 f"{_pct(best.stats['mean_final_infected_fraction'])}.")
        L.append(f"- Ώρες καθαρισμού: κάθε {best.interval} ώρες, στο τέλος των ωρών "
                 f"{best.interval - best.offset}, {2 * best.interval - best.offset}, ... "
                 f"(αρχείο best/cleaning_schedule.csv).")
    if confirmation:
        L += ["", "ΕΠΙΒΕΒΑΙΩΣΗ ΣΕ ΝΕΑ SEEDS",
              f"- {confirmation['replicates']} νέα runs: {confirmation['pass_count']} εντός στόχου "
              f"({_pct(confirmation['pass_rate'])}), μέσο τελικό {_pct(confirmation['mean_final_infected_fraction'])}.",
              f"- Επιβεβαιώθηκε: {'ΝΑΙ' if confirmation['confirmed'] else 'ΟΧΙ'} "
              f"(απαιτείται >= {SUCCESS_PROBABILITY:.0%})."]
        if not confirmation["confirmed"]:
            L.append("  Με μόνο 10 runs η αναζήτηση έχει αβεβαιότητα. Εξετάστε περισσότερα REPLICATES "
                     "ή την αμέσως πυκνότερη συχνότητα.")

    L += ["", "ΑΦΑΙΡΕΣΕΙΣ SUBJECTS (v16, μέσοι όροι των runs)",
          f"- Κάθε μολυσμένος αφαιρείται {config.removal_min_days}-{config.removal_max_days} ημέρες μετά τη "
          f"μόλυνση· γίνεται μολυσματικός μόλις από ~{days_to_infectious(config):.1f} ημέρες (t0 = "
          f"{config.incubation_mean_days:g}, μέσο k), άρα μένει μολυσματικός λίγες μόνο ημέρες και κάποιοι "
          "αφαιρούνται χωρίς να γίνουν ποτέ μολυσματικοί."]
    for r in overall_schedules(results, baseline):
        st = r.stats
        L.append(f"- {r.label}: αφαιρέθηκαν {st['mean_removed_subjects']:.1f} (εκ των οποίων ποτέ μολυσματικοί "
                 f"{st['mean_removed_never_infectious']:.1f}), ζωντανοί στο τέλος {st['mean_final_alive_subjects']:.1f}, "
                 f"κορυφή ενεργών μολυσμένων {st['mean_peak_active_infected_subjects']:.1f} την ημέρα "
                 f"{st['mean_peak_active_infected_day']:.1f} (μέσος όρος της κορυφής κάθε run· η κορυφή της "
                 "μέσης καμπύλης είναι στο overall/final_summary.csv).")

    L += ["", "ΣΙΓΜΟΕΙΔΗΣ ΚΑΜΠΥΛΗ (μέση καμπύλη % μολυσμένων)",
          "Η καμπύλη 'μολύνθηκαν ποτέ' (και οι αφαιρεμένοι) είναι αύξουσα, άρα ακολουθεί λογιστική καμπύλη "
          "K / (1 + e^(-r (t - t_mid))). Με την αφαίρεση η επιδημία μπορεί να σβήσει πριν μολυνθούν όλοι, "
          "οπότε το K μπορεί να είναι μικρότερο του 1.",
          "K = πλατό, r = ρυθμός εξάπλωσης ανά ημέρα, t_mid = ημέρα καμπής (ταχύτερη εξάπλωση, "
          "μολυσμένοι = K/2).",
          f"Όταν K ~ 1, ο στόχος '<= 50% την ημέρα {H}' ισοδυναμεί με 't_mid >= {H}': "
          "ο καθαρισμός πετυχαίνει όταν σπρώχνει την καμπή πέρα από το horizon.",
          "Επιφύλαξη: ένα νέο subject γίνεται μολυσματικό μετά από ~14-21 ημέρες, οπότε η καμπύλη έχει "
          "'σκαλοπάτια' γενεών και το fit είναι προσεγγιστικό (δείτε R^2)."]
    show = [baseline] + ([best] if best is not None and best is not baseline else [])
    for r in show:
        f = r.fits[0] if r.fits else {}
        L.append(f"- {r.label}: K {_pct(f.get('K'))}, r {_num(f.get('r_per_day'), 3)}/ημέρα, "
                 f"t_mid {_num(f.get('t_mid_day'), 1)} ημέρες, διπλασιασμός "
                 f"{_num(f.get('doubling_time_days'), 1)} ημέρες, R^2 {_num(f.get('r2'), 3)} ({f.get('status', '-')}).")

    ngm = ngm_elements(config)
    L += ["", "ΑΡΙΘΜΟΙ ΑΝΑΠΑΡΑΓΩΓΗΣ (τύποι v12, χωρίς διορθώσεις)",
          f"- R0 (NGM) = {ngm['R0']}  (K_II {ngm['K_II']:.4f}, K_IC {ngm['K_IC']:.4f}, K_CI {ngm['K_CI']:.4f}; "
          f"p_object = άγγιγμα x μετάδοση = {ngm['p_object']:.3f}/ημέρα).",
          "- Rt = R0 x S/N και Rs_7d (7ήμερο, μόνο subject->subject) ανά ημέρα και run: r_numbers.csv.",
          "- Παραμένουν οι απλοποιήσεις του v12 (V = 1, χωρίς διάρκεια μολυσματικότητας, διάρκεια object "
          "1/λ, Rs χωρίς object->subject), με απόφαση."]
    sched_r = list(results) if any(r is baseline for r in results) else [baseline] + list(results)
    L += ["", "ΔΙΟΡΘΩΜΕΝΟΙ ΑΡΙΘΜΟΙ ΑΝΑΠΑΡΑΓΩΓΗΣ (Delta, από τις πραγματικές αλυσίδες μόλυνσης)",
          "- Κάθε μόλυνση αποδίδεται σε αυτόν που την προκάλεσε· μέσω object αποδίδεται στο subject που είχε "
          "μολύνει το object. Δεν αλλάζει τίποτα στην προσομοίωση.",
          f"- R0 εμπειρικό = μέσες δευτερογενείς μολύνσεις των πρώτων {EARLY_CASES_FRACTION:.0%} κρουσμάτων "
          "μετά τον ασθενή μηδέν, μέχρι το τέλος του ορίζοντα. Ο ασθενής μηδέν δίνεται χωριστά (ξεκινά ήδη "
          "μολυσμένος 21 ημέρες, με όλα τα objects γύρω του καθαρά, και κυριαρχεί).",
          "- R_case 7d = δευτερογενείς μολύνσεις ανά subject που μολύνθηκε τις τελευταίες 7 ημέρες. Οι "
          f"κοόρτες έως την ημέρα {cohort_complete_until(config):g} είναι πλήρεις (όλοι έχουν αφαιρεθεί πριν "
          "το τέλος)· μετά κόβονται από τον ορίζοντα.",
          "- Rs_7d fixed = όλες οι νέες μολύνσεις (και μέσω objects) / μέσοι ΕΝΕΡΓΟΙ μολυσμένοι (χωρίς τους "
          "αφαιρεμένους), σωστό 7ήμερο.",
          "- Γιατί το R0 του v12 δεν είναι R0: πολλαπλασιάζει ρυθμούς ανά ημέρα χωρίς διάρκεια "
          "μολυσματικότητας. Στο v16 η διάρκεια είναι πεπερασμένη (αφαίρεση 18-22 ημέρες μετά τη μόλυνση, "
          f"μολυσματικός μόλις από ~{days_to_infectious(config):.1f} ημέρες), αλλά ο τύπος του v12 δεν τη βλέπει.",
          "- Ανά πρόγραμμα (μέσοι όροι των runs): r_comparison.csv, ανά ημέρα: r_numbers_fixed.csv, "
          "ανά run: r_fixed_summary.csv, γράφημα: r_numbers.html."]
    for r in sched_r:
        c = r_comparison_row(r, config)
        L.append(f"- {r.label}: R0 v12 {c['R0_v12']} | R0 εμπειρικό {_num(c['R0_empirical_mean'], 2)} "
                 f"(min {_num(c['R0_empirical_min'], 2)}, max {_num(c['R0_empirical_max'], 2)}), "
                 f"ασθενής μηδέν {c['patient_zero_secondary_mean']:.1f} | μέσω objects "
                 f"{100 * c['share_via_object']:.1f}% | Rs_7d v12 {c['Rs_7d_v12_mean']:.3f} vs fixed "
                 f"{c['Rs_7d_fixed_mean']:.3f}")
    L += ["", "ΕΛΕΓΧΟΙ"] + [f"- {c}" for c in checks]
    L += ["", "ΦΑΚΕΛΟΙ",
          "- baseline/   χωρίς καθαρισμό: CSV + διαδραστικά plots (HTML)",
          "- best/       το επιλεγμένο πρόγραμμα: CSV + plots + transmission log + node info + confirmation",
          "- failed/     κάθε πρόγραμμα που απέτυχε: CSV + plots",
          "- passed/     προγράμματα που πέρασαν αλλά δεν είναι best: μόνο CSV",
          "- plots/      search_path.html (διαδρομή αναζήτησης, διαδραστικό), model_curves.html (καμπύλες μοντέλου, διαδραστικό)",
          "- overall/    μέσο % μολυσμένων των runs για ΟΛΑ τα προγράμματα: infected_average.csv (ανά ώρα), "
          "final_summary.csv (ανά πρόγραμμα), infected_average.html (κοινό γράφημα: μολύνθηκαν ποτέ / ενεργοί / "
          "αφαιρεμένοι)",
          "- search_summary.csv, configuration.txt, seed.txt, source_snapshot/, plotly.min.js",
          "",
          "Όλα τα .html (avg_viral_load_per_step, spread_sigmoid, r_numbers, overall, plots/): διαδραστικά, ένα plot "
          "ανά tab, 16:9, dark mode εξ ορισμού. "
          "Zoom με ρόδα ή τετράγωνο, διπλό κλικ = autoscale. Πάνω δεξιά πτυσσόμενο legend (κλικ = εμφάνιση/"
          "απόκρυψη καμπύλης), κάτω δεξιά πτυσσόμενος navigator (όλο το plot με ορθογώνιο για ό,τι φαίνεται· "
          "κλικ/σύρσιμο μετακινεί την προβολή), κουμπί light/dark. Το κουμπί κάμερας κάνει export σε PNG 1920x1080 "
          "ακριβώς το κομμάτι που φαίνεται. Κάθε καθαρισμός φαίνεται ως κατακόρυφη πτώση. Το αρχείο χρειάζεται "
          "το plotly.min.js του φακέλου αποτελεσμάτων (μετακινήστε ολόκληρο τον φάκελο run_*).",
          "",
          "CSV ανά φάκελο: step_aggregate.csv (mean/sd ανά ώρα), run_summary.csv (ανά run), "
          "sigmoid_fit.csv, cleaning_schedule.csv, r_numbers.csv (R0/Rt/Rs_7d ανά ημέρα και run)."]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# =========================================================
# MAIN: BASELINE -> FREQUENCY SEARCH -> OFFSET -> CONFIRMATION -> OUTPUTS
# =========================================================

def summary_row(r: ScheduleResult) -> Dict[str, Any]:
    fit = r.fits[0] if r.fits else {}
    return {
        "order": r.order, "schedule": r.key, "label": r.label, "status": r.status,
        "cleanings_per_day": r.freq if r.freq is not None else 0,
        "interval_hours": r.interval, "offset_hours": -r.offset if r.offset else 0,
        "n_cleanings": r.stats["mean_n_cleanings"], **{k: v for k, v in r.stats.items() if k != "mean_n_cleanings"},
        "sigmoid_K": fit.get("K"), "sigmoid_r_per_day": fit.get("r_per_day"),
        "sigmoid_t_mid_day": fit.get("t_mid_day"), "sigmoid_r2": fit.get("r2"), "sigmoid_status": fit.get("status"),
    }


def run_v16_1() -> Path:
    t_start = time.time()
    config = SimulationConfig()
    validate_config(config)
    validate_globals(config)

    base_seed, seed_mode = resolve_base_seed(SEED)
    seeds = [base_seed + i for i in range(REPLICATES)]
    run_root = prepare_run_root()
    save_configuration(run_root / "configuration.txt", config)
    save_seed(run_root / "seed.txt", base_seed, seed_mode)
    print(f"[{VERSION}] output: {run_root}")
    print(f"  base seed {base_seed} ({seed_mode}); {REPLICATES} runs per schedule; "
          f"horizon {config.horizon_days} days = {config.total_steps} hourly steps")

    worlds = [build_world(config, s) for s in seeds]
    results: List[ScheduleResult] = []

    def evaluate(freq: Optional[float], offset: int = 0) -> ScheduleResult:
        t0 = time.time()
        res = evaluate_schedule(config, worlds, freq, offset, order=len(results) + 1)
        results.append(res)
        print(f"  [{res.order:>2}] {res.label:<44} runs passing {res.stats['pass_count']:>2}/{REPLICATES} "
              f"| mean final {100 * res.stats['mean_final_infected_fraction']:5.1f}% "
              f"-> {'PASS' if res.passed else 'FAIL'}  ({time.time() - t0:.1f}s)")
        return res

    # ---------------- 1. baseline ----------------
    search_notes: List[str] = []
    baseline = evaluate(None)
    best: Optional[ScheduleResult] = None

    if baseline.passed:
        outcome = "NO_CLEANING_NEEDED"
        best = baseline
        search_notes.append("Το baseline (χωρίς καθαρισμό) πετυχαίνει ήδη τον στόχο. Δεν έγινε αναζήτηση.")
    else:
        search_notes.append("Το baseline αποτυγχάνει: ξεκινά η αναζήτηση συχνότητας.")
        # ---------------- 2. frequency search ----------------
        freqs = sorted(FREQUENCIES)
        i0 = freqs.index(START_FREQUENCY)
        first = evaluate(freqs[i0])
        if first.passed:
            best = first
            search_notes.append(f"Η αρχική συχνότητα {START_FREQUENCY:g}/ημέρα πέτυχε: δοκιμή αραιότερων, "
                                "best = η τελευταία που πετυχαίνει.")
            for f in reversed(freqs[:i0]):
                r = evaluate(f)
                if not r.passed:
                    break
                best = r
        else:
            search_notes.append(f"Η αρχική συχνότητα {START_FREQUENCY:g}/ημέρα απέτυχε: δοκιμή πυκνότερων, "
                                "best = η πρώτη που πετυχαίνει.")
            for f in freqs[i0 + 1:]:
                r = evaluate(f)
                if r.passed:
                    best = r
                    break
        if best is None:
            outcome = "INFEASIBLE"
            search_notes.append("Καμία συχνότητα δεν πέτυχε τον στόχο.")
        else:
            outcome = "OPTIMAL"
            search_notes.append(f"Best συχνότητα: {best.freq:g}/ημέρα (κάθε {best.interval} ώρες).")
            # ---------------- 3. offset ----------------
            offsets = candidate_offsets(best.interval, MAX_OFFSET_HOURS)
            if not offsets:
                search_notes.append(f"Διάστημα {best.interval} ώρας: κανένα offset δεν διαφέρει από το 0, "
                                    "παραλείπεται.")
            else:
                search_notes.append(f"Offset (ώρες νωρίτερα) για διάστημα {best.interval} ώρες: "
                                    f"{', '.join(f'-{o}' for o in offsets)} (τα υπόλοιπα μέχρι "
                                    f"-{MAX_OFFSET_HOURS} συμπίπτουν με αυτά ή με το 0).")
                candidates = [best] + [evaluate(best.freq, o) for o in offsets]
                best = min(candidates, key=lambda r: (-r.stats["pass_rate"],
                                                      r.stats["mean_final_infected_fraction"], r.offset))
                search_notes.append(f"Best offset: {('-' + str(best.offset) + ' ώρες') if best.offset else '0'} "
                                    "(κριτήρια: pass rate, μετά μέσο τελικό %, μετά μικρότερο offset).")

    # ---------------- statuses ----------------
    for r in results:
        if r is baseline:
            r.status = "baseline"
        elif r is best:
            r.status = "best"
        else:
            r.status = "passed" if r.passed else "failed"

    # ---------------- 4. checks ----------------
    checks: List[str] = []
    freq_results = sorted([r for r in results if r.freq is not None and r.offset == 0], key=lambda r: r.freq)
    chain = [baseline] + freq_results
    violations = 0
    for i in range(REPLICATES):
        finals = [r.runs[i].summary["final_infected_subjects"] for r in chain]
        violations += sum(1 for a, b in zip(finals, finals[1:]) if b > a)
    checks.append(
        f"Μονοτονία (ίδιο run, κοινοί τυχαίοι αριθμοί): πυκνότερος καθαρισμός -> όχι περισσότεροι μολυσμένοι. "
        f"Παραβιάσεις: {violations} σε {REPLICATES * (len(chain) - 1)} συγκρίσεις."
        + ("" if violations == 0 else " (Πιθανό σε σπάνιες περιπτώσεις: η αλλαγή φορτίου αλλάζει ποια "
                                      "subjects μολύνονται και πότε.)"))

    # ---------------- 5. best with full details + confirmation ----------------
    confirmation: Optional[Dict[str, Any]] = None
    if best is not None:
        detailed = [simulate_run(config, w, best.mask, CLEANING_EFFICIENCY if best.freq is not None else 0.0,
                                 record_details=True) for w in worlds]
        same = all({k: v for k, v in d.summary.items()} == {k: v for k, v in r.summary.items() if k != "passed"}
                   for d, r in zip(detailed, best.runs))
        checks.append(f"Επανάληψη του best με πλήρη καταγραφή έδωσε ίδια αποτελέσματα: {'ΝΑΙ' if same else 'ΟΧΙ'}.")
        for d, r in zip(detailed, best.runs):
            r.transmission_log = d.transmission_log
            r.node_rows = d.node_rows

        if CONFIRM_ENABLED:
            print(f"  confirmation of the best schedule on {CONFIRM_REPLICATES} new seeds ...")
            t0 = time.time()
            efficiency = CLEANING_EFFICIENCY if best.freq is not None else 0.0
            confirm_runs = []
            for i in range(CONFIRM_REPLICATES):
                w = build_world(config, base_seed + CONFIRM_SEED_OFFSET + i)
                out = simulate_run(config, w, best.mask, efficiency)
                out.summary["passed"] = int(run_passes(out.summary["final_infected_fraction"]))
                confirm_runs.append(out)
            confirmation = {**schedule_stats(confirm_runs), "runs": confirm_runs}
            confirmation["confirmed"] = schedule_passes(confirmation)
            print(f"  confirmation: {confirmation['pass_count']}/{CONFIRM_REPLICATES} runs passing "
                  f"-> {'CONFIRMED' if confirmation['confirmed'] else 'NOT CONFIRMED'} ({time.time() - t0:.1f}s)")

    # ---------------- 6. outputs ----------------
    print("  writing outputs ...")
    for r in results:
        compute_fits(r, config)

    write_csv(run_root / "search_summary.csv", [summary_row(r) for r in results])
    plotly_js = write_plotly_js(run_root)
    plot_search_path_html(run_root / "plots" / "search_path.html", results, config, plotly_js)
    plot_model_curves_html(run_root / "plots" / "model_curves.html", config, plotly_js)
    r_sched = list(results) if any(r is baseline for r in results) else [baseline] + list(results)
    write_csv(run_root / "r_comparison.csv", [r_comparison_row(r, config) for r in r_sched], R_COMPARISON_FIELDS)
    write_overall(run_root / "overall", overall_schedules(results, baseline), config, plotly_js)


    def write_full(res: ScheduleResult, folder: Path) -> None:
        write_schedule_csvs(res, folder, config)
        plot_avg_viral_load_html(folder / "avg_viral_load_per_step.html", res, baseline, config, plotly_js)
        plot_spread_sigmoid_html(folder / "spread_sigmoid.html", res, baseline, config, plotly_js)
        plot_r_numbers_html(folder / "r_numbers.html", res, config, plotly_js)

    write_full(baseline, run_root / "baseline")
    for r in results:
        if r.status == "failed":
            write_full(r, run_root / "failed" / r.key)
        elif r.status == "passed":
            write_schedule_csvs(r, run_root / "passed" / r.key, config)

    best_dir = run_root / "best"
    if best is None:
        (best_dir / "README.txt").write_text(
            "INFEASIBLE: no cleaning frequency reached the target. See failed/ and report.txt.\n",
            encoding="utf-8")
    else:
        write_full(best, best_dir)
        (best_dir / "README.txt").write_text(
            f"Best schedule: {best.label}\nStatus: {outcome}\n", encoding="utf-8")
        if SAVE_TRANSMISSION_LOG_CSV:
            write_csv(best_dir / "transmission_log.csv",
                      [{"run_id": i, **row} for i, r in enumerate(best.runs) for row in (r.transmission_log or [])],
                      ["run_id", "step", "day", "source_id", "source_type", "source_detail", "source_viral_load",
                       "target_id", "target_type", "target_detail", "transmission_type"])
        if SAVE_NODE_INFO_CSV:
            write_csv(best_dir / "node_info.csv",
                      [{"run_id": i, **row} for i, r in enumerate(best.runs) for row in (r.node_rows or [])],
                      ["run_id", "node_id", "type", "role", "material", "status", "infected_at_day",
                       "viral_load", "t0", "k", "vmax", "removal_countdown_days", "removal_due_day",
                       "removed_at_day", "ever_infectious"])
        if confirmation:
            write_csv(best_dir / "confirmation.csv",
                      [{"run_id": i, **r.summary} for i, r in enumerate(confirmation["runs"])], RUN_SUMMARY_FIELDS)

    elapsed = time.time() - t_start
    write_report(run_root / "report.txt", config, base_seed, seed_mode, results, baseline, best, outcome,
                 search_notes, confirmation, checks, elapsed)
    print(f"[{VERSION}] {outcome}" + (f": {best.label}" if best is not None and best is not baseline else ""))
    print(f"[{VERSION}] done in {elapsed / 60:.1f} min -> {run_root}")
    return run_root


def main() -> None:
    run_v16_1()


if __name__ == "__main__":
    main()

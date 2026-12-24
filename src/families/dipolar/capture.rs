//! Captured replica validation.

use std::time::Instant;

use super::admission::Problem;
use super::coefficients::{check_integer_range, read_seed};
use super::error::{DipolarError, MoveFault, Violations};
use super::limits::{
    Schedule, KERNEL_THREADS, MAX_INCIDENT_LINKS, MAX_LINKS, MAX_PROPOSALS, MAX_REPLICAS,
    MAX_VERTICES,
};
use super::wire::DIPOLAR_POLICY;

/// A failed host check, identifying the replica and optional proposal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValidationError {
    /// Zero-based independent replica.
    pub replica: usize,
    /// Zero-based proposal, or the final or terminal state when absent.
    pub proposal: Option<usize>,
    /// Direct check or exact score failure.
    pub error: DipolarError,
}

/// A raw proposed state, retained whether accepted or rejected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Proposal {
    /// Canonical link ids, in directed walk order. Empty means no move.
    pub links: Vec<u32>,
    /// Proposed spins, in original node order.
    pub spins: Vec<i8>,
    /// Device score without the offset, in milli.
    pub device_energy: i64,
    /// Host rescore without the offset, in milli.
    pub host_energy: Result<i64, DipolarError>,
    /// Whether this proposal became the current state.
    pub accepted: bool,
    /// The direct move or score failure, retained for every proposal.
    pub error: Option<DipolarError>,
}

/// All retained data for one independent replica. An error prevents sampling.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Replica {
    /// Zero-based replica index.
    pub replica: usize,
    /// Derived seed, independent of the instance nonce.
    pub seed: u64,
    /// Supplied start before repair.
    pub supplied: Vec<i8>,
    /// Start after repair, or the unchanged state when repair fails.
    pub start: Vec<i8>,
    /// Best state visited, in original node order.
    pub spins: Vec<i8>,
    /// Host score of the best state, in milli without the offset.
    pub energy: Result<i64, DipolarError>,
    /// Device score of the best state, or the host score for an unsearched read.
    pub device_energy: i64,
    /// Current state after the last proposal.
    pub terminal: Vec<i8>,
    /// Host score of the terminal state.
    pub terminal_energy: Result<i64, DipolarError>,
    /// Device terminal score, or the host score for an unsearched read.
    pub terminal_device_energy: i64,
    /// Physical energy from the oracle table.
    pub physical_energy: Result<i64, DipolarError>,
    /// Whether the returned state satisfies the constraints.
    pub feasible: bool,
    /// Whether the improvement exceeds the rounding bound of CPU-13:668-674.
    pub resolved: bool,
    /// Every raw proposal, in proposal order.
    pub trace: Vec<Proposal>,
    /// A typed validation failure. Such a replica is never a valid sample.
    pub error: Option<ValidationError>,
}

/// Capture of every replica, including failed validations and host costs.
#[derive(Debug)]
pub struct Run {
    /// Job seed used to derive the independent replica seeds.
    pub seed: u64,
    /// Every replica in start order.
    pub reads: Vec<Replica>,
    /// Host setup time, including repair, compilation, and transfers.
    pub setup_seconds: f64,
    /// Device execution and download time, including synchronization.
    pub device_seconds: f64,
    /// Time spent replaying moves and rescoring all returned states.
    pub validation_seconds: f64,
}

impl Run {
    pub(super) fn log(&self) {
        let errors = self.reads.iter().filter(|r| r.error.is_some()).count();
        let infeasible = self.reads.iter().filter(|r| !r.feasible).count();
        let best_energy = self
            .reads
            .iter()
            .filter_map(|r| r.energy.as_ref().ok())
            .min();
        tracing::info!(
            policy = DIPOLAR_POLICY,
            seed = self.seed,
            setup_seconds = self.setup_seconds,
            device_seconds = self.device_seconds,
            validation_seconds = self.validation_seconds,
            replicas = self.reads.len(),
            errors,
            infeasible,
            best_energy,
            "dipolar batch capture"
        );
        tracing::debug!(seed=self.seed, reads=?self.reads, "dipolar proposal trace");
    }
}

fn unrepaired(
    p: &Problem,
    spins: &[i8],
    replica: usize,
    seed: u64,
) -> Result<Replica, DipolarError> {
    let energy = p.energy(spins)?;
    Ok(Replica {
        replica,
        seed: read_seed(seed, replica as u64),
        supplied: spins.to_vec(),
        start: spins.to_vec(),
        spins: spins.to_vec(),
        energy: Ok(energy),
        device_energy: energy,
        terminal: spins.to_vec(),
        terminal_energy: Ok(energy),
        terminal_device_energy: energy,
        physical_energy: p.physical_energy(spins),
        feasible: false,
        resolved: false,
        trace: Vec::new(),
        error: None,
    })
}

pub(super) fn validate_capture(
    p: &Problem,
    starts: &[Vec<i8>],
    begin: &[Vec<i8>],
    schedule: &Schedule,
    seed: u64,
    capture: &DeviceCapture,
) -> Result<(Vec<Replica>, f64), DipolarError> {
    let validation = Instant::now();
    let n = p.nodes();
    let replicas = starts.len();
    let steps = schedule.proposals;
    let mut reads = Vec::with_capacity(replicas);
    for r in 0..replicas {
        if !p.violations(&begin[r])?.feasible() {
            reads.push(unrepaired(p, &starts[r], r, seed)?);
            continue;
        }
        let mut current = begin[r].clone();
        let mut best = (p.energy(&current)?, current.clone());
        let mut trace = Vec::with_capacity(steps);
        let mut error = None;
        for t in 0..steps {
            let slot = r * steps + t;
            let len = usize::try_from(capture.lengths[slot]).unwrap_or(usize::MAX);
            let links: Vec<u32> = capture.moves
                [slot * MAX_LINKS..slot * MAX_LINKS + len.min(MAX_LINKS)]
                .iter()
                .map(|&e| u32::try_from(e).unwrap_or(u32::MAX))
                .collect();
            let spins = capture.raw[slot * n..(slot + 1) * n].to_vec();
            let host_energy = p.energy(&spins);
            let check = check_proposal(
                p,
                &ProposalEvidence {
                    current: &current,
                    links: &links,
                    spins: &spins,
                    len,
                    max_move: schedule.max_move,
                    accepted: capture.accepted[slot],
                    score: capture.raw_scores[slot],
                },
            );
            let proposal_error = check.as_ref().err().cloned();
            if let Err(fault) = check {
                error.get_or_insert(ValidationError {
                    replica: r,
                    proposal: Some(t),
                    error: fault,
                });
            }
            if capture.accepted[slot] != 0 {
                current.clone_from(&spins);
                if let Ok(energy) = host_energy {
                    if energy < best.0 {
                        best = (energy, spins.clone());
                    }
                }
            }
            trace.push(Proposal {
                links,
                spins,
                device_energy: capture.raw_scores[slot],
                host_energy,
                accepted: capture.accepted[slot] != 0,
                error: proposal_error,
            });
        }
        let spins = capture.finals[r * n..(r + 1) * n].to_vec();
        let terminal = capture.terminal[r * n..(r + 1) * n].to_vec();
        let energy = p.energy(&spins);
        let terminal_energy = p.energy(&terminal);
        let check = p
            .checked_final(&spins, capture.scores[r])
            .and_then(|()| p.checked_final(&terminal, capture.terminal_scores[r]))
            .and_then(|()| check_replay(&terminal, &current, &spins, &best));
        if let Err(fault) = check {
            error.get_or_insert(ValidationError {
                replica: r,
                proposal: None,
                error: fault,
            });
        }
        reads.push(Replica {
            replica: r,
            seed: read_seed(seed, r as u64),
            supplied: starts[r].clone(),
            start: begin[r].clone(),
            physical_energy: p.physical_energy(&spins),
            feasible: p.violations(&spins).is_ok_and(Violations::feasible),
            resolved: energy.as_ref().is_ok_and(|&e| {
                (p.energy(&begin[r]).expect("admitted start") - e).unsigned_abs()
                    > p.rounding_bound_milli()
            }),
            spins,
            energy,
            device_energy: capture.scores[r],
            terminal,
            terminal_energy,
            terminal_device_energy: capture.terminal_scores[r],
            trace,
            error,
        });
    }
    Ok((reads, validation.elapsed().as_secs_f64()))
}
pub(super) fn check_replay(
    terminal: &[i8],
    current: &[i8],
    spins: &[i8],
    best: &(i64, Vec<i8>),
) -> Result<(), DipolarError> {
    if terminal == current && spins == best.1 {
        return Ok(());
    }
    Err(DipolarError::Device(
        "device final states differ from replay".into(),
    ))
}

/// Borrowed device evidence for one proposal, checked in field order.
pub(super) struct ProposalEvidence<'a> {
    pub(super) current: &'a [i8],
    pub(super) links: &'a [u32],
    pub(super) spins: &'a [i8],
    pub(super) len: usize,
    pub(super) max_move: usize,
    pub(super) accepted: i32,
    pub(super) score: i64,
}

// Keep malformed output in the capture and prevent unchecked link indexing.
pub(super) fn check_proposal(p: &Problem, seen: &ProposalEvidence<'_>) -> Result<(), DipolarError> {
    if seen.len > seen.max_move || seen.len > p.nodes() {
        return Err(DipolarError::Move(MoveFault::TooLong));
    }
    if !(0..=1).contains(&seen.accepted) {
        return Err(DipolarError::Device("invalid device decision".into()));
    }
    if !seen.links.is_empty() {
        p.check_move(seen.current, seen.links)?;
    }
    let mut expected = seen.current.to_vec();
    for &e in seen.links {
        expected[p.node(e)] = -expected[p.node(e)];
    }
    if expected != seen.spins || (seen.links.is_empty() && seen.accepted != 0) {
        return Err(DipolarError::Device(
            "device proposal differs from its move".into(),
        ));
    }
    p.checked_final(seen.spins, seen.score)
}

#[derive(Default)]
pub(super) struct DeviceCapture {
    pub(super) finals: Vec<i8>,
    pub(super) scores: Vec<i64>,
    pub(super) terminal: Vec<i8>,
    pub(super) terminal_scores: Vec<i64>,
    pub(super) raw: Vec<i8>,
    pub(super) raw_scores: Vec<i64>,
    pub(super) moves: Vec<i32>,
    pub(super) lengths: Vec<i32>,
    pub(super) accepted: Vec<i32>,
}

const MAX_CAPTURE_BYTES: usize = 256 * 1024 * 1024;

fn capture_bytes(n: usize, replicas: usize, proposals: usize) -> usize {
    let per_slot = n
        .saturating_mul(2)
        .saturating_add(208)
        .saturating_add(std::mem::size_of::<Proposal>());
    replicas.saturating_mul(
        proposals
            .max(1)
            .saturating_mul(per_slot)
            .saturating_add(std::mem::size_of::<Replica>())
            .saturating_add(n.saturating_mul(6))
            .saturating_add(32),
    )
}

impl Problem {
    /// Validate all batch widths and memory before constructing device buffers.
    ///
    /// # Errors
    /// Returns a typed request, overflow, or capacity error.
    pub fn admit(
        &self,
        schedule: &Schedule,
        replicas: usize,
        free_bytes: usize,
    ) -> Result<crate::capacity::Footprint, DipolarError> {
        if self.nodes() > MAX_LINKS
            || self.nodes() > KERNEL_THREADS as usize
            || self.lattice.vertex_count() as usize > MAX_VERTICES
            || self.request.labels.len() > MAX_VERTICES
            || (0..self.lattice.vertex_count())
                .any(|v| self.lattice.incident(v).len() > MAX_INCIDENT_LINKS)
        {
            return Err(DipolarError::Request(
                "nodes, vertices, or incident links exceed the fixed kernel arrays".into(),
            ));
        }
        if replicas == 0
            || replicas > MAX_REPLICAS
            || schedule.proposals > MAX_PROPOSALS
            || schedule.max_move == 0
            || schedule.max_move > MAX_LINKS
        {
            return Err(DipolarError::Request(
                "replicas, proposals, or move length exceed the advertised limits".into(),
            ));
        }
        check_integer_range(&self.h, &self.j, self.offset)?;
        let footprint =
            crate::capacity::dipolar_footprint(self.nodes(), replicas, schedule.proposals);
        if footprint.total() > free_bytes {
            return Err(DipolarError::Capacity {
                domain: "device",
                needed: footprint.total(),
                available: free_bytes,
            });
        }
        let host_bytes = capture_bytes(self.nodes(), replicas, schedule.proposals);
        if host_bytes > MAX_CAPTURE_BYTES {
            return Err(DipolarError::Capacity {
                domain: "host capture",
                needed: host_bytes,
                available: MAX_CAPTURE_BYTES,
            });
        }
        Ok(footprint)
    }

    /// Dense symmetric coefficients in original node order, with zero diagonal.
    #[must_use]
    pub fn dense_matrix(&self) -> Vec<i64> {
        let n = self.nodes();
        let mut dense = vec![0; n * n];
        for (&(a, b), &j) in self.edges.iter().zip(&self.j) {
            let (a, b) = (a as usize, b as usize);
            dense[a * n + b] = j;
            dense[b * n + a] = j;
        }
        dense
    }
}
